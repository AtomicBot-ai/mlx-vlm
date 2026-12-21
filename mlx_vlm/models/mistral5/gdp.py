"""Numerics for the grouped gated delta product prefill."""

import mlx.core as mx


@mx.compile
def causal_silu(x, weight):
    # The causal filter and activation share one FP32 accumulator.
    n = x.shape[1] - weight.shape[1] + 1
    w = weight[:, :, 0].astype(mx.float32)
    y = x[:, :n].astype(mx.float32) * w[:, 0]
    for i in range(1, w.shape[1]):
        y = y + x[:, i : i + n].astype(mx.float32) * w[:, i]
    return (y / (1 + mx.exp(-y))).astype(x.dtype)


@mx.compile
def unit(x):
    v = x.astype(mx.float32)
    return (v * mx.rsqrt((v * v).sum(axis=-1, keepdims=True) + 1e-6)).astype(x.dtype)


def _portable_inverse(lower):
    """Invert I + L by joining adjacent diagonal blocks, in FP32."""
    size = lower.shape[-1]
    batch = lower.shape[:-2]
    inv = mx.ones((*batch, size, 1, 1), dtype=mx.float32)
    width = 1
    while width < size:
        side = 2 * width
        blocks = size // side
        tiles = lower.reshape(*batch, blocks, side, blocks, side)
        cross = mx.diagonal(tiles, axis1=-4, axis2=-2)
        cross = mx.moveaxis(cross, -1, -3)[..., width:, :width]
        a, d = inv[..., ::2, :, :], inv[..., 1::2, :, :]
        left = -(d @ cross) @ a
        inv = mx.concatenate(
            [mx.concatenate([a, mx.zeros_like(a)], -1), mx.concatenate([left, d], -1)],
            -2,
        )
        width = side
    return inv.squeeze(-3)


# Forward substitution for a 64 by 64 unit lower triangle. Each group
# of four SIMD lanes solves one column, keeping its 16 entries per lane.
def _make_inverse(name, source):
    if not mx.metal.is_available():
        return None
    return mx.fast.metal_kernel(
        name=name, input_names=["a"], output_names=["out"], source=source
    )


_direct = _make_inverse(
    "mistral5_direct_inverse",
    """
    uint lane = thread_index_in_simdgroup;
    uint offset = thread_position_in_grid.y * 4096;
    uint col = thread_position_in_grid.x / 4;
    uint part = lane % 4;
    float vec[16];
    for (ushort j = 0; j < 16; ++j) vec[j] = 0;
    for (ushort i = 0; i < 64; ++i) {
        float sum = 0;
        auto row = a + offset + i * 64;
        for (ushort j = 0; j < (i + 3) / 4; ++j)
            sum += row[j * 4 + part] * vec[j];
        sum += simd_shuffle_xor(sum, 1);
        sum += simd_shuffle_xor(sum, 2);
        if (part == i % 4) {
            vec[i / 4] = float(i == col) - sum;
            out[offset + i * 64 + col] = vec[i / 4];
        }
    }
""",
)

_blocked = _make_inverse(
    "mistral5_block_inverse",
    """

    uint lane = thread_index_in_simdgroup;
    uint offset = thread_position_in_grid.y * 4096;
    uint col = thread_position_in_grid.x / 4;
    uint part = lane % 4;
    uint start = col / 16;
    threadgroup float diag[1024];
    float v[4][4];
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++)
            v[i][j] = 0;
    // Invert the four unit diagonal blocks in parallel.
    for (int i = 0; i < 16; i++) {
        float s = 0;
        auto row = a + offset + (start * 16 + i) * 64 + start * 16;
        for (int j = 0; j < 4; j++)
            s += row[4 * j + part] * v[start][j];
        s += simd_shuffle_xor(s, 1);
        s += simd_shuffle_xor(s, 2);
        if (part == i % 4) {
            float x = float(i == col % 16) - s;
            v[start][i / 4] = x;
            diag[start * 256 + i * 16 + col % 16] = x;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Solve the remaining block rows in sequence. Each group of
    // four lanes multiplies its column by the next diagonal inverse.
    for (uint i = start + 1; i < 4; i++) {
        float tmp[4];
        for (int r = 0; r < 4; r++) {
            auto row = a + offset + (i * 16 + r * 4 + part) * 64;
            float acc = 0;
            for (uint j = start; j < i; j++) {
                float s = 0;
                for (int l = 0; l < 4; l++) {
                    for (int t = 0; t < 4; t++)
                        s += row[j * 16 + 4 * l + t] *
                             simd_shuffle(v[j][l], ushort(lane / 4 * 4 + t));
                }
                acc += s;
            }
            tmp[r] = acc;
        }
        for (int r = 0; r < 4; r++) {
            float s = 0;
            for (int j = 0; j < 4; j++)
                for (int t = 0; t < 4; t++)
                    s += diag[i * 256 + (r * 4 + part) * 16 + j * 4 + t] *
                         simd_shuffle(tmp[j], ushort(lane / 4 * 4 + t));
            v[i][r] = -s;
        }
    }
    for (int i = 0; i < 4; i++)
        for (int r = 0; r < 4; r++)
            out[offset + (i * 16 + r * 4 + part) * 64 + col] = v[i][r];
""",
)


def _unit_lower_inverse(lower):
    # Both solve the same FP32 system. Keep the accumulation order calibrated
    # for Nano's 24 heads and use the blocked solve for Flash's wider mixer.
    inverse = _direct if lower.shape[-3] == 24 else _blocked
    if inverse is None or mx.default_device() != mx.gpu:
        return _portable_inverse(lower)
    return inverse(
        inputs=[lower],
        grid=(256, lower.size // 4096, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[lower.shape],
        output_dtypes=[mx.float32],
    )[0]


@mx.compile
def grouped_update(q, k, v, log_decay, beta, state, mask=None):
    """Process 64 expanded Householder steps per tile, carrying FP32 state."""
    b, length, heads, dk = k.shape
    block = 64
    pad = (-length) % block
    dtype = k.dtype
    if mask is not None:
        # A masked step neither updates the state nor decays it.
        beta = mx.where(mask[..., None], beta, 0)
        log_decay = mx.where(mask[..., None], log_decay, 0)
        q = mx.where(mask[..., None, None], q, 0)

    def tiles(x):
        if pad:
            x = mx.pad(x, [(0, 0), (0, pad), (0, 0), (0, 0)])
        return x.reshape(b, -1, block, heads, x.shape[-1]).transpose(1, 0, 3, 2, 4)

    q, k, v = tiles(q), tiles(k), tiles(v)
    g = mx.cumsum(tiles(log_decay[..., None]), axis=-2)
    beta = tiles(beta[..., None])
    # Clamp the unused upper triangle before exp to avoid overflow.
    decay = mx.exp(mx.minimum(0, g - g.swapaxes(-1, -2)))
    gain = mx.exp(g)
    kf = k.astype(mx.float32)
    kt = kf.swapaxes(-1, -2)
    lower = mx.tril((kf @ kt) * decay * beta, k=-1)
    inv = _unit_lower_inverse(lower).astype(dtype)
    w = inv @ (kf * beta * gain).astype(dtype)
    u = inv @ (v * beta).astype(dtype)
    qf = q.astype(mx.float32)
    scores = mx.tril((qf @ kt) * decay).astype(dtype)
    tail = mx.exp(g[..., -1:, :] - g)
    output = []
    for i in range(k.shape[0]):
        # Round the read of the previous state but keep the carry in FP32.
        h = state.astype(dtype).astype(mx.float32).swapaxes(-1, -2)
        delta = u[i] - w[i].astype(mx.float32) @ h
        current = scores[i].astype(mx.float32) @ delta.astype(dtype).astype(mx.float32)
        y = (qf[i] @ h) * gain[i] + current
        output.append((y * dk**-0.5).astype(dtype))
        weighted = (delta * tail[i]).astype(dtype).astype(mx.float32)
        state = state * gain[i, ..., -1:, :] + weighted.swapaxes(-1, -2) @ kf[i]
    out = mx.stack(output, axis=1).swapaxes(2, 3)
    return out.reshape(b, -1, heads, v.shape[-1])[:, :length], state
