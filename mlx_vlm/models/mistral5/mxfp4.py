"""Sorted Mistral 5 expert projections on Metal."""

import mlx.core as mx

from ..switch_layers import QuantizedSwitchLinear

# One SIMD group handles 8 tokens and 32 output channels. Decode stays
# on gather_qmm. During prefill the sorted rows share dequantized weights.
_gather = (
    mx.fast.metal_kernel(
        name="mistral5_mxfp4",
        input_names=["x", "w", "scales", "offsets"],
        output_names=["out"],
        header="""
inline float2 deq(ushort x, float scale) {
    // exact E2M1 sign and magnitude, via half subnormals
    ushort a = ((x & 7) << 9) | ((x & 8) << 12);
    ushort b = ((x & 112) << 5) | ((x & 128) << 8);
    return float2(as_type<half2>(ushort2(a, b))) * scale;
}
""",
        source="""
    // Each expert gets its full tiles and space for one partial tile.
    // Find this tile's expert in the prefix sums of the sorted token counts.
    uint id = thread_position_in_grid.y;
    uint lo = 0, hi = E;
    while (lo + 1 < hi) {
        uint mid = (lo + hi) / 2;
        if (offsets[mid] / 8 + mid <= id) lo = mid;
        else hi = mid;
    }
    uint start = offsets[lo] + (id - lo - offsets[lo] / 8) * 8;
    uint stop = offsets[lo + 1];
    if (start >= stop) return;

    // Each lane owns two adjacent elements of an 8x8 SIMD matrix.
    uint lane = thread_index_in_simdgroup;
    uint r = (lane / 16) * 4 + ((lane / 2) % 4);
    uint c = ((lane / 8) % 2) * 4 + (lane % 2) * 2;
    uint row = thread_position_in_grid.x / 32 * 32 + r;
    uint token = start + c;
    auto x0 = x + size_t(min(token, stop - 1)) * K;
    auto x1 = x + size_t(min(token + 1, stop - 1)) * K;
    size_t base = (size_t(lo) * N + row) * (K / 32);
    auto packed = reinterpret_cast<const device uint4*>(w) + base;
    auto factors = scales + base;

    using Matrix = simdgroup_matrix<float, 8, 8>;
    Matrix acc[4];
    #pragma clang loop unroll(full)
    for (short i = 0; i < 4; ++i)
        reinterpret_cast<thread float2&>(acc[i].thread_elements()) = 0.0f;

    // Load K in increasing order, matching the native sorted matrix product.
    for (int k = 0; k < K; k += 32) {
        Matrix inputs[4];
        #pragma clang loop unroll(full)
        for (short f = 0; f < 4; ++f) {
            uint idx = k + f * 8 + r;
            reinterpret_cast<thread float2&>(inputs[f].thread_elements()) =
                float2(x0[idx], x1[idx]);
        }
        #pragma clang loop unroll(full)
        for (short i = 0; i < 4; ++i) {
            uint offset = i * (K / 4) + k / 32;
            uint4 bits = packed[offset];
            float scale = as_type<float>(uint(factors[offset]) << 23) * 16384.f;
            #pragma clang loop unroll(full)
            for (short f = 0; f < 4; ++f) {
                Matrix a;
                reinterpret_cast<thread float2&>(a.thread_elements()) =
                    deq(bits[f] >> (c * 4), scale);
                simdgroup_multiply_accumulate(acc[i], a, inputs[f], acc[i]);
            }
        }
    }
    #pragma clang loop unroll(full)
    for (short i = 0; i < 4; ++i) {
        float2 s = reinterpret_cast<thread float2&>(acc[i].thread_elements());
        auto dest = out + row + 8 * i;
        if (token < stop) dest[size_t(token) * N] = bfloat(s.x);
        if (token + 1 < stop) dest[size_t(token + 1) * N] = bfloat(s.y);
    }
""",
    )
    if mx.metal.is_available()
    else None
)


class ExpertLinear(QuantizedSwitchLinear):
    def __call__(self, x, indices, sorted_indices=False):
        e, n, _ = self.weight.shape
        k = x.shape[-1]
        if (
            not sorted_indices
            or self.training
            or _gather is None
            or mx.default_device() != mx.gpu
            or x.dtype != mx.bfloat16
            or self.scales.dtype != mx.uint8
            # For narrow projections, use the native sorted GEMM once
            # there is at least one routed row per expert on average.
            or (k < 1024 and indices.size >= e)
            or k % 32
            or n % 32
            or x.size != indices.size * k
        ):
            return super().__call__(x, indices, sorted_indices)
        counts = (
            mx.zeros((e + 1,), mx.uint32).at[indices + 1].add(mx.array(1, mx.uint32))
        )
        offsets = mx.cumsum(counts)
        return _gather(
            inputs=[x, self.weight, self.scales, offsets],
            template=[("N", n), ("E", e), ("K", k)],
            grid=(n, (indices.size + 7) // 8 + e, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[(*x.shape[:-1], n)],
            output_dtypes=[x.dtype],
        )[0]
