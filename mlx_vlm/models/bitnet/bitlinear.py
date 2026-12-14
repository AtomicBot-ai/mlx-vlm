import mlx.core as mx
import mlx.nn as nn


def make_bitlinear_kernel():
    source = """
    constexpr int M = 4;
    constexpr int BLOCK = 32;

    uint tid = thread_position_in_grid.y;
    uint in_offset = thread_position_in_grid.x;

    uint batch_idx = tid / (out_features / 4);
    uint row_idx = tid % (out_features / 4);

    float sum[4] = {0.0};

    for (uint i = in_offset * M; i < in_features; i += BLOCK * M) {
        float v[M];
        for (int j=0; j<M; j++) {
            v[j] = x[batch_idx * in_features + i + j];
        }

        for (int j=0; j<M; j++) {
            uint8_t w = packed_weights[row_idx * in_features + i + j];
            sum[0] += v[j] * ((w & 3) - 1);
            sum[1] += v[j] * (((w >> 2) & 3) - 1);
            sum[2] += v[j] * (((w >> 4) & 3) - 1);
            sum[3] += v[j] * (((w >> 6) & 3) - 1);
        }
    }

    for (int j=0; j<4; j++) {
        sum[j] = simd_sum(sum[j]);
    }

    if (in_offset == 0) {
        float scale = invert_weight_scales ? 1 / weight_scale[0] : weight_scale[0];
        for (int i=0; i<4; i++) {
            out[batch_idx * out_features + row_idx + i * (out_features/4)] = static_cast<T>(sum[i] * scale);
        }
    }
    """
    return mx.fast.metal_kernel(
        name="bitlinear_matmul",
        input_names=["x", "packed_weights", "weight_scale"],
        output_names=["out"],
        source=source,
    )


_bitlinear_kernel = make_bitlinear_kernel()


class BitLinear(nn.Module):
    def __init__(
        self,
        in_features,
        out_features,
        bias=True,
        invert_weight_scales=False,
    ):
        super().__init__()
        if out_features % 4:
            raise ValueError("BitLinear output features must be divisible by 4")
        self.in_features = in_features
        self.out_features = out_features
        self.weight = mx.zeros(((out_features + 3) // 4, in_features), dtype=mx.uint8)
        self.invert_weight_scales = invert_weight_scales
        self.weight_scale = mx.array([1.0])
        self.bias = mx.zeros((out_features,)) if bias else None

    def execute_matmul_kernel(self, x, packed_weights):
        original_shape = x.shape
        if len(original_shape) > 2:
            x = x.reshape(-1, original_shape[-1])
        total_batch_elements, in_features = x.shape
        dtype = self.weight_scale.dtype
        if x.dtype != dtype:
            raise ValueError(
                f"BitLinear input dtype {x.dtype} does not match scale dtype {dtype}"
            )
        if mx.default_device() != mx.gpu or not mx.metal.is_available():
            shifts = mx.arange(0, 8, 2, dtype=mx.uint8)[:, None, None]
            # Each bit pair maps to a separate block of output rows.
            weights = ((packed_weights[None, :, :] >> shifts) & 3).astype(mx.float32)
            weights = (weights - 1).reshape(self.out_features, in_features)
            # Metal rounds the reciprocal in the scale dtype before widening.
            scale = self.weight_scale.reshape(-1)[0]
            if self.invert_weight_scales:
                scale = 1 / scale
            scale = scale.astype(mx.float32)
            output = ((x.astype(mx.float32) @ weights.T) * scale).astype(dtype)
        else:
            output = _bitlinear_kernel(
                inputs=[x, packed_weights, self.weight_scale],
                template=[
                    ("T", dtype),
                    ("invert_weight_scales", self.invert_weight_scales),
                    ("in_features", in_features),
                    ("out_features", self.out_features),
                ],
                grid=(32, total_batch_elements * self.out_features // 4, 1),
                threadgroup=(32, 1, 1),
                output_shapes=[(total_batch_elements, self.out_features)],
                output_dtypes=[dtype],
            )[0]
        if len(original_shape) > 2:
            output = output.reshape(*original_shape[:-1], self.out_features)
        return output

    def __call__(self, x):
        output = self.execute_matmul_kernel(x, self.weight)
        return mx.add(output, self.bias) if self.bias is not None else output
