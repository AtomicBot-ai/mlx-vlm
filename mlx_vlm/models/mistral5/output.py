"""Mistral 5 output projection with FP32 logits from native BF16 weights."""

import mlx.core as mx

from .attention import Linear

# One SIMD group per vocabulary row. Reuse its weights for an entire
# verification block with the same reduction order as single-token decode.
_project = (
    mx.fast.metal_kernel(
        name="mistral5_logits",
        input_names=["x", "w"],
        output_names=["out"],
        source="""
    uint row = thread_position_in_grid.y;
    uint lane = thread_index_in_simdgroup;
    uint start = thread_position_in_grid.z * T;
    auto weights = reinterpret_cast<const device bfloat4*>(w) + row * (D/4);
    auto input = reinterpret_cast<const device bfloat4*>(x) + start * (D/4);
    float4 acc[T];
    for (int t = 0; t < T; ++t) acc[t] = 0.0f;
    for (int i = lane; i < D / 4; i += 32) {
        float4 v = float4(weights[i]);
        for (int t = 0; t < T; ++t) {
            acc[t] += v * float4(input[t * (D/4) + i]);
        }
    }
    for (int t = 0; t < T; ++t) {
        float s = simd_sum((acc[t].x + acc[t].y) + (acc[t].z + acc[t].w));
        if (lane == 0) out[(start + t) * V + row] = s;
    }
""",
    )
    if mx.metal.is_available()
    else None
)


class OutputProjection(Linear):
    def __call__(self, x):
        v, d = self.weight.shape
        rows = x.shape[-2] if x.ndim == 3 else x.size // d
        if (
            _project is not None
            and mx.default_device() == mx.gpu
            and not self.training
            and x.dtype == self.weight.dtype == mx.bfloat16
            and d % 128 == 0
            and v % 8 == 0
            and 0 < rows <= 8
        ):
            return _project(
                inputs=[x, self.weight],
                template=[("D", d), ("T", rows), ("V", v)],
                grid=(32, v, x.size // (d * rows)),
                threadgroup=(32, 8, 1),
                output_shapes=[(*x.shape[:-1], v)],
                output_dtypes=[mx.float32],
            )[0]
        return super().__call__(x.astype(mx.float32))
