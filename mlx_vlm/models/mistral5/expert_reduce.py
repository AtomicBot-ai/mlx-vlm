"""Combine Flash's rank-local contributions without materializing FP32 expert tensors."""

import mlx.core as mx

_reduce = (
    mx.fast.metal_kernel(
        name="mistral5_expert_sum",
        input_names=["values", "weights", "order"],
        output_names=["result"],
        source="""
            uint row = thread_position_in_grid.y;
            uint col = thread_position_in_grid.x;
            float total = 0;
            for (int p = 0; p < P; ++p) {
                float partial = 0;
                for (int i = 0; i < TOP; ++i) {
                    uint ix = row * TOP + i;
                    uint token = order[ix];
                    partial += float(values[(p * M + token) * D + col]) * weights[ix];
                }
                total += float(bfloat(partial));
            }
            result[row * D + col] = bfloat(total);
        """,
    )
    if mx.metal.is_available()
    else None
)


def reduce_experts(values, weights, order=None):
    """Undo the optional expert sort, reduce top-k, round and sum partitions."""
    parts, d = values.shape[0], values.shape[-1]
    if (
        _reduce is not None
        and mx.default_device() == mx.gpu
        and values.dtype == mx.bfloat16
        and weights.dtype == mx.float32
        and weights.size > 1
        and d % 128 == 0
    ):
        return _reduce(
            inputs=[
                values,
                weights,
                (
                    order
                    if order is not None
                    else mx.arange(weights.size, dtype=mx.uint32)
                ),
            ],
            template=[
                ("TOP", weights.shape[-1]),
                ("P", parts),
                ("D", d),
                ("M", weights.size),
            ],
            grid=(d, weights.size // weights.shape[-1], 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(*weights.shape[:-1], d)],
            output_dtypes=[values.dtype],
        )[0]

    if order is not None:
        values = values[:, order]
    values = values.reshape(parts, *weights.shape, d)
    partial = (values * weights[..., None]).sum(axis=-2).astype(values.dtype)
    return partial.astype(mx.float32).sum(axis=0).astype(values.dtype)
