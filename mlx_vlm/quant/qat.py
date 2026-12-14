"""Keep the 4-bit grid of a QAT checkpoint instead of re-rounding it.

Some QAT checkpoints, such as Google's ``*-qat-q4_0-unquantized``, ship BF16
weights that already sit on a Q4_0 grid: each group of 32 input values is
``scale * code`` with integer codes in [-8, 7]. MLX's affine 4-bit format
stores ``scale * q + bias``, so the grid fits it with ``q = code + 8`` and
``bias = -8 * scale``.
"""

from functools import wraps
from typing import Optional, Tuple

import mlx.core as mx
from mlx.utils import tree_unflatten

from ..quant_utils import get_quantization_params, quantize_model

GRID = {"group_size": 32, "bits": 4, "mode": "affine"}
# Limit each FP32 search tensor to 16 MiB, independent of the layer shape.
_GROUPS_PER_CHUNK = 1 << 17


def q4_0_grid(w: mx.array) -> Optional[Tuple[mx.array, mx.array, mx.array]]:
    """Return ``(w_q, scales, biases)`` if every group of ``w`` is on a Q4_0
    grid, else ``None``."""
    group_size = GRID["group_size"]
    if not w.size or w.shape[-1] % group_size:
        return None
    groups = w.reshape(-1, group_size)
    chunks = []
    for start in range(0, groups.shape[0], _GROUPS_PER_CHUNK):
        packed = _pack_groups(groups[start : start + _GROUPS_PER_CHUNK])
        if packed is None:
            return None
        # Release the search intermediates before starting the next chunk.
        mx.eval(packed)
        chunks.append(packed)

    weights, scales = zip(*chunks)
    w_q = mx.concatenate(weights).reshape(*w.shape[:-1], -1)
    scales = mx.concatenate(scales).reshape(*w.shape[:-1], -1)
    return w_q, scales, -8 * scales


def _pack_groups(groups: mx.array) -> Optional[Tuple[mx.array, mx.array]]:
    dtype = groups.dtype
    groups = groups.astype(mx.float32)
    amax = mx.abs(groups).max(axis=-1, keepdims=True)
    amax = mx.where(amax > 0, amax, 1)

    # QAT learns the scales, so the largest value is code k for some k in 1..8,
    # not always 8. Keep the largest step amax / k that puts every value on an
    # integer. A wrong k leaves a fraction of at least 1/8, and BF16 rounding
    # moves values by under 1/32 of a step, so 1/16 separates the two.
    step = mx.zeros_like(amax)
    for k in range(8, 0, -1):
        r = groups * (k / amax)
        fits = mx.abs(r - mx.round(r)).max(axis=-1, keepdims=True) < 1 / 16
        step = mx.where(fits, amax / k, step)
    if not mx.all(step > 0):
        return None
    codes = mx.round(groups / step)
    if codes.min() < -8 or codes.max() > 7:
        return None

    # The checkpoint's scales were FP32; refit them to the BF16 values.
    scales = (groups * codes).sum(axis=-1, keepdims=True) / mx.maximum(
        (codes * codes).sum(axis=-1, keepdims=True), 1
    )
    # Pack eight 4-bit values per uint32, lowest bits first, as MLX does.
    q = (codes + 8).astype(mx.uint32).reshape(-1, 8)
    w_q = (q << mx.arange(0, 32, 4, dtype=mx.uint32)).sum(axis=-1)
    return w_q, scales.astype(dtype)


def quantize_qat(model, config, group_size, bits, mode="affine", quant_predicate=None):
    """Quantize like ``quantize_model``, but store layers already on a Q4_0
    grid as that grid. Other layers are quantized as usual."""
    quant_predicate = quant_predicate or getattr(model, "quant_predicate", None)
    # With the grid's own settings, every layer shares one config entry.
    uniform = get_quantization_params(group_size, bits, mode) == GRID
    grids = {}

    def predicate(path, module, **kwargs):
        params = quant_predicate(path, module, **kwargs) if quant_predicate else True
        if not params or hasattr(module, "scales"):
            return params
        grid = q4_0_grid(module.weight)
        if grid is None:
            return params
        mx.eval(grid)
        grids[path] = grid
        if uniform:
            return True
        # Explicitly opt into group-32 fallback when the default doesn't fit.
        return {**GRID, "fallback_group_size": GRID["group_size"]}

    # quantize_model inspects the signature to pass resolved quantization
    # settings and handle already quantized modules.
    if quant_predicate is not None:
        predicate = wraps(quant_predicate)(predicate)

    model, config = quantize_model(
        model, config, group_size, bits, mode, quant_predicate=predicate
    )
    model.update(
        tree_unflatten(
            [
                (f"{path}.{name}", value)
                for path, grid in grids.items()
                for name, value in zip(("weight", "scales", "biases"), grid)
            ]
        )
    )
    print(f"[INFO] Kept the QAT grid in {len(grids)} layers.")
    return model, config
