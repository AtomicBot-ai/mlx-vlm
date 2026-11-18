import mlx.core as mx
import mlx.nn as nn

from mlx_vlm.quant.qat import q4_0_grid, quantize_qat


def on_grid(shape, low=-8, high=7):
    """BF16 weights on a Q4_0 grid with learned (FP32) scales."""
    codes = mx.random.randint(low, high + 1, shape).astype(mx.float32)
    scales = mx.random.uniform(0.002, 0.05, (*shape[:-1], shape[-1] // 32, 1))
    w = codes.reshape(*shape[:-1], -1, 32) * scales
    return w.reshape(shape).astype(mx.bfloat16)


def dequantize(w_q, scales, biases):
    # In float32: MLX's CPU backend dequantizes BF16 scales in BF16, which
    # adds its own rounding on top of the stored values.
    scales, biases = scales.astype(mx.float32), biases.astype(mx.float32)
    return mx.dequantize(w_q, scales, biases, group_size=32, bits=4)


def test_grid_is_kept():
    mx.random.seed(0)
    for w in (on_grid((64, 256)), on_grid((4, 16, 128), low=-6, high=6)):
        w_q, scales, biases = q4_0_grid(w)
        assert w_q.shape == (*w.shape[:-1], w.shape[-1] // 8)
        # Within one BF16 ulp of the checkpoint, not a re-rounding.
        assert mx.allclose(dequantize(w_q, scales, biases), w, rtol=2**-7, atol=0)


def test_off_grid_is_left_alone():
    mx.random.seed(0)
    assert q4_0_grid(mx.random.normal((64, 256)).astype(mx.bfloat16)) is None
    assert q4_0_grid(on_grid((64, 256), low=-7, high=8)) is None


class TwoLayers(nn.Module):
    def __init__(self):
        super().__init__()
        self.qat = nn.Linear(256, 64, bias=False)
        self.qat.weight = on_grid((64, 256))
        self.other = nn.Linear(256, 64, bias=False)


def test_quantize_qat():
    mx.random.seed(0)
    model = TwoLayers()
    w = model.qat.weight
    model, config = quantize_qat(model, {}, group_size=32, bits=4)

    assert isinstance(model.qat, nn.QuantizedLinear)
    qat = model.qat
    assert mx.allclose(
        dequantize(qat.weight, qat.scales, qat.biases), w, rtol=2**-7, atol=0
    )
    assert isinstance(model.other, nn.QuantizedLinear)
    assert config["quantization"] == {"group_size": 32, "bits": 4, "mode": "affine"}


def test_quantize_qat_with_other_settings():
    mx.random.seed(0)
    model, config = quantize_qat(TwoLayers(), {}, group_size=64, bits=8)

    assert (model.qat.group_size, model.qat.bits) == (32, 4)
    assert (model.other.group_size, model.other.bits) == (64, 8)
    assert config["quantization"]["qat"] == {
        "group_size": 32,
        "bits": 4,
        "mode": "affine",
    }
    assert "other" not in config["quantization"]
