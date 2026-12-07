# Omoikane

The Omoikane-50M text decoder mixes Gated DeltaNet layers with multi-head
latent attention (MLA) and uses shared and routed experts.

- Gated DeltaNet with a short causal convolution on q, k and v, L2-normalized
  q/k (readout scale 1), and a gated RMSNorm on the output. The delta rule runs
  in float32.
- MLA with decoupled RoPE (halves rotated, not interleaved pairs) and a sigmoid
  output gate. The cache holds the latent and the RoPE key. `rope_theta` comes
  from `mla_config` (1e5 for Phase 1, 2e6 for Phase 2).
  The compressed latent and RoPE key stay in floating point when KV-cache
  quantization is enabled.
- Dense SwiGLU at `dense_layer_indices`, MoE elsewhere: sigmoid scoring with a
  correction bias, group-limited top-k (excluded groups get `-inf`),
  normalized weights and a shared expert.

The checkpoint stores a multi-token-prediction (MTP) module as the layer after
the last one. Generation does not use it, so `sanitize` drops it.

The public collection includes the Base-PoC, Base-Phase-1 and Base-Phase-2
checkpoints. [Omoikane-50M on Hugging Face](https://huggingface.co/collections/Goekdeniz-Guelmez/omoikane-50m)

Generate a continuation from the 4K-context Phase 2 checkpoint.

```sh
python -m mlx_vlm.generate \
  --model Goekdeniz-Guelmez/Omoikane-50M-Base-Phase-2 \
  --prompt "The history of Rome" --max-tokens 64
```

```python
from mlx_vlm import load, stream_generate

model, processor = load(
    "Goekdeniz-Guelmez/Omoikane-50M-Base-Phase-2", trust_remote_code=False
)
for response in stream_generate(model, processor, "The history of Rome", max_tokens=64):
    print(response.text, end="", flush=True)
```

The examples use the native MLX model and the checkpoint's tokenizer.
Enabling `trust_remote_code` allows Transformers to execute Python from the
checkpoint repository when loading custom classes.
