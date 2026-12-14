# Nanbeige4.3-3B

Text generation support for [Nanbeige/Nanbeige4.3-3B](https://huggingface.co/Nanbeige/Nanbeige4.3-3B).
The upstream checkpoint and reference implementation are Apache-2.0 licensed.

The model executes 22 physical decoder layers twice with shared weights and
44 independent KV caches. It applies the final RMSNorm after each pass. The
implementation reuses the Llama attention, SwiGLU, RoPE, and generation paths.
It also honors `loop_loss_weights` and `skip_loop_final_norm` from the reference.

```bash
python -m mlx_vlm generate --model Nanbeige/Nanbeige4.3-3B \
  --prompt "Explain why the sky is blue." --max-tokens 512

python -m mlx_vlm convert --hf-path Nanbeige/Nanbeige4.3-3B \
  --mlx-path ./Nanbeige4.3-3B-4bit --dtype bfloat16 \
  -q --q-bits 4 --q-group-size 64
```

The tokenizer's chat template supports thinking and non-thinking responses,
and XML or JSON tool calls. For a direct response:

```python
from mlx_vlm import generate, load

model, tokenizer = load("Nanbeige/Nanbeige4.3-3B", trust_remote_code=False)
prompt = tokenizer.apply_chat_template(
    [{"role": "user", "content": "What is 84 * 3 / 2?"}],
    tokenize=False,
    add_generation_prompt=True,
    enable_thinking=False,
)
result = generate(model, tokenizer, prompt, max_tokens=128, temperature=0.0)
print(result.text)
```
