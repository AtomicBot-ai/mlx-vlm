# PaddleOCR-VL

PaddleOCR-VL is a vision-language OCR model from PaddlePaddle focused on document understanding tasks such as plain OCR, table recognition, formula recognition, chart understanding, text spotting, and seal recognition.

This MLX-VLM integration includes:
- custom processor registration for `paddleocr_vl`
- loading image geometry from `preprocessor_config.json`
- prompt formatting through `apply_chat_template`

## Model

- Hugging Face IDs: `PaddlePaddle/PaddleOCR-VL`, `PaddlePaddle/PaddleOCR-VL-1.5`, `PaddlePaddle/PaddleOCR-VL-1.6`, `PaddlePaddle/PaddleOCR-VL-1.8` (same architecture; newer releases change only the weights)
- Pre-converted MLX weights: [`mlx-community/PaddleOCR-VL-1.8-bf16`](https://huggingface.co/mlx-community/PaddleOCR-VL-1.8-bf16) (also `-8bit`, `-6bit`, `-5bit`, `-4bit`)
- Best for: OCR, tables, formulas, charts, text spotting, seals, and structured document extraction

## Install

```sh
pip install -U mlx-vlm
```

## CLI

### Basic OCR

```sh
uv run mlx_vlm.generate \
  --model PaddlePaddle/PaddleOCR-VL-1.8 \
  --image /path/to/document.png \
  --prompt "OCR:" \
  --max-tokens 512 \
  --temperature 0
```

### Table recognition

```sh
uv run mlx_vlm.generate \
  --model PaddlePaddle/PaddleOCR-VL-1.8 \
  --image /path/to/table.png \
  --prompt "Table Recognition:" \
  --max-tokens 1024 \
  --temperature 0
```

### Formula recognition

```sh
uv run mlx_vlm.generate \
  --model PaddlePaddle/PaddleOCR-VL-1.8 \
  --image /path/to/formula.png \
  --prompt "Formula Recognition:" \
  --max-tokens 512 \
  --temperature 0
```

### Chart understanding

```sh
uv run mlx_vlm.generate \
  --model PaddlePaddle/PaddleOCR-VL-1.8 \
  --image /path/to/chart.png \
  --prompt "Chart Recognition:" \
  --max-tokens 1024 \
  --temperature 0
```

### Text spotting

Spotting returns each text line followed by eight `<|LOC_n|>` tokens, the
`x, y` pairs of its four corners. Coordinates are normalized to 0-1000, so
multiply by `width / 1000` and `height / 1000` to get pixels. The PaddleOCR-VL-1.8 recipe uses a larger pixel budget for
this task (`2048 * 28 * 28`). It also upscales images 2x first when both sides
are under 1500 px:

```sh
uv run mlx_vlm.generate \
  --model PaddlePaddle/PaddleOCR-VL-1.8 \
  --image /path/to/photo_2x.png \
  --prompt "Spotting:" \
  --processor-kwargs '{"max_pixels": 1605632}' \
  --max-tokens 1024 \
  --temperature 0
```

### Seal recognition

```sh
uv run mlx_vlm.generate \
  --model PaddlePaddle/PaddleOCR-VL-1.8 \
  --image /path/to/seal.png \
  --prompt "Seal Recognition:" \
  --max-tokens 512 \
  --temperature 0
```

## Python

```python
from mlx_vlm import load, generate
from mlx_vlm.prompt_utils import apply_chat_template

model, processor = load("PaddlePaddle/PaddleOCR-VL-1.8")

image = ["/path/to/document.png"]
prompt = "OCR:"

formatted_prompt = apply_chat_template(
    processor,
    model.config,
    prompt,
    num_images=len(image),
)

result = generate(
    model=model,
    processor=processor,
    prompt=formatted_prompt,
    image=image,
    max_tokens=512,
    temperature=0.0,
)
print(result.text)
```

### Transcribe several crops in input order

For a separate transcription of each crop, pass one raw `OCR:` prompt per
image to `batch_generate`. It applies the chat template internally and
returns one text per input, in order.

```python
from mlx_vlm.generate import batch_generate

# Reuse the model and processor loaded above.
paths = ["/path/to/title.png", "/path/to/paragraph.png"]
result = batch_generate(
    model, processor, images=paths, prompts=["OCR:"] * len(paths), max_tokens=512
)
for path, text in zip(paths, result.texts):
    print(path, text)
```

Passing both images to a single `generate` prompt produces one shared answer.
With PaddleOCR-VL-1.8, that answer can omit text from a crop even when both
crops are readable individually.

## Prompt Notes

- `OCR:` is the default prompt for plain text extraction.
- The other task prompts are `Table Recognition:`, `Formula Recognition:`, `Chart Recognition:`, `Spotting:`, and `Seal Recognition:`.
- The image pixel budget defaults to `max_pixels` in `preprocessor_config.json` (`1280 * 28 * 28`). Override it per request with `min_pixels` / `max_pixels` (CLI: `--processor-kwargs`; Python: pass them to `generate`).
- For structured extraction, you can provide a task-specific instruction or schema in the prompt.

## Notes

- You usually should not manually add image placeholder tokens when using `apply_chat_template`.
- Local image paths and image URLs can both be used as inputs.
