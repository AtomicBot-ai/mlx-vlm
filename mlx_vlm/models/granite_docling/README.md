# Granite Docling V2

Support for the `granite_docling` architecture
(`GraniteDoclingForConditionalGeneration`). The model converts a page image to
DocLang markup: text, layout boxes, tables, and pictures.

The model has a SigLIP-style encoder for 512x512 tiles, a pixel-shuffle
connector with fixed 2D positions, and a Granite text decoder. The connector
also makes DeepStack features, which are added to the image tokens after the
first decoder layers.

| MLX checkpoint | Precision | Vision routing |
| --- | --- | --- |
| [`ibm-granite/granite-docling-v2-2b-mlx`](https://huggingface.co/ibm-granite/granite-docling-v2-2b-mlx) | 8-bit | Fixed |
| [`ibm-granite/granite-docling-v2-500m-mlx`](https://huggingface.co/ibm-granite/granite-docling-v2-500m-mlx) | BF16 | Coarse or fine, with a density router |

For custom quantization with `mlx_vlm.convert`, use IBM's original checkpoints.
[2B source weights](https://huggingface.co/ibm-granite/granite-docling-v2-2b) · [500M source weights](https://huggingface.co/ibm-granite/granite-docling-v2-500m)

The local Granite Docling processor uses Pillow for page tiling and resizing.

## Usage

Pass either MLX repo ID directly to `--model` or to `mlx_vlm.load()` in Python.

```sh
python -m mlx_vlm.generate \
  --model ibm-granite/granite-docling-v2-2b-mlx \
  --image page.png --prompt "<doclang>" \
  --max-tokens 4096 --temperature 0
```

Use `<doclang>` to convert the full page. To select tasks, give them in
brackets, for example `<doclang> [<table>, <layout>]`.

## Fine connector path

The 500M checkpoint has a fine connector path, which gives four times as many
image tokens per tile, for dense pages. Ask the processor for it:

```sh
python -m mlx_vlm.generate --model ibm-granite/granite-docling-v2-500m-mlx \
  --image page.png --prompt "<doclang>" --max-tokens 4096 --temperature 0 \
  --processor-kwargs '{"fine_route": true}'
```

In Python, pass `fine_route=True` to `generate`. For `batch_generate`, set
`processor.image_processor.fine_route = True` before the call.

Pass `fine_route="auto"` in Python or `--processor-kwargs '{"fine_route": "auto"}'`
on the CLI to use the 500M density router. For a multi-page prompt, `generate`
and `stream_generate` encode the tiles once and choose a connector path
independently for each page. With truncation enabled, the final prompt respects
the tokenizer's maximum length and truncation side. Increase `max_length` if
truncation would remove image tokens.

For batch generation, call `Model.predict_fine_route(pixel_values,
pixel_attention_mask)` with one page per batch row and group pages by the
returned route. Automatic routing requires the 500M checkpoint.

## Speculative decoding

Both MLX checkpoints include multi-token prediction heads in the `mtp/` directory.
They draft up to three tokens for each step of the model. The model verifies
the draft tokens, so greedy output does not change, except when two tokens
are equal within the precision of the weights. To use the 2B draft model,
download the checkpoint and point `--draft-model` at its `mtp/` directory.

```sh
hf download ibm-granite/granite-docling-v2-2b-mlx --local-dir ./granite-docling-v2-2b-mlx
python -m mlx_vlm.generate --model ./granite-docling-v2-2b-mlx \
  --draft-model ./granite-docling-v2-2b-mlx/mtp \
  --image page.png --prompt "<doclang>" --max-tokens 4096 --temperature 0
```

For an original checkpoint with embedded `mtp.layers.*` tensors, you can pass
its repo ID as the draft model. `mlx_vlm.convert --mtp` also writes the heads
to `<mlx-path>-mtp`, which you can give as the draft model.

The gain is largest for greedy decoding of one page at a time. In a batch,
each page accepts its own number of draft tokens, but the gain is smaller.
With sampling, the model accepts fewer draft tokens. The heads of the 500M
checkpoint accept fewer draft tokens, so they give little or no gain.

## Limits

- No tool calling: the chat template has no tool format.
