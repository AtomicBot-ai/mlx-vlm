# Mistral Multimodal Embed (Clipstral)

Native MLX support for [Mistral-Multimodal-Embed-1B](https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B): independent text, image, and video encoders producing normalized 1,024-dimensional FP32 embeddings. The model is an encoder, not a text generator.

```python
from PIL import Image
from mlx_vlm import load

model, processor = load(
    "nativ-community/Mistral-Multimodal-Embed-1B-4bit",
    trust_remote_code=False,
)
inputs = processor(
    text=["a windmill", "a gothic cathedral"],
    images=[Image.open("image.jpg")],
)
output = model(**inputs)
print(output.image_embeds @ output.text_embeds.T)  # cosine similarities
```

`get_text_features(input_ids, attention_mask)` supports padded batches and pools at the first EOS token. The source tokenizer inserts BOS/EOS; preserve these tokens. Pass `normalize=False` to obtain raw text projections for averaging class prototypes.

`get_image_features(pixel_values)` accepts an `(N, 3, H, W)` array or a list of `(3, H, W)` arrays. Equal-size images are batched without padding or cross-image attention. The image processor defaults to OpenCV `INTER_AREA`, preserves aspect ratio, and rounds dimensions up to multiples of 28 at a 448-pixel maximum side. It also supports `squash` and `center_crop`. Set `processor.image_processor.size = 224` for a smaller input. The optional `use_cv2_resize=False` path uses the reference TorchVision bicubic resizer and requires Torch/TorchVision; the default path does not.

For video, decode and sample frames before calling the processor. Mistral evaluated 16 evenly sampled frames per clip:

```python
# frames is a list of RGB PIL images from one video, in temporal order.
inputs = processor(videos=[frames])
video_embeds = model.get_video_features(inputs["video_pixel_values"])
```

Each clip must have a consistent frame size. `get_video_features` accepts `(B, T, 3, H, W)` or a list of `(T, 3, H, W)` clips; clips may differ in length or resolution. Video uses the learned temporal encoder with 3D RoPE, not frame-embedding averaging. The forward method accepts text plus images or text plus videos and returns normalized embeddings and scaled similarity logits; it also accepts any single modality.

The embedding loader and `/v1/embeddings` support text and image requests. The server uses the shared `prepare_inputs()` helper and model forward call, with no chat prompt for dual encoders. Image requests run in chunks of up to 16 by default; configure a positive batch size with `--embedding-image-batch-size`, `MLX_VLM_EMBEDDING_IMAGE_BATCH_SIZE`, or the live `embedding_image_batch_size` setting. Mixed text/image ordering is preserved; models without independent encoders retain single-image processing. Use the Python API for video.

## Conversion

```bash
python -m mlx_vlm convert \
  --hf-path mistralai/Mistral-Multimodal-Embed-1B \
  --revision 4d0e936674cff0439f1727058fcf98fc15066090 \
  --mlx-path ./clipstral-4bit --dtype bfloat16 \
  -q --q-mode affine --q-bits 4 --q-group-size 64
```

The quantization predicate compresses the text embedding table and text transformer linear layers. Both visual towers, normalization parameters, and final embedding projections remain floating point; `logit_scale` stays FP32. Supported exports are BF16, affine 4/5/6/8-bit (group 64), MXFP4 (group 32), NVFP4 (group 16), and MXFP8 (group 32). Each quant is converted directly from the source BF16 weights. The runtime keeps Q/K/V and gate/up projections separate, uses the shared compiled SwiGLU, and keeps RMSNorm accumulation in the native kernel.

## Validation

The port follows Mistral's adjacent-pair 1D/2D RoPE, channel-first patch-unfold ordering, EOS text pooling, max image pooling, and rotate-half 3D temporal RoPE. Small randomly initialized FP32 models matched the reference CPU implementation across text, images, and video with maximum absolute errors below `2.1e-7`. The three default OpenCV resize modes matched reference pixels exactly on the sample images.

Full-checkpoint checks used eight English/French/Polish/Chinese texts, two different-size reference images, and one 16-frame reference video at 224 pixels. Every export reloaded and produced finite unit-length FP32 embeddings. All three English retrieval examples retained their expected top match. The minimum text-embedding cosine similarities against the source FP32 implementation were:

| Export | Minimum text cosine |
| --- | ---: |
| BF16 | 0.9999 |
| 4-bit | 0.9759 |
| 5-bit | 0.9959 |
| 6-bit | 0.9991 |
| 8-bit | 0.9996 |
| MXFP4 | 0.9711 |
| NVFP4 | 0.9525 |
| MXFP8 | 0.9990 |

The unquantized visual paths have minimum image/video agreement of 0.9958/0.9994 against the FP32 reference. In the published checkpoints, all 319 unquantized tensors in each quantized export (and all 418 tensors in BF16) match source values and dtypes exactly after the convolution-layout mapping. These are numerical parity and smoke checks, not retrieval benchmark scores, long-context validation, or high-resolution evaluation. Lower-bit text drift can affect ranking on larger candidate sets.

Validated with MLX 0.32.5, Transformers 5.23.0, and PyTorch 2.15.0 for the reference only. Source: [Mistral AI implementation](https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B/tree/4d0e936674cff0439f1727058fcf98fc15066090), licensed under [Apache-2.0](https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B/blob/4d0e936674cff0439f1727058fcf98fc15066090/LICENSE).
