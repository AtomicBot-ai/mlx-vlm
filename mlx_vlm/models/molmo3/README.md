# Molmo3

Native MLX inference and conversion for [Ai2's Molmo3 collection](https://huggingface.co/collections/allenai/molmo3), including image and video understanding, pointing, segmentation, and grounding feedback in follow-up prompts. Both released configurations, Molmo3-4B and Molmo3-8B, use this implementation.

The processor and grounding implementation are adapted from Ai2's [Apache-2.0 source](https://huggingface.co/allenai/Molmo3-4B/tree/main). Inference and image preprocessing do not require PyTorch or remote Python code.

## Convert and describe an image

```sh
python -m mlx_vlm convert --hf-path allenai/Molmo3-4B \
  --mlx-path ./Molmo3-4B-4bit --dtype bfloat16 -q --q-bits 4 --q-group-size 64
python -m mlx_vlm generate --model ./Molmo3-4B-4bit \
  --image coffee.png --prompt "Describe this image." --max-tokens 128
```

Conversion supports BF16, affine 4/5/6/8-bit, MXFP4, NVFP4, and MXFP8. Quantization applies to the decoder's linear projections and output head. The image encoder, connector, spatial heads, and split token embeddings retain their floating-point precision.

## Read points and masks

Grounding tokens select patches through separate heads. Decode them with the same image and the grounding results from that generation's cache:

```python
from PIL import Image
from mlx_vlm import generate, load
from mlx_vlm.prompt_utils import apply_chat_template

model, processor = load("./Molmo3-4B-4bit", trust_remote_code=False)
image = Image.open("coffee.png").convert("RGB")
cache = model.make_cache()
prompt = apply_chat_template(
    processor, model.config, "Point to the spoon.", num_images=1
)
result = generate(
    model, processor, prompt, image=[image], prompt_cache=cache,
    max_tokens=128, temperature=0, verbose=False,
)
document = processor.decode_text(
    result.text, model.grounding(cache)[0], images=[image]
)
print(document)
```

Use `Segment the spoon.` to return a COCO RLE mask. `processor.rle_to_mask(document["multi_modal"][0]["masks"][0])` produces a boolean image mask. Point coordinates are in the original image's pixel space, with normalized coordinates alongside them. The processor also decodes the model's structured 3D and tracking outputs; these tasks have not been comprehensively evaluated here.

To continue a grounded conversation, keep the generated token IDs and use `processor.answer_message(ids, grounding)` as the assistant message. Call `processor.apply_chat_template(messages, images=[image], tokenize=True)` to build the next prompt's `input_point_ids`. Start a fresh cache and pass the returned inputs to the model. Grounding metadata cannot be represented by the generated text alone.

## Video

```sh
python -m mlx_vlm generate --model ./Molmo3-4B-4bit \
  --video clip.mp4 --prompt "Describe the video." --max-tokens 128
```

The shared video loader supplies sampled frames and timestamps. The processor also accepts `videos=[{"frames": frames, "timestamps": timestamps}]` directly. Its separate `load_video()` convenience method requires the optional `av` package.

## Validation and limits

Molmo3-4B was checked with real text, image, point, and mask generation in all eight formats above. BF16 reproduced the reference coffee-image caption and spoon point; its spoon mask had 0.996 IoU against the upstream Transformers BF16 result. The 4-bit model was also checked with multiple images, video, and a grounded follow-up. These are functional checks, not a quality benchmark. The 8B configuration is covered by the same architecture; full 8B inference has not been validated.

Image attention is bidirectional within each image span, so chunked prefill is disabled. Grounding state belongs to the individual prompt cache. Continuous batching, saved/shared prefix caches, speculative decoding, and KV-cache quantization are not supported for this port. Use a fresh cache for each complete multimodal prompt.
