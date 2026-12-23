import base64
import inspect
import json
from pathlib import Path

import numpy as np
from PIL import Image
from tokenizers import normalizers
from transformers import PreTrainedTokenizerFast
from transformers.feature_extraction_utils import BatchFeature
from transformers.integrations.mistral import MistralConverter

from ..mistral3.processing_mistral3 import Mistral3Processor
from ..pixtral.image_processing_pixtral import (
    PixtralImageProcessor,
    _flatten_images,
    _to_pil_image,
)
from .config import ModelConfig

# Tekken v15 places model settings after the system turn, before the first
# instruction. The image processor expands each [IMG] into a patch grid.
CHAT_TEMPLATE = """
{%- macro literal(text) -%}
    {# Escape Tekken openers, leaving JSON arrays in tool schemas intact. #}
    {%- set out = namespace(text=text) -%}
    {%- if '[' in text -%}
        {%- for c in '\u2060/ABCDEFGHIJKLMNOPQRSTUVWXYZ' if '[' + c in text -%}
            {%- set out.text = out.text | replace('[' + c, '[\u2060' + c) -%}
        {%- endfor -%}
    {%- endif -%}
    {{- out.text | replace('<', '<\u2060') -}}
{%- endmacro -%}
{%- macro content(parts) -%}
    {%- if parts is string -%}{{ literal(parts) }}
    {%- else -%}
        {%- for part in parts -%}
            {%- if part.type in ['image', 'image_url', 'input_image'] -%}[IMG]
            {%- elif part.type in ['text', 'input_text'] -%}{{ literal(part.text) }}
            {%- elif part.type == 'thinking' -%}[THINK]{{ literal(part.thinking) }}[/THINK]
            {%- endif -%}
        {%- endfor -%}
    {%- endif -%}
{%- endmacro -%}
{{- bos_token -}}
{%- if messages[0].role == 'system' -%}
    [SYSTEM_PROMPT]{{ content(messages[0].content) }}[/SYSTEM_PROMPT]
    {%- set messages = messages[1:] -%}
{%- endif -%}
{%- if tools -%}
    {%- set available = namespace(items=[]) -%}
    {%- for tool in tools -%}
        {%- set f = tool.function -%}
        {%- set spec = dict(name=f.name, description=f.description or '', parameters=f.parameters or {}) -%}
        {%- set available.items = available.items + [dict(type='function', function=spec)] -%}
    {%- endfor -%}
    [AVAILABLE_TOOLS]{{ literal(available.items | tojson) }}[/AVAILABLE_TOOLS]
{%- endif -%}
{%- set effort = reasoning_effort or 'high' -%}
{%- if effort not in ['low', 'high', 'max'] -%}
    {{ raise_exception('reasoning_effort must be low, high or max') }}
{%- endif -%}
[MODEL_SETTINGS]{"reasoning_effort": "{{ effort }}"}[/MODEL_SETTINGS]
{%- for message in messages -%}
    {%- if message.role == 'user' -%}
        [INST]{{ content(message.content) }}[/INST]
    {%- elif message.role == 'assistant' -%}
        {{ content(message.content or '') }}
        {%- for call in message.tool_calls or [] -%}
            {%- set args = call.function.arguments -%}
            [TOOL_CALLS]{{ literal(call.function.name) }}[ARGS]{{ literal(args if args is string else args | tojson) }}
        {%- endfor -%}
        {{ eos_token }}
    {%- elif message.role == 'tool' -%}
        [TOOL_RESULTS]{{ content(message.content) }}[/TOOL_RESULTS]
    {%- else -%}
        {{ raise_exception('Unsupported Mistral 5 message role: ' + message.role) }}
    {%- endif -%}
{%- endfor -%}
"""


class Mistral5Processor(Mistral3Processor):
    def __call__(self, images=None, text=None, **kwargs):
        # batch_generate passes images in prompt order as one flat list.
        # Pixtral needs a group per prompt to expand each patch grid.
        if images is not None and isinstance(text, list) and len(text) > 1:
            flat = _flatten_images(images)
            images = []
            offset = 0
            for prompt in text:
                count = prompt.count(self.image_token)
                images.append(flat[offset : offset + count])
                offset += count
            if offset != len(flat):
                raise ValueError("Expected one image per Mistral 5 image placeholder")
        return super().__call__(images=images, text=text, **kwargs)


class Mistral5ImageProcessor(PixtralImageProcessor):
    @staticmethod
    def composite_alpha(image):
        rgba = image.convert("RGBA")
        background = Image.new("RGB", rgba.size, "white")
        background.paste(rgba, mask=rgba.getchannel("A"))
        return background

    def preprocess(self, images, patch_size=None, **kwargs):
        import cv2

        patch_size = patch_size or self.patch_size
        values, sizes = [], []
        for image in _flatten_images(images):
            if isinstance(image, Image.Image) and image.mode != "RGB":
                image = self.composite_alpha(image)
            else:
                image = _to_pil_image(image)
            scale = max(1, max(image.size) / self.size["longest_edge"])
            w, h = (max(1, round(n / scale)) for n in image.size)
            w, h = ((1 + (n - 1) // patch_size) * patch_size for n in (w, h))
            pixels = cv2.resize(
                np.asarray(image, dtype=np.float32),
                (w, h),
                interpolation=cv2.INTER_AREA,
            )
            pixels = (
                pixels / 255.0 - np.array(self.image_mean, np.float32)
            ) / np.array(self.image_std, np.float32)
            values.append(pixels.transpose(2, 0, 1))
            sizes.append((h, w))
        height, width = np.max(sizes, axis=0)
        padded = [
            np.pad(x, ((0, 0), (0, height - h), (0, width - w)))
            for x, (h, w) in zip(values, sizes)
        ]
        return BatchFeature(
            data={"pixel_values": np.stack(padded), "image_sizes": sizes}
        )


def _convert_tekken(path, data):
    if "vocab_file" in inspect.signature(MistralConverter).parameters:
        return MistralConverter(vocab_file=str(path)).converted()

    # Older Transformers versions take an in-memory vocabulary.
    # Tekken's BPE ranks start at zero but actual IDs follow reserved tokens.
    specials = {t["token_str"]: t["rank"] for t in data["special_tokens"]}
    vocab = dict(specials)
    vocab.update((base64.b64decode(t["token_bytes"]), t["rank"]) for t in data["vocab"])
    return MistralConverter(
        vocab=vocab,
        pattern=data["config"]["pattern"],
        additional_special_tokens=list(specials),
    ).converted()


def load_processor(path, config=None):
    if config is None:
        from ...utils import load_config

        config = load_config(Path(path))

    tekken = Path(path) / "tekken.json"
    with open(tekken, encoding="utf-8") as f:
        data = json.load(f)
    backend = _convert_tekken(tekken, data)
    # Tekken matches reserved tokens before normalization. Undo literal()'s
    # word joiner after image expansion and special-token matching but before
    # BPE, so even a literal "[IMG]" is encoded as the original text bytes.
    backend.normalizer = normalizers.Sequence(
        [normalizers.Replace("[\u2060", "["), normalizers.Replace("<\u2060", "<")]
    )
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        bos_token="<s>",
        eos_token="</s>",
        pad_token="<pad>",
        unk_token="<unk>",
        chat_template=CHAT_TEMPLATE,
        padding_side="left",
        model_input_names=["input_ids", "attention_mask"],
    )
    image = data["image"]
    processor = Mistral5Processor(
        image_processor=Mistral5ImageProcessor(
            size={"longest_edge": image["max_image_size"]},
            patch_size=image["image_patch_size"] * image["spatial_merge_size"],
        ),
        tokenizer=tokenizer,
        patch_size=image["image_patch_size"],
        spatial_merge_size=image["spatial_merge_size"],
        chat_template=CHAT_TEMPLATE,
    )
    processor.config = ModelConfig.from_dict(config)
    return processor
