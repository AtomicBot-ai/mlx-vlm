# Copyright 2026 the HuggingFace Team. All rights reserved.
# Adapted for MLX from Transformers' Inkling2 implementation.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


import json
import math
from pathlib import Path

import mlx.core as mx
import numpy as np
from PIL import Image
from transformers import AutoTokenizer
from transformers.image_processing_utils import BaseImageProcessor, BatchFeature
from transformers.processing_utils import ProcessorMixin

from ..base import install_auto_processor_patch, load_chat_template


def _normalize_response_template(template):
    """Copy legacy text-field joins out of the Transformers schema."""
    if not isinstance(template, dict):
        return template, {}
    fields = {}
    joiners = {}
    changed = False
    for name, field in template.get("fields", {}).items():
        if (
            isinstance(field, dict)
            and field.get("content", "text") == "text"
            and isinstance(field.get("join"), str)
        ):
            changed = True
            if field.get("repeats"):
                joiners[name] = field["join"]
            field = {key: value for key, value in field.items() if key != "join"}
        fields[name] = field
    return ({**template, "fields": fields} if changed else template), joiners


def _join_response_fields(parsed, joiners):
    if isinstance(parsed, list):
        return [_join_response_fields(message, joiners) for message in parsed]
    if not isinstance(parsed, dict):
        return parsed
    parsed = dict(parsed)
    for name, separator in joiners.items():
        value = parsed.get(name)
        if isinstance(value, list) and all(isinstance(part, str) for part in value):
            parsed[name] = separator.join(value)
    return parsed


class _Inkling2ResponseParser:
    """Preserve legacy joins in both incremental events and the final message."""

    def __init__(self, parser, joiners):
        self._parser = parser
        self._joiners = joiners
        self._opened_fields = {
            event.get("field")
            for event in parser.initial_events
            if event.get("type") == "region_open"
        }

    def __getattr__(self, name):
        return getattr(self._parser, name)

    def _join_events(self, events):
        result = []
        for event in events:
            result.append(event)
            if event.get("type") == "region_open":
                field = event.get("field")
                separator = self._joiners.get(field, "")
                if field in self._opened_fields and separator:
                    result.append(
                        {"type": "region_chunk", "field": field, "text": separator}
                    )
                self._opened_fields.add(field)
        return result

    def feed(self, text):
        return self._join_events(self._parser.feed(text))

    def finalize(self):
        message, events = self._parser.finalize()
        return _join_response_fields(message, self._joiners), self._join_events(events)


class _Inkling2Tokenizer:
    """Expose Inkling parsing through the tokenizer API used by existing callers."""

    def __init__(self, tokenizer):
        self._tokenizer = tokenizer
        self._response_template, self._joiners = _normalize_response_template(
            tokenizer.response_template
        )

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "_tokenizer"), name)

    def __setattr__(self, name, value):
        if name.startswith("_"):
            object.__setattr__(self, name, value)
        else:
            setattr(self._tokenizer, name, value)
            if name == "response_template":
                self._response_template, self._joiners = _normalize_response_template(
                    value
                )

    def __call__(self, *args, **kwargs):
        return self._tokenizer(*args, **kwargs)

    def __len__(self):
        return len(self._tokenizer)

    @property
    def response_template(self):
        return self._response_template

    def _parsing_template(self, schema):
        if schema is None:
            return self._response_template, self._joiners
        template, joiners = _normalize_response_template(schema)
        if not isinstance(template, dict):
            return template, joiners
        # A caller may select text fields and replace tool parsing rules. Carry
        # joins only for our original field objects, not an explicit new schema.
        for name, separator in self._joiners.items():
            if template["fields"].get(name) is self._response_template["fields"][name]:
                joiners.setdefault(name, separator)
        return template, joiners

    def parse_response(self, response, schema=None, *, prefix=None, tools=None):
        template, joiners = self._parsing_template(schema)
        parsed = self._tokenizer.parse_response(
            response, template, prefix=prefix, tools=tools
        )
        return _join_response_fields(parsed, joiners)

    def get_response_parser(self, response_template=None, *, prefix=None, tools=None):
        template, joiners = self._parsing_template(response_template)
        parser = self._tokenizer.get_response_parser(
            template, prefix=prefix, tools=tools
        )
        return _Inkling2ResponseParser(parser, joiners) if joiners else parser


class Inkling2ImageProcessor(BaseImageProcessor):
    model_input_names = ["pixel_values", "image_grid_thw"]

    def __init__(
        self,
        size=None,
        image_mean=None,
        image_std=None,
        rescale_factor=1 / 255,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.size = size or {"height": 40, "width": 40}
        self.image_mean = image_mean or [0.5, 0.5, 0.5]
        self.image_std = image_std or [0.5, 0.5, 0.5]
        self.rescale_factor = rescale_factor

    def preprocess(self, images, **kwargs):
        if not isinstance(images, (list, tuple)):
            images = [images]
        patches, grids = [], []
        ph, pw = self.size["height"], self.size["width"]
        for image in images:
            if isinstance(image, Image.Image):
                image = np.asarray(
                    image.convert("RGBA" if image.has_transparency_data else "RGB")
                )
            else:
                image = np.asarray(image)
                if (
                    image.ndim == 3
                    and image.shape[-1] not in (1, 3, 4)
                    and image.shape[0] in (1, 3, 4)
                ):
                    image = image.transpose(1, 2, 0)
            if image.ndim == 2:
                image = np.repeat(image[..., None], 3, axis=-1)
            if image.shape[-1] == 1:
                image = np.repeat(image, 3, axis=-1)
            height, width, channels = image.shape
            if channels == 4:
                yy, xx = np.indices((height, width))
                background = np.where((yy // 8 + xx // 8) % 2 == 0, 204, 153)[..., None]
                rgba = image.astype(np.int32)
                alpha = rgba[..., 3:4]
                image = (
                    (rgba[..., :3] * alpha + background * (255 - alpha) + 127) // 255
                ).astype(np.uint8)
            elif channels != 3:
                raise ValueError("Inkling 2 expects grayscale, RGB, or RGBA images")
            rows, cols = math.ceil(height / ph), math.ceil(width / pw)
            padded = np.full((rows * ph, cols * pw, 3), -1, np.float32)
            padded[:height, :width] = image
            padded = (
                padded * self.rescale_factor - np.array(self.image_mean, np.float32)
            ) / np.array(self.image_std, np.float32)
            patches.append(
                padded.reshape(rows, ph, cols, pw, 3)
                .transpose(0, 2, 1, 3, 4)
                .reshape(rows * cols, ph, pw, 3)
            )
            grids.append([1, rows, cols])
        return BatchFeature(
            {
                "pixel_values": mx.array(np.concatenate(patches)),
                "image_grid_thw": mx.array(grids),
            }
        )

    def __call__(self, images, **kwargs):
        return self.preprocess(images, **kwargs)


class Inkling2Processor(ProcessorMixin):
    attributes = ["image_processor", "tokenizer"]
    image_processor_class = "Inkling2ImageProcessor"
    tokenizer_class = "AutoTokenizer"
    valid_kwargs = ["chat_template", "image_token"]

    def __init__(
        self,
        image_processor=None,
        tokenizer=None,
        chat_template=None,
        image_token="<|unused_200054|>",
    ):
        if isinstance(tokenizer, _Inkling2Tokenizer):
            tokenizer = tokenizer._tokenizer
        self.image_token = image_token
        self.image_token_id = tokenizer.convert_tokens_to_ids(image_token)
        super().__init__(image_processor, tokenizer, chat_template=chat_template)
        if isinstance(getattr(tokenizer, "response_template", None), dict):
            self.tokenizer = _Inkling2Tokenizer(tokenizer)

    def __call__(self, images=None, text=None, padding_side="left", **kwargs):
        image_inputs = self.image_processor(images) if images is not None else {}
        texts = [text] if isinstance(text, str) else list(text or [])
        counts = [
            int(np.prod(g))
            for g in np.asarray(image_inputs.get("image_grid_thw", [])).tolist()
        ]
        index = 0
        expanded = []
        for item in texts:
            parts = item.split(self.image_token)
            output = parts[0]
            for part in parts[1:]:
                if index >= len(counts):
                    raise ValueError("More image placeholders than images")
                output += self.image_token * counts[index] + part
                index += 1
            expanded.append(output)
        if texts and index != len(counts):
            raise ValueError("More images than image placeholders")
        text_inputs = {}
        if expanded:
            all_ids = [
                self.tokenizer.encode(t, add_special_tokens=False) for t in expanded
            ]
            length = max(map(len, all_ids))
            input_ids, masks = [], []
            for ids in all_ids:
                padding = [self.tokenizer.pad_token_id or 0] * (length - len(ids))
                mask = [1] * len(ids)
                zeros = [0] * len(padding)
                input_ids.append(
                    padding + ids if padding_side == "left" else ids + padding
                )
                masks.append(zeros + mask if padding_side == "left" else mask + zeros)
            text_inputs = {
                "input_ids": mx.array(input_ids),
                "attention_mask": mx.array(masks),
            }
        return BatchFeature({**text_inputs, **image_inputs})

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, **kwargs):
        from huggingface_hub import snapshot_download

        path = Path(pretrained_model_name_or_path)
        if not path.is_dir():
            path = Path(
                snapshot_download(
                    str(pretrained_model_name_or_path),
                    allow_patterns=["*.json", "*.jinja"],
                    revision=kwargs.get("revision"),
                )
            )
        tokenizer = AutoTokenizer.from_pretrained(
            path, trust_remote_code=False, local_files_only=True
        )
        config = json.loads((path / "config.json").read_text())
        eos = config.get("eos_token_id", 200006)
        eos = eos[0] if isinstance(eos, list) else eos
        if tokenizer.eos_token_id is None:
            tokenizer.eos_token = tokenizer.convert_ids_to_tokens(eos)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        load_chat_template(tokenizer, path)
        processor_config = (
            json.loads((path / "processor_config.json").read_text())
            if (path / "processor_config.json").exists()
            else {}
        )
        return cls(
            Inkling2ImageProcessor(**processor_config.get("image_processor", {})),
            tokenizer,
            tokenizer.chat_template,
            processor_config.get("image_token", "<|unused_200054|>"),
        )

    def get_response_parser(self, *args, **kwargs):
        return self.tokenizer.get_response_parser(*args, **kwargs)

    def decode(self, *args, **kwargs):
        return self.tokenizer.decode(*args, **kwargs)

    def batch_decode(self, *args, **kwargs):
        return self.tokenizer.batch_decode(*args, **kwargs)

    @property
    def model_input_names(self):
        return ["input_ids", "attention_mask", "pixel_values", "image_grid_thw"]


install_auto_processor_patch(["inkling2", "inkling2_loop"], Inkling2Processor)
