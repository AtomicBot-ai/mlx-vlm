import itertools
import json
import math
from dataclasses import dataclass, fields
from pathlib import Path
from typing import List, Optional, Union

import numpy as np
from PIL import Image
from transformers.feature_extraction_utils import BatchFeature
from transformers.image_processing_utils import ImageProcessingMixin
from transformers.processing_utils import ProcessorMixin

from ..base import install_auto_processor_patch, load_chat_template, to_mlx
from ..muse_spark.processing_muse_spark import (
    _extract_final_channel,
    expand_media,
    video_replacements,
)
from ..muse_spark.video_processing import MuseSparkVideoProcessor
from .config import ModelConfig, video_pool_factor


def smart_resize(height: int, width: int, patch_size: int, max_tokens: int):
    ideal_h = height / patch_size
    ideal_w = width / patch_size
    ratio = ideal_w / ideal_h if ideal_h > 0 else 1.0
    if ideal_h * ideal_w > max_tokens:
        ideal_h = math.sqrt(max_tokens / ratio)
        ideal_w = ideal_h * ratio
    candidates = set(
        itertools.product(
            (math.floor(ideal_h), math.ceil(ideal_h)),
            (math.floor(ideal_w), math.ceil(ideal_w)),
        )
    )
    candidates = [
        (h, w) for h, w in candidates if h >= 1 and w >= 1 and h * w <= max_tokens
    ]
    if not candidates:
        candidates = [(max(1, round(ideal_h)), max(1, round(ideal_w)))]
    patch_h, patch_w = min(
        candidates, key=lambda grid: abs(grid[0] / grid[1] - height / width)
    )
    return patch_h * patch_size, patch_w * patch_size


def _to_pil(image):
    if isinstance(image, (str, Path)):
        image = Image.open(image)
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    array = np.asarray(image)
    if array.ndim == 3 and array.shape[0] in (1, 3, 4):
        array = np.transpose(array, (1, 2, 0))
    if array.dtype != np.uint8:
        if array.max() <= 1.0:
            array = array * 255.0
        array = np.clip(array, 0, 255).astype(np.uint8)
    return Image.fromarray(array).convert("RGB")


class MuseGlimmerImageProcessor(ImageProcessingMixin):
    model_input_names = ["pixel_values", "image_grid_thw"]

    def __init__(
        self,
        patch_size: int = 14,
        temporal_patch_size: int = 2,
        merge_size: int = 2,
        max_image_tokens: int = 4096,
        image_mean: Optional[List[float]] = None,
        image_std: Optional[List[float]] = None,
        rescale_factor: float = 1 / 255.0,
        **kwargs,
    ):
        self.patch_size = patch_size
        self.temporal_patch_size = temporal_patch_size
        self.merge_size = merge_size
        self.max_image_tokens = max_image_tokens
        self.image_mean = image_mean or [0.5, 0.5, 0.5]
        self.image_std = image_std or [0.5, 0.5, 0.5]
        self.rescale_factor = rescale_factor

    def _process_one(self, image):
        image = _to_pil(image)
        width, height = image.size
        resized_h, resized_w = smart_resize(
            height,
            width,
            self.patch_size * self.merge_size,
            self.max_image_tokens,
        )
        image = image.resize((resized_w, resized_h), resample=Image.Resampling.LANCZOS)
        array = np.asarray(image, dtype=np.float32).transpose(2, 0, 1)
        array *= self.rescale_factor
        mean = np.asarray(self.image_mean, dtype=np.float32)[:, None, None]
        std = np.asarray(self.image_std, dtype=np.float32)[:, None, None]
        array = (array - mean) / std

        channels = array.shape[0]
        grid_h = resized_h // self.patch_size
        grid_w = resized_w // self.patch_size
        patches = array.reshape(
            channels,
            grid_h,
            self.patch_size,
            grid_w,
            self.patch_size,
        ).transpose(1, 3, 0, 2, 4)
        patches = np.repeat(patches[:, :, None, ...], self.temporal_patch_size, axis=2)
        patches = patches.reshape(
            grid_h * grid_w,
            self.temporal_patch_size * channels * self.patch_size * self.patch_size,
        )
        return patches, [1, grid_h, grid_w]

    def __call__(self, images, **kwargs):
        if not isinstance(images, list):
            images = [images]
        processed = [self._process_one(image) for image in images]
        return {
            "pixel_values": np.concatenate([item[0] for item in processed], axis=0),
            "image_grid_thw": np.asarray(
                [item[1] for item in processed], dtype=np.int64
            ),
        }

    def preprocess(self, images, **kwargs):
        return self(images, **kwargs)


@dataclass
class MuseGlimmerVideoProcessor(MuseSparkVideoProcessor):
    """Glimmer pools spatial patches before the normal merge step."""

    video_compression_ratio: int = 1
    frame_timestamp_format: str = "Time: {timestamp:.1f}s"

    def __post_init__(self):
        super().__post_init__()
        video_pool_factor(self.video_compression_ratio)

    def _preprocess(self, frames):
        return super()._preprocess(
            frames, pool_factor=video_pool_factor(self.video_compression_ratio)
        )


class MuseGlimmerProcessor(ProcessorMixin):
    attributes = ["image_processor", "tokenizer"]
    valid_kwargs = ["chat_template"]
    image_processor_class = "AutoImageProcessor"
    tokenizer_class = "AutoTokenizer"

    def check_argument_for_proper_class(self, argument_name, argument):
        return type(argument)

    def __init__(
        self,
        image_processor=None,
        tokenizer=None,
        chat_template=None,
        config=None,
        **kwargs,
    ):
        self.image_token = "<|patch|>"
        self.image_start_token = "<|image_start|>"
        self.image_end_token = "<|image_end|>"
        self.video_token = "<|video|>"
        self.image_token_id = tokenizer.convert_tokens_to_ids(self.image_token)
        self.video_token_id = tokenizer.convert_tokens_to_ids(self.video_token)
        # ProcessorMixin requires every declared processor to be present on save.
        self.video_processor = kwargs.pop("video_processor", None)
        super().__init__(
            image_processor,
            tokenizer,
            chat_template=chat_template,
            **kwargs,
        )
        self.config = config

    def __call__(
        self,
        images=None,
        text: Optional[Union[str, List[str]]] = None,
        videos=None,
        video_metadata=None,
        fps=None,
        **kwargs,
    ):
        text = list(text) if isinstance(text, list) else [text]
        media = {}
        if images is not None:
            media.update(self.image_processor(images=images))
            merge = self.image_processor.merge_size**2
            text = expand_media(
                text,
                self.image_token,
                [
                    self.image_start_token
                    + self.image_token * int(np.prod(grid) // merge)
                    + self.image_end_token
                    for grid in media["image_grid_thw"]
                ],
            )
        if videos is not None:
            if self.video_processor is None:
                raise ValueError("This Muse Glimmer checkpoint has no video processor.")
            media.update(
                self.video_processor(videos, video_metadata=video_metadata, fps=fps)
            )
            replacements = video_replacements(
                self.video_token,
                self.video_processor,
                media,
                self.video_processor.video_compression_ratio,
            )
            text = expand_media(text, self.video_token, replacements)

        return_tensors = kwargs.pop("return_tensors", None)
        text_inputs = self.tokenizer(text, **kwargs)
        data = to_mlx({**text_inputs, **media})
        return BatchFeature(data=data, tensor_type=return_tensors)

    def batch_decode(self, *args, **kwargs):
        return self.tokenizer.batch_decode(*args, **kwargs)

    def decode(self, *args, **kwargs):
        return self.tokenizer.decode(*args, **kwargs)

    def clean_output(self, text: str) -> str:
        """Return only the final ``to=user`` channel body.

        Muse Glimmer emits a Harmony-style channel transcript (a ``to=self``
        reasoning channel followed by the ``to=user`` answer) whose markers are
        non-special and leak into decoded text, so keep just the answer.
        """
        return _extract_final_channel(text)

    def to_dict(self):
        output = super().to_dict()
        # The model config is not part of the processor config.
        output.pop("config", None)
        if self.video_processor is not None:
            output["video_processor"] = self.video_processor.to_dict()
        return output

    @property
    def model_input_names(self):
        return list(
            dict.fromkeys(
                self.tokenizer.model_input_names
                + self.image_processor.model_input_names
                + (
                    self.video_processor.model_input_names
                    if self.video_processor is not None
                    else []
                )
            )
        )

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, **kwargs):
        from transformers import AutoTokenizer, PreTrainedConfig

        kwargs.pop("use_fast", None)
        kwargs.pop("trust_remote_code", None)
        model_config = kwargs.pop("config", None)
        tokenizer = AutoTokenizer.from_pretrained(
            pretrained_model_name_or_path, **kwargs
        )
        load_chat_template(tokenizer, pretrained_model_name_or_path)

        if model_config is None:
            config_dict, _ = PreTrainedConfig.get_config_dict(
                pretrained_model_name_or_path, **kwargs
            )
            model_config = ModelConfig.from_dict(config_dict)
        elif isinstance(model_config, dict):
            model_config = ModelConfig.from_dict(model_config)

        config_path = Path(pretrained_model_name_or_path) / "processor_config.json"
        processor_config = (
            json.loads(config_path.read_text()) if config_path.exists() else {}
        )
        image_config = processor_config.get("image_processor", processor_config)
        vision = model_config.vision_config
        video_config = processor_config.get("video_processor") or {}
        video_processor = None
        if video_config or vision.video_compression_ratio > 1:
            video_args = {
                field.name: video_config[field.name]
                for field in fields(MuseGlimmerVideoProcessor)
                if field.name in video_config
            }
            ratio = video_args.get(
                "video_compression_ratio", vision.video_compression_ratio
            )
            if ratio != vision.video_compression_ratio:
                raise ValueError(
                    "Processor and model video_compression_ratio must match."
                )
            video_args.update(
                patch_size=vision.patch_size,
                temporal_patch_size=vision.patch_temporal,
                merge_size=vision.merge_size,
                video_compression_ratio=ratio,
            )
            video_processor = MuseGlimmerVideoProcessor(**video_args)
        return cls(
            image_processor=MuseGlimmerImageProcessor(**image_config),
            video_processor=video_processor,
            tokenizer=tokenizer,
            chat_template=getattr(tokenizer, "chat_template", None),
            config=model_config,
        )


install_auto_processor_patch("muse_glimmer", MuseGlimmerProcessor)
