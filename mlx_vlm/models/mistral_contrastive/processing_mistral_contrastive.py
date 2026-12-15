# Copyright © 2026 Neywa Labs Inc.

import json
from pathlib import Path

import mlx.core as mx
import numpy as np
from PIL import Image
from transformers import AutoTokenizer

from ..base import install_auto_processor_patch


class MistralContrastiveImageProcessor:
    model_input_names = ["pixel_values"]

    def __init__(self, size=448, transform="keep_ratio", use_cv2_resize=True):
        if transform not in ("keep_ratio", "squash", "center_crop"):
            raise ValueError(f"Unknown transform: {transform}")
        if size <= 0 or (transform != "keep_ratio" and size % 28):
            raise ValueError(
                "Size must be positive and fixed-size transforms require a multiple of 28"
            )
        self.size = size
        self.transform = transform
        self.use_cv2_resize = use_cv2_resize

    def _process(self, image):
        if isinstance(image, Image.Image):
            pixels = np.asarray(image.convert("RGB"))
        else:
            pixels = np.asarray(image)
            if pixels.ndim == 3 and pixels.shape[0] == 3:
                pixels = pixels.transpose(1, 2, 0)
            if pixels.ndim != 3 or pixels.shape[-1] != 3 or pixels.dtype != np.uint8:
                raise ValueError("Expected a PIL image or uint8 RGB array")
        pixels = pixels.astype(np.float32) / 255.0
        height, width = pixels.shape[:2]
        if self.transform == "squash":
            new_h = new_w = self.size
        else:
            scale = self.size / (
                max(height, width)
                if self.transform == "keep_ratio"
                else min(height, width)
            )
            new_h, new_w = max(round(height * scale), 1), max(round(width * scale), 1)
            if self.transform == "keep_ratio":
                new_h, new_w = ((new_h + 27) // 28) * 28, ((new_w + 27) // 28) * 28
        if self.use_cv2_resize:
            import cv2

            pixels = cv2.resize(pixels, (new_w, new_h), interpolation=cv2.INTER_AREA)
        else:
            # Optional reference-compatible bicubic path; the default needs no Torch.
            import torch
            from torchvision.transforms.functional import InterpolationMode, resize

            pixels = (
                resize(
                    torch.from_numpy(pixels.transpose(2, 0, 1)),
                    [new_h, new_w],
                    interpolation=InterpolationMode.BICUBIC,
                    antialias=True,
                )
                .numpy()
                .transpose(1, 2, 0)
            )
        if self.transform == "center_crop":
            top, left = round((new_h - self.size) / 2), round((new_w - self.size) / 2)
            pixels = pixels[top : top + self.size, left : left + self.size]
        mean = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
        std = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)
        return ((pixels - mean) / std).transpose(2, 0, 1).copy()

    def __call__(self, images, return_tensors="mlx", **kwargs):
        if isinstance(images, Image.Image) or getattr(images, "ndim", 0) == 3:
            images = [images]
        values = [self._process(image) for image in images]
        if not values:
            raise ValueError("At least one image is required")
        if return_tensors not in (None, "np", "mlx"):
            raise ValueError("return_tensors must be 'np' or 'mlx'")
        if self.transform != "keep_ratio":
            values = np.stack(values)
            if return_tensors == "mlx":
                values = mx.array(values)
        elif return_tensors == "mlx":
            values = [mx.array(value) for value in values]
        return {"pixel_values": values}

    preprocess = __call__


class MistralContrastiveProcessor:
    def __init__(self, tokenizer, image_processor):
        self.tokenizer = tokenizer
        self.image_processor = image_processor

    @classmethod
    def from_pretrained(cls, path, **kwargs):
        from huggingface_hub import snapshot_download

        if not Path(path).is_dir():
            path = snapshot_download(
                path,
                revision=kwargs.get("revision"),
                allow_patterns=["*.json", "*.jinja"],
            )
        path = Path(path)
        config_path = path / "preprocessor_config.json"
        config = json.loads(config_path.read_text()) if config_path.exists() else {}
        config = {
            k: kwargs.get(k, config.get(k, default))
            for k, default in (
                ("size", 448),
                ("transform", "keep_ratio"),
                ("use_cv2_resize", True),
            )
        }
        tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=False)
        return cls(tokenizer, MistralContrastiveImageProcessor(**config))

    def save_pretrained(self, path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.tokenizer.save_pretrained(path)
        config = {
            key: getattr(self.image_processor, key)
            for key in ("size", "transform", "use_cv2_resize")
        }
        (path / "preprocessor_config.json").write_text(
            json.dumps(config, indent=2) + "\n"
        )

    def __call__(
        self, text=None, images=None, videos=None, return_tensors="mlx", **kwargs
    ):
        result = {}
        if text is not None:
            enc = self.tokenizer(
                text,
                padding=kwargs.get("padding", True),
                truncation=kwargs.get("truncation", False),
                return_tensors="np",
            )
            result.update(
                {
                    key: mx.array(value) if return_tensors == "mlx" else value
                    for key, value in enc.items()
                    if key in ("input_ids", "attention_mask")
                }
            )
        if images is not None:
            result.update(self.image_processor(images, return_tensors=return_tensors))
        if videos is not None:
            clips = []
            for frames in videos:
                values = self.image_processor(frames, return_tensors="np")[
                    "pixel_values"
                ]
                values = np.stack(values)
                clips.append(mx.array(values) if return_tensors == "mlx" else values)
            result["video_pixel_values"] = clips
        return result


install_auto_processor_patch("mistral_contrastive", MistralContrastiveProcessor)
