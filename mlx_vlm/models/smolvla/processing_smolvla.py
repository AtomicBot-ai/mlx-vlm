"""Inputs for SmolVLA, matching LeRobot's SmolVLA pre- and post-processors."""

import json
from pathlib import Path

import mlx.core as mx
import numpy as np

from ..base import install_auto_processor_patch

STATE_KEY = "observation.state"
ACTION_KEY = "action"


def _bilinear_resize(images: np.ndarray, height: int, width: int) -> np.ndarray:
    """Resize (B, H, W, C) float32 images like ``F.interpolate(mode="bilinear",
    align_corners=False)`` without antialiasing."""

    def taps(size_in, size_out):
        src = (np.arange(size_out, dtype=np.float64) + 0.5) * (size_in / size_out) - 0.5
        src = np.maximum(src, 0.0)
        low = np.minimum(src.astype(np.int64), size_in - 1)
        high = np.minimum(low + 1, size_in - 1)
        weight = (src - low).astype(np.float32)
        return low, high, weight

    y0, y1, wy = taps(images.shape[1], height)
    x0, x1, wx = taps(images.shape[2], width)
    wy, wx = wy[None, :, None, None], wx[None, None, :, None]
    top = images[:, y0][:, :, x0] * (1 - wx) + images[:, y0][:, :, x1] * wx
    bottom = images[:, y1][:, :, x0] * (1 - wx) + images[:, y1][:, :, x1] * wx
    return (top * (1 - wy) + bottom * wy).astype(np.float32)


def resize_with_pad(images: np.ndarray, height: int, width: int) -> np.ndarray:
    """Fit (B, H, W, C) images inside ``height`` x ``width`` keeping the aspect
    ratio, padding with zeros on the top and left (SmolVLA's convention)."""
    current_height, current_width = images.shape[1:3]
    if (current_height, current_width) == (height, width):
        return images
    ratio = max(current_width / width, current_height / height)
    resized_height = int(current_height / ratio)
    resized_width = int(current_width / ratio)
    resized = _bilinear_resize(images, resized_height, resized_width)
    pad_height = max(0, height - resized_height)
    pad_width = max(0, width - resized_width)
    return np.pad(resized, [(0, 0), (pad_height, 0), (pad_width, 0), (0, 0)])


class SmolVLAProcessor:
    """Tokenizes the task, resizes camera frames and (un)normalizes vectors.

    ``config`` is the converted checkpoint's ``config.json``: it carries the
    image size, the tokenizer length and the dataset statistics LeRobot keeps
    in its ``policy_preprocessor`` / ``policy_postprocessor`` files.
    """

    def __init__(self, tokenizer, config: dict):
        self.tokenizer = tokenizer
        self.config = config
        self.normalization = config.get("normalization", {})
        self.eps = config.get("normalization_eps", 1e-8)

    @classmethod
    def from_pretrained(cls, path, **kwargs):
        from transformers import AutoTokenizer

        from ...utils import get_model_path

        path = get_model_path(str(path), revision=kwargs.get("revision"))
        config = json.loads((Path(path) / "config.json").read_text())
        return cls(AutoTokenizer.from_pretrained(path), config)

    def prepare_images(self, images, batch_size=None):
        """Pixels and masks for each camera, in the checkpoint's camera order.

        Each camera is an (H, W, 3) frame or a (B, H, W, 3) batch, either uint8
        or float in [0, 1]. Cameras the policy expects but the caller does not
        provide are filled with blank images, up to ``empty_cameras``.
        """
        if not images:
            raise ValueError("SmolVLA needs at least one camera image")
        expected = len(self.config.get("image_features", [])) or len(images)
        if len(images) > expected + self.config.get("empty_cameras", 0):
            raise ValueError(
                f"Got {len(images)} cameras, the checkpoint expects {expected}"
            )
        size = self.config.get("resize_imgs_with_padding")
        pixels, masks = [], []
        for image in images:
            image = np.asarray(image)
            if image.ndim == 3:
                image = image[None]
            if image.ndim != 4 or image.shape[-1] != 3:
                raise ValueError("Camera images must be (H, W, 3) or (B, H, W, 3) RGB")
            if image.dtype == np.uint8:
                image = image.astype(np.float32) / 255.0
            elif np.issubdtype(image.dtype, np.floating):
                image = image.astype(np.float32)
            else:
                raise ValueError("Use uint8 RGB frames or float frames in [0, 1]")
            if batch_size is not None and image.shape[0] != batch_size:
                raise ValueError("Every camera needs one frame per batch element")
            batch_size = image.shape[0]
            if size is not None:
                image = resize_with_pad(image, size[1], size[0])
            pixels.append(mx.array(image * 2.0 - 1.0))
            masks.append(mx.ones((batch_size,), dtype=mx.bool_))
        missing = min(expected - len(images), self.config.get("empty_cameras", 0))
        for _ in range(max(missing, 0)):
            pixels.append(mx.full(pixels[-1].shape, -1.0))
            masks.append(mx.zeros((batch_size,), dtype=mx.bool_))
        return pixels, masks

    def tokenize(self, task, batch_size=1):
        """Token ids and attention mask for the task prompt(s), right-padded."""
        tasks = [task] * batch_size if isinstance(task, str) else list(task)
        if len(tasks) != batch_size:
            raise ValueError("Pass one task per batch element")
        tasks = [t if t.endswith("\n") else f"{t}\n" for t in tasks]
        encoded = self.tokenizer(
            tasks,
            max_length=self.config.get("tokenizer_max_length", 48),
            truncation=True,
            padding=self.config.get("pad_language_to", "longest"),
            padding_side="right",
            return_tensors="np",
        )
        return (
            mx.array(encoded["input_ids"]),
            mx.array(encoded["attention_mask"]).astype(mx.bool_),
        )

    def _transform(self, key, values, inverse):
        stats = self.normalization.get(key)
        mode = (stats or {}).get("mode", "IDENTITY")
        values = np.asarray(values, dtype=np.float32)
        if mode == "IDENTITY":
            return values
        if mode == "MEAN_STD":
            mean = np.asarray(stats["mean"], dtype=np.float32)
            std = np.asarray(stats["std"], dtype=np.float32)
            if inverse:
                return values * std + mean
            return (values - mean) / (std + self.eps)
        low_key, high_key = {
            "MIN_MAX": ("min", "max"),
            "QUANTILES": ("q01", "q99"),
            "QUANTILE10": ("q10", "q90"),
        }[mode]
        low = np.asarray(stats[low_key], dtype=np.float32)
        high = np.asarray(stats[high_key], dtype=np.float32)
        denom = np.where(high - low == 0, np.float32(self.eps), high - low)
        if inverse:
            return (values + 1.0) / 2.0 * denom + low
        return 2.0 * (values - low) / denom - 1.0

    def normalize_state(self, state):
        """Normalize a (D,) or (B, D) state and zero-pad it to max_state_dim."""
        state = np.asarray(state, dtype=np.float32)
        if state.ndim == 1:
            state = state[None]
        if state.ndim != 2:
            raise ValueError("State must be (D,) or (B, D)")
        expected = self.config.get("state_dim")
        if expected is not None and state.shape[-1] != expected:
            raise ValueError(f"Expected a {expected}-dim state, got {state.shape[-1]}")
        max_dim = self.config.get("max_state_dim", 32)
        if state.shape[-1] > max_dim:
            raise ValueError(f"State has more than {max_dim} dimensions")
        state = self._transform(STATE_KEY, state, inverse=False)
        return mx.array(np.pad(state, [(0, 0), (0, max_dim - state.shape[-1])]))

    def unnormalize_actions(self, actions):
        """Drop the action padding and map actions back to robot units."""
        actions = np.asarray(actions, dtype=np.float32)
        action_dim = self.config.get("action_dim") or actions.shape[-1]
        return self._transform(ACTION_KEY, actions[..., :action_dim], inverse=True)

    def __call__(self, images, state, task):
        state = self.normalize_state(state)
        batch_size = state.shape[0]
        pixels, image_masks = self.prepare_images(images, batch_size)
        lang_tokens, lang_masks = self.tokenize(task, batch_size)
        return {
            "images": pixels,
            "image_masks": image_masks,
            "lang_tokens": lang_tokens,
            "lang_masks": lang_masks,
            "state": state,
        }


install_auto_processor_patch("smolvla", SmolVLAProcessor)
