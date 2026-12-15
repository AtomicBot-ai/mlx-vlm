"""Native NumPy/Pillow preprocessing for IBM Granite Embedding Vision R2.

Grid sizing and short-query expansion follow the checkpoint's Apache-2.0
processing_modernvbert_granite_naflex_qformer.py.
"""

import json
import math
import unicodedata
from pathlib import Path
from typing import Optional

import mlx.core as mx
import numpy as np
from huggingface_hub import snapshot_download
from PIL import Image, ImageOps
from transformers import AutoTokenizer
from transformers.feature_extraction_utils import BatchFeature

from ..base import install_auto_processor_patch

SHORT_QUERY_TEMPLATES = {
    "en": "pages about {q}",
    "fr": "pages sur {q}",
    "de": "Seiten über {q}",
    "es": "páginas sobre {q}",
    "hi": "{q} के बारे में पृष्ठ",
    "zh": "关于{q}的页面",
    "ja": "{q}に関するページ",
    "ar": "صفحات عن {q}",
    "th": "หน้าเกี่ยวกับ{q}",
}

# Scripts written without spaces between words. A whitespace split counts a whole sentence in
# these as one word, so their length is measured in letters instead (Unicode category L, which
# leaves out Thai vowel and tone marks). The thresholds expand about the same share of XM3600
# captions as the two-word rule does for spaced languages (~2%): kana text up to 7 letters,
# Han text up to 4, and Thai, Lao, Myanmar or Khmer text up to 10. Letters outside these
# scripts and digits count one per run, so "Dj播放设备" is 1 + 4.
# Order sets the precedence for text that mixes scripts.
_NOSPACE_RANGES = {
    "kana": ((0x3040, 0x30FF), (0x31F0, 0x31FF)),
    "han": ((0x3400, 0x4DBF), (0x4E00, 0x9FFF), (0xF900, 0xFAFF), (0x20000, 0x323AF)),
    "thai": ((0x0E00, 0x0E7F),),
    "other": (
        (0x0E80, 0x0EFF),
        (0x1000, 0x109F),
        (0x1780, 0x17FF),
    ),  # Lao, Myanmar, Khmer
}
_NOSPACE_MAX_LETTERS = {"kana": 7, "han": 4, "thai": 10, "other": 10}
_NOSPACE_LANGUAGE = {"kana": "ja", "han": "zh", "thai": "th"}


def _nospace_script(ch: str) -> Optional[str]:
    cp = ord(ch)
    for script, ranges in _NOSPACE_RANGES.items():
        if any(lo <= cp <= hi for lo, hi in ranges):
            return script
    return None


def short_query_language(query: str) -> Optional[str]:
    """Return the template language if ``query`` is short enough to expand, else None.

    Text in a script without word spaces uses that script's letter cutoff. The returned
    language is "ja", "zh", or "th" when a native template is available. Other eligible
    text returns "", which selects the default template.
    """
    scripts = set()
    units = 0
    in_run = False
    # Normalize only for counting. The processor inserts the original query in the template.
    for ch in unicodedata.normalize("NFKC", query):
        category = unicodedata.category(ch)
        if category.startswith("M"):
            continue
        script = _nospace_script(ch) if category.startswith("L") else None
        if script is not None:
            scripts.add(script)
            units += 1
            in_run = False
        elif ch.isalnum():
            units += not in_run
            in_run = True
        else:
            in_run = False
    script = next((script for script in _NOSPACE_RANGES if script in scripts), None)
    if script is None:
        return "" if 1 <= len(query.split()) <= 2 else None
    return (
        _NOSPACE_LANGUAGE.get(script, "")
        if 1 <= units <= _NOSPACE_MAX_LETTERS[script]
        else None
    )


def patch_grid(
    height, width, patch_size, window_side, min_num_patches, max_num_patches
):
    h, w = height / patch_size, width / patch_size
    count = h * w
    scale = (
        math.sqrt(min_num_patches / count)
        if count < min_num_patches
        else (math.sqrt(max_num_patches / count) if count > max_num_patches else 1.0)
    )
    h, w = h * scale, w * scale
    offsets = (-2, -1, 0, 1) if scale < 1 else (-1, 0, 1, 2)
    candidates = []
    for dh in offsets:
        for dw in offsets:
            nh = (round(h / window_side) + dh) * window_side
            nw = (round(w / window_side) + dw) * window_side
            if nh < window_side or nw < window_side:
                continue
            n = nh * nw
            error = (
                int(not min_num_patches <= n <= max_num_patches),
                abs(math.log(nw / nh) - math.log(w / h)),
                abs(math.log(n / (h * w))),
            )
            candidates.append((error, (nh, nw)))
    # Stable ties preserve upstream's search order.
    return min(candidates, key=lambda x: x[0])[1]


class GraniteEmbeddingVisionImageProcessor:
    def __init__(
        self,
        patch_size=16,
        min_num_patches=576,
        max_num_patches=2880,
        downsample_rate="2/4",
        image_mean=(0.5, 0.5, 0.5),
        image_std=(0.5, 0.5, 0.5),
        rescale_factor=1 / 255,
        **kwargs,
    ):
        self.patch_size = patch_size
        self.min_num_patches = min_num_patches
        self.max_num_patches = max_num_patches
        self.downsample_rate = downsample_rate
        self.image_mean, self.image_std = image_mean, image_std
        self.rescale_factor = rescale_factor

    def __call__(self, images, **kwargs):
        if isinstance(images, Image.Image):
            images = [images]
        if not images:
            raise ValueError("images must not be empty")
        ps = self.patch_size
        window = int(self.downsample_rate.split("/")[1])
        minimum = kwargs.get("min_num_patches", self.min_num_patches)
        maximum = kwargs.get("max_num_patches", self.max_num_patches)
        if ps < 1 or minimum < 1 or maximum < minimum:
            raise ValueError(
                "Patch size and patch budgets must be positive, with min <= max"
            )
        patches, shapes = [], []
        for image in images:
            if isinstance(image, (str, Path)):
                with Image.open(image) as opened:
                    image = opened.copy()
            if not isinstance(image, Image.Image):
                raise TypeError("Images must be PIL images or local image paths")
            image = ImageOps.exif_transpose(image).convert("RGB")
            h, w = patch_grid(image.height, image.width, ps, window, minimum, maximum)
            pixels = np.asarray(
                image.resize((w * ps, h * ps), Image.Resampling.BILINEAR)
            ).astype(np.float32)
            pixels = (
                pixels * self.rescale_factor - np.asarray(self.image_mean, np.float32)
            ) / np.asarray(self.image_std, np.float32)
            patches.append(
                pixels.reshape(h, ps, w, ps, 3)
                .transpose(0, 2, 1, 3, 4)
                .reshape(h * w, -1)
            )
            shapes.append((h, w))
        length = max(p.shape[0] for p in patches)
        values = np.zeros((len(patches), length, ps * ps * 3), np.float32)
        mask = np.zeros((len(patches), length), np.int32)
        for i, patch in enumerate(patches):
            values[i, : len(patch)] = patch
            mask[i, : len(patch)] = 1
        return {
            "pixel_values": values,
            "pixel_attention_mask": mask,
            "spatial_shapes": np.asarray(shapes, np.int32),
        }


class GraniteEmbeddingVisionProcessor:
    def __init__(
        self,
        tokenizer,
        image_processor=None,
        downsample_rate="2/4",
        use_image_newline=True,
        image_token="<image>",
    ):
        self.tokenizer = tokenizer
        self.image_processor = image_processor or GraniteEmbeddingVisionImageProcessor(
            downsample_rate=downsample_rate
        )
        self.downsample_rate = downsample_rate
        self.use_image_newline = use_image_newline
        self.image_token = image_token
        self.image_token_id = tokenizer.convert_tokens_to_ids(image_token)

    def num_image_tokens(self, h, w):
        q, window = map(int, self.downsample_rate.split("/"))
        return (h // window * q) * (w // window * q + int(self.use_image_newline))

    def __call__(
        self,
        text=None,
        images=None,
        padding=True,
        return_tensors="mlx",
        task=None,
        query_language=None,
        query_prompt="",
        **kwargs,
    ):
        if text is None and images is None:
            raise ValueError("Specify text or images")
        image_kwargs = dict(kwargs.pop("images_kwargs", {}))
        for key in ("min_num_patches", "max_num_patches"):
            if key in kwargs:
                image_kwargs[key] = kwargs.pop(key)
        kwargs.update(kwargs.pop("text_kwargs", {}))
        task = kwargs.pop("task", task)
        query_language = kwargs.pop("query_language", query_language)
        query_prompt = kwargs.pop("query_prompt", query_prompt)
        data = (
            self.image_processor(images, **image_kwargs) if images is not None else {}
        )
        if text is None:
            text = [self.image_token] * len(data["spatial_shapes"])
        elif isinstance(text, str):
            text = [text]
        if (
            not isinstance(text, list)
            or not text
            or not all(isinstance(s, str) for s in text)
        ):
            raise ValueError("text must be a nonempty string list or a string")
        if data:
            counts = iter(
                self.num_image_tokens(int(h), int(w)) for h, w in data["spatial_shapes"]
            )
            expanded = []
            for sample in text:
                parts = sample.split(self.image_token)
                result = parts[0]
                for part in parts[1:]:
                    count = next(counts, None)
                    if count is None:
                        raise ValueError("More image placeholders than images")
                    result += self.image_token * count + part
                expanded.append(result)
            if next(counts, None) is not None:
                raise ValueError("More images than image placeholders")
            text = expanded
        elif task == "query":
            forced = (
                query_language.lower().replace("_", "-").split("-", 1)[0]
                if query_language
                else None
            )
            expanded = []
            for sample in text:
                prefix = query_prompt if sample.startswith(query_prompt) else ""
                query = sample[len(prefix) :].strip()
                language = (
                    short_query_language(query)
                    if self.image_token not in sample
                    else None
                )
                if language is not None:
                    template = SHORT_QUERY_TEMPLATES.get(
                        forced or language, SHORT_QUERY_TEMPLATES["en"]
                    )
                    sample = prefix + template.format(q=query)
                expanded.append(sample)
            text = expanded
        kwargs.setdefault("add_special_tokens", True)
        encoded = self.tokenizer(text, padding=padding, return_tensors="np", **kwargs)
        if data:
            expected = sum(
                self.num_image_tokens(int(h), int(w)) for h, w in data["spatial_shapes"]
            )
            if int((encoded["input_ids"] == self.image_token_id).sum()) != expected:
                raise ValueError(
                    "Tokenization truncated image placeholders; increase max_length"
                )
        data.update(encoded)
        if return_tensors == "mlx":
            return BatchFeature({k: mx.array(v) for k, v in data.items()})
        return BatchFeature(data, tensor_type=return_tensors)

    @classmethod
    def from_pretrained(cls, path, **kwargs):
        if not Path(path).is_dir():
            path = snapshot_download(
                str(path),
                allow_patterns=["*.json"],
                revision=kwargs.get("revision"),
                local_files_only=kwargs.get("local_files_only", False),
            )
        path = Path(path)
        config = json.loads((path / "processor_config.json").read_text())
        image_config = dict(config.get("image_processor", {}))
        image_config.update(kwargs.pop("image_processor_kwargs", {}))
        for key in ("min_num_patches", "max_num_patches"):
            if key in kwargs:
                image_config[key] = kwargs.pop(key)
        tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=False)
        return cls(
            tokenizer,
            GraniteEmbeddingVisionImageProcessor(**image_config),
            **{
                k: config[k]
                for k in ("downsample_rate", "use_image_newline", "image_token")
                if k in config
            },
        )

    def save_pretrained(self, path, **kwargs):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.tokenizer.save_pretrained(path)
        config = {
            "processor_class": type(self).__name__,
            "image_processor": vars(self.image_processor),
            "downsample_rate": self.downsample_rate,
            "use_image_newline": self.use_image_newline,
            "image_token": self.image_token,
        }
        (path / "processor_config.json").write_text(json.dumps(config, indent=2) + "\n")


install_auto_processor_patch(
    ["modernvbertr2_granite_naflex_qformer", "granite_embedding_vision"],
    GraniteEmbeddingVisionProcessor,
)
