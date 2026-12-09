"""Convert a LeRobot SmolVLA checkpoint (e.g. ``lerobot/smolvla_base``) to MLX.

The output folder holds the policy weights, an MLX ``config.json`` that
combines the SmolVLA settings with the SmolVLM2 backbone configuration, the
dataset normalization statistics and the backbone's tokenizer files.
"""

import argparse
import json
import logging
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import mlx.core as mx

from ...utils import get_model_path, save_config, save_weights
from .config import ModelConfig
from .smolvla import Model

POLICY_FILES = [
    "config.json",
    "model.safetensors",
    "policy_*.json",
    "policy_*.safetensors",
]
TOKENIZER_FILES = [
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab.json",
    "merges.txt",
]
STAT_NAMES = {
    "IDENTITY": (),
    "MEAN_STD": ("mean", "std"),
    "MIN_MAX": ("min", "max"),
    "QUANTILES": ("q01", "q99"),
    "QUANTILE10": ("q10", "q90"),
}
# Older checkpoints keep normalizer modules in the policy state dict. Some
# contain separate buffers for several robots, with no default embodiment.
_LEGACY_MODULES = ("normalize_inputs.", "normalize_targets.", "unnormalize_outputs.")


def _read_normalization(
    source: Path, policy_config: dict, weights: dict, *, inputs: bool
) -> dict:
    """Read the transform applied to observations or returned actions."""
    if inputs:
        pipeline, step_name, module = (
            "policy_preprocessor",
            "normalizer_processor",
            "normalize_inputs",
        )
        features = {
            k: v
            for k, v in policy_config["input_features"].items()
            if k == "observation.state" or v["type"] == "VISUAL"
        }
    else:
        pipeline, step_name, module = (
            "policy_postprocessor",
            "unnormalizer_processor",
            "unnormalize_outputs",
        )
        features = {
            k: v
            for k, v in policy_config.get("output_features", {}).items()
            if k == "action"
        }

    path = source / f"{pipeline}.json"
    if not path.exists():
        modes = policy_config.get(
            "normalization_mapping", {"STATE": "MEAN_STD", "ACTION": "MEAN_STD"}
        )
        return _feature_transforms(features, modes, weights, 1e-8, legacy_module=module)
    steps = json.loads(path.read_text())["steps"]
    step = next((s for s in steps if s.get("registry_name") == step_name), None)
    if step is None or "state_file" not in step:
        return {}
    config = step["config"]
    modes = config.get("norm_map", {})
    eps = config.get("eps", 1e-8)
    stats = mx.load(str(source / step["state_file"]))
    if inputs:
        selected = config.get("normalize_observation_keys")
        features = {
            k: v
            for k, v in config.get("features", features).items()
            if k in features and (selected is None or k in selected)
        }

    return _feature_transforms(features, modes, stats, eps)


def _feature_transforms(features, modes, stats, eps, legacy_module=None):
    """Serialize per-feature statistics in the processor's channel-last layout."""
    prefixes = {name.rsplit(".", 1)[0] for name in stats}
    result = {}
    for key, feature in features.items():
        kind = feature["type"]
        mode = modes.get(kind, "IDENTITY")
        if mode == "IDENTITY":
            continue
        prefix = (
            f"{legacy_module}.buffer_{key.replace('.', '_')}" if legacy_module else key
        )
        if prefix not in prefixes:
            logging.warning("No %s statistics for %s; leaving it as is", mode, key)
            continue
        entry = {"mode": mode, "eps": eps}
        if legacy_module:
            entry["legacy"] = True
        for stat in STAT_NAMES[mode]:
            name = f"{prefix}.{stat}"
            if name not in stats:
                raise ValueError(f"Missing {name} for {mode} normalization")
            value = stats[name].astype(mx.float32)
            if kind == "VISUAL" and value.ndim == 3:
                value = value.transpose(1, 2, 0)  # LeRobot CHW to MLX HWC
            entry[stat] = value.tolist()
        result[key] = entry
    return result


def convert(hf_path: str, output: str | Path, revision: str | None = None) -> None:
    """Write an MLX SmolVLA checkpoint folder to ``output``."""
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Output directory already exists: {output}")

    source = get_model_path(hf_path, revision=revision, allow_patterns=POLICY_FILES)
    policy_config = json.loads((source / "config.json").read_text())
    if policy_config.get("type") != "smolvla":
        raise ValueError(f"{hf_path} is not a SmolVLA checkpoint")
    backbone_id = policy_config.get("vlm_model_name", ModelConfig.vlm_model_name)
    backbone_revision = None
    if (
        "@" in backbone_id
        and not Path(backbone_id).is_absolute()
        and not Path(backbone_id).exists()
    ):
        backbone_id, backbone_revision = backbone_id.split("@", 1)
    backbone = get_model_path(
        backbone_id, revision=backbone_revision, allow_patterns=TOKENIZER_FILES
    )
    vlm_config = json.loads((backbone / "config.json").read_text())

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(backbone)
    weights = mx.load(str(source / "model.safetensors"))
    normalization = _read_normalization(source, policy_config, weights, inputs=True)
    normalization.update(
        _read_normalization(source, policy_config, weights, inputs=False)
    )
    image_features = [
        key
        for key, feature in policy_config["input_features"].items()
        if feature["type"] == "VISUAL"
    ]
    for i in range(policy_config.get("empty_cameras", 0)):
        slot = f"observation.images.empty_camera_{i}"
        if slot not in image_features:
            image_features.append(slot)
    outputs = policy_config.get("output_features", {})
    config = {
        **{
            key: value
            for key, value in policy_config.items()
            if key in ModelConfig.__dataclass_fields__
        },
        "model_type": "smolvla",
        "text_config": vlm_config["text_config"],
        "vision_config": vlm_config["vision_config"],
        "scale_factor": vlm_config.get("scale_factor", 4),
        "image_features": image_features,
        "state_dim": policy_config["input_features"]["observation.state"]["shape"][0],
        "action_dim": outputs["action"]["shape"][0] if "action" in outputs else None,
        "normalization": normalization,
        "fake_image_token_id": tokenizer.convert_tokens_to_ids(
            "<fake_token_around_image>"
        ),
        "global_image_token_id": tokenizer.convert_tokens_to_ids("<global-img>"),
    }
    config = {key: value for key, value in config.items() if value is not None}
    config["resize_imgs_with_padding"] = policy_config.get(
        "resize_imgs_with_padding", ModelConfig.resize_imgs_with_padding
    )

    model = Model(ModelConfig.from_dict(config))
    weights = {
        name: value
        for name, value in weights.items()
        if not name.startswith(_LEGACY_MODULES)
    }
    model.load_weights(list(model.sanitize(weights).items()))
    del weights

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=f".{output.name}-") as tmp:
        bundle = Path(tmp) / output.name
        save_weights(bundle, model, donate_weights=True)
        save_config(config, bundle / "config.json")
        for name in TOKENIZER_FILES[1:]:
            if (backbone / name).exists():
                shutil.copy(backbone / name, bundle / name)
        bundle.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--hf-path", required=True, help="LeRobot SmolVLA repo id or local folder"
    )
    parser.add_argument("--mlx-path", required=True, type=Path)
    parser.add_argument("--revision", help="Revision of the LeRobot checkpoint")
    args = parser.parse_args()
    convert(args.hf_path, args.mlx_path, args.revision)
    print(f"Saved {args.mlx_path}")


if __name__ == "__main__":
    main()
