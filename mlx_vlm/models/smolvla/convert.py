"""Convert a LeRobot SmolVLA checkpoint (e.g. ``lerobot/smolvla_base``) to MLX.

The output folder holds the policy weights, an MLX ``config.json`` that
combines the SmolVLA settings with the SmolVLM2 backbone configuration, the
dataset normalization statistics and the backbone's tokenizer files.
"""

import argparse
import json
import logging
import re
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
# Stats kept inside model.safetensors by LeRobot releases before the
# processor pipelines (``normalize_inputs.buffer_observation_state.mean``).
_LEGACY_STATS = re.compile(
    r"^(?:normalize_inputs|normalize_targets|unnormalize_outputs)\.buffer_(.+)\.(\w+)$"
)


def _feature_types(policy_config: dict) -> dict:
    features = {
        **policy_config.get("input_features", {}),
        **policy_config.get("output_features", {}),
    }
    return {key: feature["type"] for key, feature in features.items()}


def _pipeline_stats(source: Path, pipeline: str, step_name: str):
    """Normalization modes and stats of a LeRobot processor pipeline step."""
    path = source / f"{pipeline}.json"
    if not path.exists():
        return None
    for step in json.loads(path.read_text())["steps"]:
        if step.get("registry_name") != step_name or "state_file" not in step:
            continue
        config = step["config"]
        stats = mx.load(str(source / step["state_file"]))
        return config.get("norm_map", {}), config.get("eps", 1e-8), stats
    return None


def normalization_from_checkpoint(source: Path, policy_config: dict, weights: dict):
    """Collect the state and action statistics into ``{key: {mode, stat...}}``."""
    types = _feature_types(policy_config)
    norm_map = dict(policy_config.get("normalization_mapping", {}))
    eps = 1e-8
    stats = {}
    for pipeline, step in (
        ("policy_preprocessor", "normalizer_processor"),
        ("policy_postprocessor", "unnormalizer_processor"),
    ):
        found = _pipeline_stats(source, pipeline, step)
        if found is not None:
            norm_map.update(found[0])
            eps = found[1]
            stats.update(found[2])
    if not stats:
        for name, value in weights.items():
            match = _LEGACY_STATS.match(name)
            if match:
                key = match.group(1).replace("_", ".", 1)
                stats[f"{key}.{match.group(2)}"] = value

    normalization = {}
    for key in ("observation.state", "action"):
        mode = norm_map.get(types.get(key, ""), "IDENTITY")
        names = [f"{key}.{stat}" for stat in STAT_NAMES[mode]]
        if not all(name in stats for name in names):
            # LeRobot passes features without statistics through unchanged.
            if mode != "IDENTITY":
                logging.warning("No %s statistics for %s; leaving it as is", mode, key)
            mode, names = "IDENTITY", []
        normalization[key] = {
            "mode": mode,
            **{
                name[len(key) + 1 :]: stats[name].astype(mx.float32).tolist()
                for name in names
            },
        }
    return normalization, eps


def convert(hf_path: str, output: str | Path, revision: str | None = None) -> None:
    """Write an MLX SmolVLA checkpoint folder to ``output``."""
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Output directory already exists: {output}")

    source = get_model_path(hf_path, revision=revision, allow_patterns=POLICY_FILES)
    policy_config = json.loads((source / "config.json").read_text())
    if policy_config.get("type") != "smolvla":
        raise ValueError(f"{hf_path} is not a SmolVLA checkpoint")
    backbone = get_model_path(
        policy_config.get("vlm_model_name", ModelConfig.vlm_model_name),
        allow_patterns=TOKENIZER_FILES,
    )
    vlm_config = json.loads((backbone / "config.json").read_text())

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(backbone)
    weights = mx.load(str(source / "model.safetensors"))
    normalization, eps = normalization_from_checkpoint(source, policy_config, weights)
    types = _feature_types(policy_config)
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
        "image_features": [key for key, kind in types.items() if kind == "VISUAL"],
        "state_dim": policy_config["input_features"]["observation.state"]["shape"][0],
        "action_dim": outputs["action"]["shape"][0] if "action" in outputs else None,
        "normalization": normalization,
        "normalization_eps": eps,
        "fake_image_token_id": tokenizer.convert_tokens_to_ids(
            "<fake_token_around_image>"
        ),
        "global_image_token_id": tokenizer.convert_tokens_to_ids("<global-img>"),
    }
    config = {key: value for key, value in config.items() if value is not None}

    model = Model(ModelConfig.from_dict(config))
    weights = {
        name: value for name, value in weights.items() if not _LEGACY_STATS.match(name)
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
