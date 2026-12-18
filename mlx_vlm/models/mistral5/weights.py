"""Map Mistral's consolidated, per-sublayer tensors to MLX modules."""

import mlx.core as mx

from .attention import round_fp8
from .config import expert_partitions


def partition_experts(weights, moe):
    parts = expert_partitions(moe)
    count = moe["num_experts"]
    if parts == 1:
        return weights
    for name, value in weights.items():
        if (
            name.endswith((".experts.fc2.weight", ".experts.fc2.scales"))
            and value.shape[0] == count
        ):
            # Sort by partition first so that a sorted expert gather remains sorted.
            _, d, width = value.shape
            grouped = value.reshape(count, d, parts, width // parts)
            weights[name] = mx.contiguous(grouped.transpose(2, 0, 1, 3)).flatten(0, 1)
    return weights


def pack_experts(weights, prefix, dest, count, out):
    for w, fc in (("w1", "fc1"), ("w2", "fc2")):
        for name, field in (("weight", "weight"), ("weight_scale", "scales")):
            parts = [
                weights.pop(f"{prefix}experts.{i}.{w}.{name}") for i in range(count)
            ]
            # Consecutive E2M1 nibbles already have MLX's little-endian order.
            if field == "weight":
                parts = [p.view(mx.uint32) for p in parts]
            out[f"{dest}experts.{fc}.{field}"] = mx.stack(parts)


def apply_scales(weights):
    for key in list(weights):
        if key.endswith(".qscale_weight"):
            weight = key.removesuffix("qscale_weight") + "weight"
            weights[weight] = round_fp8(weights[weight], scale=weights.pop(key))


def vision_weight(key, value, heads):
    name = key.replace("vision_encoder.", "vision_tower.vision_model.")
    if name.endswith(("attention.wq.weight", "attention.wk.weight")):
        # Native Pixtral rotates adjacent pairs. The shared encoder uses halves.
        value = (
            value.reshape(heads, -1, 2, value.shape[-1])
            .swapaxes(1, 2)
            .reshape(value.shape)
        )
    for src, dst in (
        ("wq", "q_proj"),
        ("wk", "k_proj"),
        ("wv", "v_proj"),
        ("wo", "o_proj"),
        ("w1", "gate_proj"),
        ("w2", "down_proj"),
        ("w3", "up_proj"),
    ):
        name = name.replace(f".{src}.", f".{dst}.")
    if name.endswith("patch_conv.weight"):
        value = value.transpose(0, 2, 3, 1)
    return name, value


def sanitize_consolidated(weights, config):
    if "tok_embeddings.weight" not in weights:
        return partition_experts(weights, config.text_config.moe)
    text = config.text_config
    weights = {k: v for k, v in weights.items() if not k.startswith("mtp_")}
    apply_scales(weights)
    out = {}
    base = "language_model.model."
    slots = {}
    for idx, (i, mixer, ffn) in enumerate(text.blocks):
        block = f"{base}layers.{idx}."
        slots[i] = block
        if mixer == "M":
            src = f"layers.{i}.attention."
            dst = block + "attention."
            out[dst + "qkv.weight"] = mx.concatenate(
                [weights.pop(src + f"w{proj}.weight") for proj in "qkv"]
            )
            out[dst + "conv.weight"] = mx.concatenate(
                [weights.pop(src + f"{proj}_conv1d.weight") for proj in "qkv"]
            )[..., None]
        if ffn:
            slots[i + 1] = block
            if ffn == "E":
                # Routed experts are stored on the preceding mixer slot.
                pack_experts(
                    weights,
                    f"layers.{i}.",
                    block + "ffn.",
                    text.moe["num_experts"],
                    out,
                )
    for k, v in weights.items():
        if k.startswith("vision_encoder."):
            name, v = vision_weight(k, v, config.vision_config.num_attention_heads)
        elif k.startswith(
            ("patch_merger.", "vision_language_adapter.", "pre_mm_projector_norm.")
        ):
            name = k
        elif k.startswith("layers."):
            _, slot, rest = k.split(".", 2)
            block = slots[int(slot)]
            rest = (
                rest.replace(".reader.", ".")
                .replace(".writer.discount.", ".")
                .replace(".writer.", ".")
            )
            if rest.startswith("ffn.ffn."):
                rest = rest.removeprefix("ffn.")
            elif rest.startswith(
                (
                    "gate.",
                    "router_biases",
                    "routed_expert_",
                    "shared_experts.",
                    "shortcut_moe_pre_norm.",
                )
            ):
                rest = "ffn." + rest
            elif rest.startswith("attention."):
                rest = rest.replace("attention.decay.", "attention.").replace(
                    "attention.o_norm.weight", "attention.o_norm"
                )
            name = block + rest
        elif k == "output.weight":
            name = "language_model.lm_head.weight"
        else:
            name = base + k.replace("tok_embeddings.", "embed_tokens.")
        out[name] = v
    return partition_experts(out, text.moe)
