"""Completion-only VLM scoring for GRPO; the objective lives in ``losses.grpo``."""

import mlx.core as mx

from mlx_vlm.trainer.losses.cross_entropy import token_cross_entropy
from mlx_vlm.trainer.vlm.cross_entropy.runtime import _model_type, forward_vlm_logits


def completion_logps(model, batch, start, chunk_size=128, *, sampling_logits=None):
    """Preserve full causal context; normalize only completion target positions.

    Qwen3.5's conventional body/head permits projecting completion hidden states
    in bounded vocabulary chunks. Other architectures retain their public forward.
    With a sampler, return both full-model scores for KL and sampled-policy
    scores for the PPO ratio, using the same forward pass.
    """
    ids, attention = batch["input_ids"], batch["attention_mask"]
    targets = ids[:, start + 1 :]
    raw, sampled = [], []

    def score(logits, tokens, *, upcast=False):
        raw_logits = logits.astype(mx.float32) if upcast else logits
        raw.append(-token_cross_entropy(raw_logits, tokens))
        if sampling_logits is not None:
            # A replayed token can leave the support. Fused cross entropy
            # can produce NaN gradients for a target with a -inf logit.
            filtered = sampling_logits(logits).astype(mx.float32)
            selected = mx.take_along_axis(filtered, tokens[..., None], axis=-1)
            sampled.append(selected[..., 0] - mx.logsumexp(filtered, axis=-1))

    if _model_type(model) == "qwen3_5":
        media = {
            k: v for k, v in batch.items() if k not in {"input_ids", "attention_mask"}
        }
        pixels = media.pop("pixel_values", None)
        embedding = model.get_input_embeddings(
            ids[:, :-1], pixels, mask=attention[:, :-1], **media
        )
        lm = model.language_model
        hidden = lm.model(
            ids[:, :-1],
            inputs_embeds=embedding.inputs_embeds,
            mask=attention[:, :-1],
            position_ids=embedding.position_ids,
        )[:, start:, :]
        head = (
            lm.model.embed_tokens.as_linear
            if lm.args.tie_word_embeddings
            else lm.lm_head
        )
        for position in range(0, targets.shape[1], chunk_size):
            logits = head(hidden[:, position : position + chunk_size])
            score(logits, targets[:, position : position + chunk_size], upcast=True)
    else:
        logits = forward_vlm_logits(model, ids[:, :-1], attention[:, :-1], batch)
        score(logits[:, start:], targets)
    logps = mx.concatenate(raw, axis=1)
    if sampling_logits is not None:
        return logps, mx.concatenate(sampled, axis=1)
    return logps
