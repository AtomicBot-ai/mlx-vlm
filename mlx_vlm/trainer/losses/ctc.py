"""Connectionist Temporal Classification loss in pure MLX."""

import mlx.core as mx
import mlx.nn as nn

_NEG = -1e30  # Finite stand-in for log(0), so logsumexp gradients stay defined.


def ctc_loss(
    logits: mx.array,
    targets: mx.array,
    input_lengths: mx.array | None = None,
    *,
    blank_id: int = 0,
    ignore_index: int = -100,
) -> tuple[mx.array, dict[str, mx.array]]:
    """Return the CTC loss per target token and scalar metrics.

    ``logits`` [B, T, V] score frames; ``targets`` [B, S] are right-padded
    with ``ignore_index``; ``input_lengths`` [B] counts valid frames (all T
    when omitted). Targets that cannot be aligned within their frames add
    neither loss nor weight. An empty transcript supervises the all-blank
    path with unit weight and contributes zero transcript tokens.
    """
    if logits.ndim != 3 or targets.ndim != 2 or logits.shape[0] != targets.shape[0]:
        raise ValueError("Expected logits [batch, time, vocab] and targets [batch, S].")
    batch, time, _ = logits.shape
    valid = targets != ignore_index
    target_lengths = valid.sum(axis=1)

    # State 2i is a blank and state 2i + 1 is target i.
    states = 2 * targets.shape[1] + 1
    extended = mx.full((batch, states), blank_id, dtype=mx.int32)
    extended[:, 1::2] = mx.where(valid, targets, blank_id).astype(mx.int32)
    emissions = mx.take_along_axis(
        nn.log_softmax(logits.astype(mx.float32), axis=-1),
        mx.broadcast_to(extended[:, None, :], (batch, time, states)),
        axis=2,
    )
    # A label may also be reached from two states back, skipping one blank,
    # when it differs from the label before that blank.
    skip = mx.concatenate(
        [
            mx.zeros((batch, min(2, states)), dtype=mx.bool_),
            (extended[:, 2:] != blank_id) & (extended[:, 2:] != extended[:, :-2]),
        ],
        axis=1,
    )
    floor = mx.full((batch, 2), _NEG)
    alpha = mx.where(mx.arange(states)[None, :] < 2, emissions[:, 0], _NEG)
    for step in range(1, time):
        shifted = mx.concatenate([floor, alpha], axis=1)
        paths = [alpha, shifted[:, 1:-1], mx.where(skip, shifted[:, :-2], _NEG)]
        updated = mx.logsumexp(mx.stack(paths), axis=0) + emissions[:, step]
        if input_lengths is not None:
            updated = mx.where((step < input_lengths)[:, None], updated, alpha)
        alpha = updated

    # Paths end on the last target or on the blank after it.
    end = (2 * target_lengths)[:, None]
    last_blank = mx.take_along_axis(alpha, end, axis=1)
    last_label = mx.where(
        end > 0, mx.take_along_axis(alpha, mx.maximum(end - 1, 0), axis=1), _NEG
    )
    nll = -mx.logsumexp(mx.concatenate([last_blank, last_label], axis=1), axis=1)

    feasible = nll < -_NEG / 2
    num_tokens = mx.where(feasible, target_lengths, 0).sum()
    weight = mx.where(feasible, mx.maximum(target_lengths, 1), 0).sum()
    loss = mx.where(feasible, nll, 0).sum() / mx.maximum(weight, 1)
    frames = (
        batch * time if input_lengths is None else mx.minimum(input_lengths, time).sum()
    )
    return loss, {
        "weight": weight,
        "num_tokens": num_tokens,
        "num_frames": mx.array(frames, dtype=mx.int32),
    }
