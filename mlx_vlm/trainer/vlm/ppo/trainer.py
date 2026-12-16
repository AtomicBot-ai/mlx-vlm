"""Online PPO: GRPO's task with rollouts replayed for several clipped updates."""

import mlx.core as mx

from mlx_vlm.sample_utils import (
    apply_min_p,
    apply_top_k,
    apply_top_p,
    clamp_temperature,
)
from mlx_vlm.trainer.common.schedule import total_optimizer_updates
from mlx_vlm.trainer.vlm.grpo import trainer as grpo


def sampling_logits(logps, args):
    """Match make_sampler's filters and temperature on generation and replay."""
    support = mx.stop_gradient(logps)
    if args.temperature == 0:
        best = mx.argmax(support, axis=-1, keepdims=True)
        return mx.where(mx.arange(logps.shape[-1]) == best, 0.0, -mx.inf)
    if args.top_p < 1:
        support = apply_top_p(support, args.top_p)
    if args.min_p:
        support = apply_min_p(support, args.min_p)
    if args.top_k:
        support = apply_top_k(support, args.top_k)
    # Differentiate the retained logits, never the discrete support selection.
    masked = mx.where(mx.isfinite(support), logps, -mx.inf)
    return masked * (1 / clamp_temperature(args.temperature))


def replay_updates(iters, batches, accumulation, replays):
    """Count full windows and each replay of the shorter final window."""
    if not batches:
        return total_optimizer_updates(iters, accumulation)
    epochs, remaining = divmod(iters, batches * replays)
    updates = epochs * replays * total_optimizer_updates(batches, accumulation)
    tail = batches % accumulation
    regular = min(remaining, (batches - tail) * replays)
    updates += total_optimizer_updates(regular, accumulation)
    if tail:
        updates += total_optimizer_updates(remaining - regular, tail)
    return updates


def make_task(model, args, processing_class=None, dataset_config=None, **options):
    if args.group_size == 1 and args.batch_size // mx.distributed.init().size() < 2:
        raise ValueError(
            "PPO with group_size=1 whitens rewards per rank; use at least 2 prompts per rank."
        )
    task = grpo.make_task(
        model,
        args,
        processing_class,
        dataset_config,
        sampling_logits=lambda logps: sampling_logits(logps, args),
        **options,
    )
    rollouts = task.batches

    def batches(dataset, train=False, seed=None):
        stream = rollouts(dataset, train=train, seed=seed)
        if not train:
            yield from stream
            return
        count = len(dataset) // args.batch_size
        if not count:
            raise ValueError("PPO requires at least one complete batch.")
        window = args.gradient_accumulation_steps
        while True:
            for start in range(0, count, window):
                # Never borrow prompts from the next epoch to fill a short
                # buffer. Train its first pass as we go, before any update.
                size = min(window, count - start)
                buffer = []
                for index in range(size):
                    rollout = next(stream)
                    rollout["flush"] = size < window and index == size - 1
                    if args.ppo_epochs > 1:
                        buffer.append(rollout)
                    yield rollout
                for _ in range(1, args.ppo_epochs):
                    yield from buffer

    task.batches = batches
    task.flush_gradients = lambda batch: batch.get("flush", False)
    return task
