"""Online PPO: GRPO's task with rollouts replayed for several clipped updates."""

import mlx.core as mx

from mlx_vlm.trainer.common.schedule import total_optimizer_updates
from mlx_vlm.trainer.vlm.grpo import trainer as grpo
from mlx_vlm.trainer.vlm.grpo.loss import completion_logps


def record_old_logps(model, rollout, args):
    """Freeze sampling-time scores so replayed epochs see real policy ratios."""
    for sample in rollout["samples"]:
        sample["old_logps"] = mx.stop_gradient(
            completion_logps(
                model, sample["batch"], sample["start"], args.logit_chunk_size
            )
        )
        mx.eval(sample["old_logps"])
    return rollout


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
    task = grpo.make_task(model, args, processing_class, dataset_config, **options)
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
                    rollout = record_old_logps(model, next(stream), args)
                    rollout["flush"] = size < window and index == size - 1
                    if args.ppo_epochs > 1:
                        buffer.append(rollout)
                    yield rollout
                for _ in range(1, args.ppo_epochs):
                    yield from buffer

    task.batches = batches
    task.flush_gradients = lambda batch: batch.get("flush", False)
    return task
