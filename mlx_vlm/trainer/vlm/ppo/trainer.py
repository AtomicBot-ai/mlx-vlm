"""Online PPO: GRPO's task with rollouts replayed for several clipped updates."""

from itertools import islice

import mlx.core as mx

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


def make_task(model, args, processing_class=None, dataset_config=None, **options):
    if args.group_size == 1 and args.batch_size // mx.distributed.init().size() < 2:
        raise ValueError(
            "PPO with group_size=1 whitens rewards per rank; use at least 2 prompts per rank."
        )
    task = grpo.make_task(model, args, processing_class, dataset_config, **options)
    rollouts = task.batches

    def batches(dataset, train=False, seed=None):
        stream = rollouts(dataset, train=train, seed=seed)
        if not train or args.ppo_epochs == 1:
            yield from stream
            return
        # One buffer fills one optimizer update; replay it ppo_epochs times.
        while buffer := [
            record_old_logps(model, rollout, args)
            for rollout in islice(stream, args.gradient_accumulation_steps)
        ]:
            for _ in range(args.ppo_epochs):
                yield from buffer

    task.batches = batches
    return task
