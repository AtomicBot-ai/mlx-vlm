"""Online PPO reuses GRPO rollouts; these tests cover only what PPO adds."""

from dataclasses import replace
from importlib import import_module
from unittest.mock import patch

import mlx.core as mx
import mlx.optimizers as optim
import pytest
from mlx.utils import tree_flatten

from mlx_vlm.tests.test_training_grpo import (
    TinyVLM,
    Tokenizer,
    helper_fixtures,
    row,
    sampled_stream,
)
from mlx_vlm.train import parse_args, run
from mlx_vlm.trainer import PPOTrainingArgs, Trainer
from mlx_vlm.trainer.losses.grpo import grpo_objective


def settings(tmp_path, **kwargs):
    values = dict(
        max_seq_length=16,
        max_completion_length=4,
        batch_size=2,
        top_k=0,
        top_p=1.0,
        iters=4,
        steps_per_report=4,
        steps_per_save=4,
        steps_per_eval=4,
        val_batches=-1,
        adapter_file=str(tmp_path / "weights.safetensors"),
    )
    return PPOTrainingArgs(**(values | kwargs))


def patched_generation():
    generate, calls = sampled_stream()

    def with_scores(*args, **kwargs):
        # The generator returns normalized scores before sampling filters.
        for token, _ in generate(*args, **kwargs):
            yield token, mx.log(mx.array([1 / 7] * 7 + [0.0]))

    patcher = patch.object(
        import_module("mlx_vlm.generate"), "generate_step", side_effect=with_scores
    )
    return patcher, calls


def test_old_logps_make_real_ratios_that_clip():
    mask = mx.array([[True, True]])
    old = mx.array([[-1.0, -1.0]])

    def objective(logps):
        return grpo_objective(
            logps, logps, mask, mx.array([1.0]), old_logps=old, epsilon=0.2
        )

    # Inside the trust region the update matches the on-policy gradient.
    assert mx.allclose(
        mx.grad(lambda x: objective(x)[0])(old), mx.full((1, 2), -0.5)
    ).item()
    # Far above 1 + epsilon with a positive advantage the gradient vanishes.
    moved = mx.array([[0.0, 0.0]])
    assert (mx.grad(lambda x: objective(x)[0])(moved) == 0).all().item()
    assert objective(moved)[1]["clip_ratio"].item() == 1


def test_rollout_buffer_replays_with_frozen_old_logps(tmp_path):
    args = settings(tmp_path, gradient_accumulation_steps=2, ppo_epochs=2)
    model = TinyVLM()
    patcher, calls = patched_generation()
    with patcher:
        trainer = Trainer(model, args, processing_class=Tokenizer(), prepared=True)
        stream = trainer.task.batches([row()] * 4, train=True, seed=0)
        replayed = [next(stream) for _ in range(4)]
    # Two rollouts fill one update; both are replayed once more before sampling.
    assert replayed[0] is replayed[2] and replayed[1] is replayed[3]
    assert replayed[0] is not replayed[1]
    assert len(calls) == 4  # 2 rollouts x 2 prompts x group_size 1
    for sample in replayed[0]["samples"]:
        assert sample["old_logps"].shape == (1, 2)
        assert mx.allclose(mx.exp(sample["old_logps"]), mx.full((1, 2), 1 / 7)).item()
    # group_size=1 whitens rewards across the batch: yes/no -> +1/-1.
    advantages = [s["advantage"].item() for s in replayed[0]["samples"]]
    assert advantages == pytest.approx([1, -1], abs=1e-3)


@pytest.mark.parametrize("compiled", [False, True])
def test_trainer_infers_ppo_updates_and_evaluates(tmp_path, compiled):
    model = TinyVLM()
    before = mx.array(model.projection.weight)
    patcher, calls = patched_generation()
    with patcher:
        trainer = Trainer(
            model,
            settings(tmp_path, compile=compiled, steps_per_eval=None),
            optimizer=optim.AdamW(learning_rate=1e-2, weight_decay=0.0),
            processing_class=Tokenizer(),
            train_dataset=[row(True), row(True)],
            eval_dataset=[row(True), row(True)],
            prepared=True,
        )
        assert trainer.task.batches.__module__ == "mlx_vlm.trainer.vlm.ppo.trainer"
        metrics = trainer.train()
        # 4 updates with ppo_epochs=2 sample only 2 rollouts of 2 completions.
        assert len(calls) == 4
        validation = trainer.evaluate()
    assert metrics["optimizer_step"] == 4
    assert metrics["trained_completions"] == 8
    assert metrics["trained_tokens"] == 16
    assert metrics["completions_per_second"] == pytest.approx(
        metrics["tokens_per_second"] / 2
    )
    assert not mx.array_equal(before, model.projection.weight).item()
    assert "train_clip_ratio" in metrics
    assert validation["val_reward_mean"] == 0.5
    assert (tmp_path / "weights.safetensors").is_file()


def test_invalid_ppo_settings_fail_early(tmp_path):
    with pytest.raises(ValueError, match="ppo_epochs"):
        settings(tmp_path, ppo_epochs=0).validate()
    with pytest.raises(ValueError, match="2 prompts"):
        Trainer(
            TinyVLM(),
            settings(tmp_path, batch_size=1),
            processing_class=Tokenizer(),
            prepared=True,
        )
    # Larger groups keep GRPO's per-prompt baseline, so one prompt is enough.
    replace(settings(tmp_path), batch_size=1, group_size=2).validate()


@pytest.mark.parametrize(
    "batches,epochs,accumulation,replays,updates",
    [
        (1, 1, 1, 3, 3),
        (1, 1, 2, 2, 2),
        (1, 2, 2, 1, 2),
        (3, 1, 2, 2, 4),
        (3, 2, 2, 2, 8),
    ],
)
def test_ppo_cli_epochs_count_replayed_rollouts(
    tmp_path, batches, epochs, accumulation, replays, updates
):
    args, config = parse_args(
        [
            "--algorithm",
            "ppo",
            "--model",
            "tiny",
            "--epochs",
            str(epochs),
            "--batch-size",
            "2",
            "--ppo-epochs",
            str(replays),
            "--gradient-accumulation-steps",
            str(accumulation),
            "--lr-schedule",
            "linear_schedule",
            "--learning-rate",
            "0.001",
            "--max-seq-length",
            "16",
            "--max-completion-length",
            "4",
            "--top-k",
            "0",
            "--top-p",
            "1",
            "--output-path",
            str(tmp_path),
        ]
    )
    assert isinstance(config, PPOTrainingArgs) and config.epsilon == 0.2
    patcher, calls = patched_generation()
    with (
        patch("mlx_vlm.train._load_model", return_value=(TinyVLM(), Tokenizer())),
        patch("mlx_vlm.train._configure_model", side_effect=lambda model, args: model),
        patch(
            "mlx_vlm.train._load_dataset",
            return_value=[{"prompt": "q", "answer": "yes"}] * (2 * batches),
        ),
        patch(
            "mlx_vlm.trainer.vlm.cross_entropy.dataset._load_vlm_helpers",
            return_value=helper_fixtures(),
        ),
        patcher,
    ):
        metrics = run(args, config)
    assert len(calls) == 2 * batches * epochs
    assert metrics["iteration"] == batches * epochs * replays
    assert metrics["optimizer_step"] == updates
    assert metrics["learning_rate"] == pytest.approx(0.001 / updates)
    assert metrics["train_reward_mean"] == 0.5


def test_partial_replay_stays_within_epoch_and_iteration_budget(tmp_path):
    from mlx_vlm.trainer.vlm.ppo.trainer import replay_updates

    # Five batches, three per update, three passes per buffer. Stop partway
    # through the third pass of the two-batch tail.
    args = settings(tmp_path, iters=14, gradient_accumulation_steps=3, ppo_epochs=3)
    patcher, calls = patched_generation()
    with patcher:
        trainer = Trainer(
            TinyVLM(),
            args,
            processing_class=Tokenizer(),
            prepared=True,
            optimizer=optim.SGD(learning_rate=1e-4),
            train_dataset=[row()] * 10,
        )
        metrics = trainer.train()
    assert len(calls) == 10
    assert metrics["optimizer_step"] == replay_updates(14, 5, 3, 3) == 6
    assert metrics["trained_completions"] == 28


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("temperature,clipped", [(0.8, True), (1.0, False)])
def test_clipping_uses_the_sampling_distribution(
    tmp_path, compiled, temperature, clipped
):
    model = TinyVLM()
    model.projection.weight = mx.zeros_like(model.projection.weight)

    def scores(p):
        # Top-p keeps the first two candidates. The last ID is a media slot
        # and must stay excluded even when it has the highest model logit.
        return mx.log(mx.array([p, 0.99 - p] + [0.002] * 5 + [0.0]))

    def generate(*args, **kwargs):
        yield 0, scores(0.2)

    model.projection.bias = scores(0.2)
    model.projection.bias[7] = 2.0
    args = settings(tmp_path, temperature=temperature, top_p=0.95, top_k=3)
    trainer = Trainer(model, args, processing_class=Tokenizer(), prepared=True)
    with patch.object(
        import_module("mlx_vlm.generate"), "generate_step", side_effect=generate
    ):
        rollout = next(trainer.task.batches([row(), row()], train=True))
    sample = rollout["samples"][0]
    sample["advantage"] = mx.array([1.0])
    rollout["samples"] = [sample]
    expected = 1 / (1 + (0.79 / 0.2) ** (1 / temperature))
    assert mx.exp(sample["old_logps"]).item() == pytest.approx(expected)
    model.projection.bias = scores(0.238)
    model.projection.bias[7] = 2.0
    compute = trainer.task.value_and_grad_factory(model, compiled)
    (loss, metrics), grads = compute(model, rollout)
    # The raw ratio is 1.19. With temperature 0.8 the sampler ratio is 1.26.
    assert loss.item() == pytest.approx(-1.2 if clipped else -1.19)
    assert metrics["clip_ratio"].item() == int(clipped)
    grad = grads["projection"]["bias"]
    assert (grad == 0).all().item() == clipped
    assert grad[7].item() == 0


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize(
    "filter_args", [{"top_k": 1}, {"min_p": 0.9}, {"temperature": 0.0}]
)
def test_replayed_token_outside_support_has_zero_ratio_and_finite_kl(
    tmp_path, compiled, filter_args
):
    model, reference = TinyVLM(), TinyVLM()
    for policy in (model, reference):
        policy.projection.weight = mx.zeros_like(policy.projection.weight)
        policy.projection.bias = mx.zeros((8,))
    # Token 0 was sampled before the update. Token 1 is now the only candidate.
    model.projection.bias[1] = 2.0
    trainer = Trainer(
        model,
        settings(tmp_path, beta=0.1, **filter_args),
        processing_class=Tokenizer(),
        reference_model=reference,
        prepared=True,
    )
    sample = {
        "batch": {"input_ids": mx.array([[1, 0]]), "attention_mask": mx.ones((1, 2))},
        "start": 0,
        "advantage": mx.array([1.0]),
        "old_logps": mx.array([[0.0]]),
    }
    compute = trainer.task.value_and_grad_factory(model, compiled)
    (loss, metrics), grads = compute(model, {"samples": [sample], "reward_metrics": {}})
    # Only the raw-model KL contributes when the policy ratio is zero.
    assert metrics["kl"].item() > 0
    assert loss.item() == pytest.approx(0.1 * metrics["kl"].item())
    assert all(mx.isfinite(g).all().item() for _, g in tree_flatten(grads))
