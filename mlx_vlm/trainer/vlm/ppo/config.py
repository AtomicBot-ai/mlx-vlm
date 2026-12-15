"""Online PPO settings: GRPO's options plus rollout reuse."""

from dataclasses import dataclass, field
from typing import ClassVar

from mlx_vlm.trainer.vlm.grpo.config import GRPOTrainConfig


@dataclass
class PPOTrainConfig(GRPOTrainConfig):
    """Clipped PPO without a value head.

    Each rollout is replayed for ``ppo_epochs`` updates against log-probs
    recorded when it was sampled. With ``group_size=1`` rewards are whitened
    across each rank's batch; larger groups use a per-prompt baseline.
    """

    min_group_size: ClassVar[int] = 1
    batch_size: int = field(default=4, metadata={"help": "Global prompts per batch."})
    group_size: int = 1
    epsilon: float = 0.2
    grpo_loss_type: str = "bnpo"
    ppo_epochs: int = field(
        default=2, metadata={"help": "Clipped updates per rollout buffer."}
    )

    def validate(self):
        super().validate()
        if self.ppo_epochs < 1:
            raise ValueError("ppo_epochs must be at least 1.")


# Backwards-compatible name, matching the other algorithms.
PPOTrainingArgs = PPOTrainConfig
