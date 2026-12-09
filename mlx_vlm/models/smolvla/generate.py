"""Predict robot action chunks with a SmolVLA policy."""

from collections import deque

import mlx.core as mx
import numpy as np

from .processing_smolvla import SmolVLAProcessor


def read_image(source):
    """Read a local file, URL, or PIL image as uint8 RGB pixels."""
    from ...utils import load_image

    return np.asarray(load_image(source))


class SmolVLAPredictor:
    """Turns camera frames, robot state and a task into robot actions.

    ``predict`` returns a whole action chunk. ``select_action`` mirrors
    LeRobot's ``SmolVLAPolicy.select_action``: it queues the first
    ``n_action_steps`` actions of a chunk and only runs the model again once
    they have been consumed. Call ``reset`` at the start of every episode.
    """

    def __init__(self, model, processor: SmolVLAProcessor):
        self.model = model
        self.processor = processor
        self._queue = deque()

    def predict(self, images, state, task, *, noise=None, num_steps=None):
        """Action chunk(s) in robot units.

        Args:
            images: one RGB frame per camera, in the checkpoint's camera order
                (``model.config.image_features``); (H, W, 3) frames or
                (B, H, W, 3) batches, uint8 or float in [0, 1]. A mapping
                keyed by camera name can supply any subset in any order.
            state: (D,) or (B, D) robot state.
            task: the instruction, or one per batch element.
            noise: optional (B, chunk_size, max_action_dim) starting noise.
            num_steps: Euler steps, defaulting to the checkpoint's.

        Returns:
            float32 actions of shape (chunk_size, action_dim) for a single
            observation, or (B, chunk_size, action_dim) for a batch.
        """
        single = np.ndim(state) == 1
        inputs = self.processor(images, state, task)
        if noise is not None:
            noise = mx.array(noise, dtype=mx.float32)
        actions = self.model.sample_actions(
            inputs["images"],
            inputs["image_masks"],
            inputs["lang_tokens"],
            inputs["lang_masks"],
            inputs["state"],
            noise=noise,
            num_steps=num_steps,
        )
        actions = self.processor.unnormalize_actions(actions)
        return actions[0] if single else actions

    def select_action(self, images, state, task, **kwargs):
        """Next action (action_dim,) for one observation, replanning when the
        queued chunk is exhausted."""
        if np.ndim(state) != 1:
            raise ValueError("select_action takes a single (D,) state")
        if not self._queue:
            chunk = self.predict(images, state, task, **kwargs)
            self._queue.extend(chunk[: self.model.config.n_action_steps])
        return self._queue.popleft()

    def reset(self):
        """Forget queued actions, e.g. when an episode starts."""
        self._queue.clear()
