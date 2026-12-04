# SmolVLA (MLX)

Port of [SmolVLA](https://huggingface.co/papers/2506.01844), Hugging Face's
vision-language-action policy from [LeRobot](https://github.com/huggingface/lerobot).
Given the robot's camera frames, its joint state and a task instruction, the
model predicts a chunk of future actions.

Unlike standard VLMs, this model outputs robot actions instead of text.
A SmolVLM2 backbone (its first 16 layers) encodes the cameras, the task and
the state into a prefix whose keys and values are computed once; a smaller
action expert then denoises a chunk of 50 actions with flow matching over 10
Euler steps, alternating self-attention over the prefix and its own tokens
with cross-attention to the cached VLM keys and values.

## Converting a LeRobot checkpoint

Any SmolVLA checkpoint trained with LeRobot, such as the pretrained
[`lerobot/smolvla_base`](https://huggingface.co/lerobot/smolvla_base) or a
fine-tune of it, converts with:

```sh
python -m mlx_vlm.models.smolvla.convert \
    --hf-path lerobot/smolvla_base \
    --mlx-path smolvla_base_mlx
```

The converter keeps the checkpoint's weight dtypes, drops the unused LM head,
and writes the SmolVLM2 tokenizer files and a `config.json` that records the
camera order (`image_features`), the state and action sizes, and the dataset
normalization statistics from LeRobot's `policy_preprocessor` and
`policy_postprocessor` files. Features without statistics are passed through
unchanged, as LeRobot does (`lerobot/smolvla_base` ships none for its state
and actions).

## Usage

```python
from mlx_vlm import load
from mlx_vlm.models.smolvla.generate import SmolVLAPredictor, read_image

model, processor = load("smolvla_base_mlx")
policy = SmolVLAPredictor(model, processor)

print(model.config.image_features)  # camera order the policy was trained with
frames = [read_image("top.jpg"), read_image("wrist.jpg"), read_image("side.jpg")]
state = [0.0, 0.5, -0.3, 1.2, 0.0, 0.1]  # joint positions in robot units

actions = policy.predict(frames, state, "Pick up the cube and place it in the box.")
print(actions.shape)  # (50, 6): chunk_size x action_dim, in robot units
```

`predict` also takes batches: (B, H, W, 3) frames per camera, a (B, D) state
and one task per batch element. Pass `noise` (shape
`(B, chunk_size, max_action_dim)`) for reproducible samples and `num_steps` to
change the number of Euler steps.

In a control loop, `select_action` returns one action at a time like LeRobot's
`SmolVLAPolicy.select_action`: it runs the model once per
`n_action_steps` actions and replays the queued chunk in between. Call
`policy.reset()` at the start of every episode.

```python
policy.reset()
while not done:
    action = policy.select_action(frames, state, task)
```

## Implementation notes

- Frames may be uint8 or float in [0, 1], channel-last. They are resized
  with bilinear interpolation (no antialiasing) to fit 512 x 512, padded on
  the top and left with black, and scaled to [-1, 1], as in LeRobot.
  Cameras the checkpoint expects but that are not given are replaced with
  blank images up to `empty_cameras`.
- The task gets a trailing newline and is tokenized to
  `tokenizer_max_length` tokens, right padded.
- SmolVLA applies its own rotary embedding (base 10000, explicit positions
  that skip padding) rather than the backbone's `rope_theta`, and the expert
  queries in cross-attention layers count positions from zero.
- RMSNorm, SiLU and the residual additions round like the transformers and
  PyTorch implementations, so mixed bfloat16/float32 checkpoints follow the
  reference closely. With `lerobot/smolvla_base` cast to float32, actions
  match LeRobot's `VLAFlowMatching.sample_actions` to within 3e-6 for the
  same inputs and noise; with the original bfloat16 weights the difference
  is at bfloat16 rounding level (0.8% relative).
- Real-time chunking (RTC) and training are not ported.
