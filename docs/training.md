# VLM training

Install the training extra in the environment used by your CLI or notebook:

```sh
python -m pip install -e '.[train]'
```

The CLI is `python -m mlx_vlm.train` (or the installed `mlx_vlm.train`
command). It uses the same `Trainer`, argument dataclasses, preprocessing,
callbacks, and MLX engine as the Python API. VLM SFT, ORPO, DPO, GRPO, and PPO are supported.

## Notebook and Python API

Start with one of the standalone notebooks:

- [SFT](../examples/training/sft_text_only.ipynb): text-only JOSIE instruction training.
- [Native MTP SFT](../examples/training/sft_mtp.ipynb): train Qwen3.5 LoRA adapters and its native head together, reload checkpoints, and export a standalone drafter; full and frozen-target training are also available.
- [LaTeX OCR SFT](../examples/training/sft_vison_text.ipynb): map Hugging Face `image`/`text` rows into messages and preprocess with `VisionDataset`.
- [ORPO](../examples/training/orpo.ipynb): chosen/rejected responses without a reference model.
- [DPO](../examples/training/dpo.ipynb): chosen/rejected responses with a separate frozen reference.
- [Vision GRPO](../examples/training/grpo_vision.ipynb): sampled image responses with group-relative rewards.
- [Text-only GRPO](../examples/training/grpo_text_only.ipynb): Qwen3.5-2B-4bit on simple-grpo with rule-based correctness/format rewards.
- [Custom loss](../examples/training/custom_loss.ipynb): replace the SFT objective with chunked cross-entropy.

The examples include generated color images or a Hub vision dataset, editable model/data/settings, training,
evaluation, saving, and reload instructions. Install `jupyterlab ipykernel`
and select the environment where MLX-VLM is installed. Run from top to bottom
in a fresh kernel; relative output paths use the kernel's current directory.
The toy examples demonstrate usage, so replace them with representative data
before assessing model quality.

```python
import mlx.optimizers as optim

from mlx_vlm import load
from mlx_vlm.trainer import Trainer, VLMTrainingArgs, prepare_model_for_training
from mlx_vlm.trainer.datasets import load as load_dataset

model, processor = load("mlx-community/Qwen2.5-VL-3B-Instruct-4bit")
model = prepare_model_for_training(model, lora_rank=8, lora_alpha=16)
rows = load_dataset("data")
args = VLMTrainingArgs(
    iters=100,
    batch_size=1,
    gradient_accumulation_steps=4,
    train_on_completions=True,
    adapter_file="adapters/sft/weights.safetensors",
)
trainer = Trainer(
    model, args,
    optimizer=optim.AdamW(learning_rate=1e-5, weight_decay=0.0),
    processing_class=processor,
    train_dataset=rows["train"],
    eval_dataset=rows.get("validation", rows.get("valid")),
)
metrics = trainer.train()
validation = trainer.evaluate()  # Requires an evaluation split.
trainer.save_adapter()
```

Pass one finite, indexable split: a list of row dictionaries or a Hugging Face
`Dataset`. Raw rows require `processing_class`. `prepared=True` accepts
processor outputs directly, including `input_ids` and optional masks/media.
`Trainer.evaluate()` restores the model's previous training/evaluation mode.

Training requires an explicit MLX optimizer passed as `optimizer=`. Configure
the learning rate, schedules, and weight decay on that optimizer; training
argument dataclasses contain only loop, data, and algorithm settings.
Evaluation and saving do not require an optimizer.

`prepare_model_for_training` accepts `train_type="lora"`, `"dora"`, or `"full"`.
Adapter modes freeze the whole base and discover language transformer linear
layers by default. `target_modules` accepts linear suffixes or qualified names,
including explicit vision targets. Optional `quantization_bits=4` or `8`
quantizes compatible layers before attaching adapters. Full training dequantizes
packed weights and unfreezes the whole model, which requires more memory.

For ORPO, pass `ORPOTrainingArgs(beta=0.1)` and preference rows; for DPO, pass
`DPOTrainingArgs(beta=0.1)` and `reference_model=reference`. Argument types select
the algorithm automatically, or set `algorithm="orpo"` / `"dpo"` explicitly.
Load a separate compatible base for DPO. The trainer freezes it and checks its
model type, image token identifiers, and vocabulary size against the policy.

## Native multi-token prediction

SFT, DPO, ORPO, and GRPO optionally train a native MTP head alongside their
existing objective. Shared cross-entropy keeps its existing API and behavior.
The initial implementation supports matching **Qwen3.5 dense and MoE** heads,
with one additional prediction: hidden state `h[t]` and ground-truth token
`x[t+1]` predict `x[t+2]`. The objective is
`algorithm_loss + mtp_loss_weight * mtp_loss`. The default weight is zero.
Padding and completion-only supervision are shifted with the MTP targets.

```sh
python -m mlx_vlm.train \
  --model /path/to/qwen3.5-target \
  --mtp-model /path/to/matching-original-checkpoint-or-split-mtp \
  --mtp-loss-weight 0.3 \
  --data data --train-on-completions
```

`--mtp-model` must contain floating-point native MTP weights. The base can be
quantized; optional training-time base quantization leaves the MTP head in
floating point. Select the algorithm with `--algorithm sft`, `dpo`, `orpo`,
`grpo`, or `ppo`.

In Python, attach a fresh, unbound head **after** preparing the base model:

```python
from mlx_vlm.speculative.drafters import load_drafter
from mlx_vlm.trainer import attach_mtp_head

head, _ = load_drafter("/path/to/matching-mtp", kind="mtp")
model = prepare_model_for_training(model, lora_rank=8)
attach_mtp_head(model, head)
args = VLMTrainingArgs(mtp_loss_weight=0.3, train_on_completions=True)
# Pass model and args to Trainer as above.
```

Adapter training updates the base adapters and the full MTP head. Checkpoints
include the head under `mtp_head.*`. To resume, prepare the base with
`prepare_model_for_training(..., checkpoint_path=...)`, then call
`attach_mtp_head(model, head, checkpoint_path=...)` with the same checkpoint. The CLI needs
the same `--mtp-model` and `--mtp-loss-weight` with `--resume-adapter-file`.
For speculative inference, load the base adapters, then restore the head's
`mtp_head.*` weights into the matching drafter with that prefix removed.

Reports include `mtp_loss` and `num_mtp_tokens`. `nll`, perplexity, and token
accuracy still describe the base next-token predictions; the reported `loss`
includes the weighted auxiliary objective. Sequences with fewer than three
tokens contribute zero MTP loss. The legacy `TrainingArgs` / `SFTTrainer` API
also accepts `mtp_loss_weight` after preparing the base and attaching the head.

DPO and ORPO apply auxiliary MTP supervision to chosen responses only. GRPO
applies it to generated completion tokens, including samples with negative
advantages; it is an additional supervised objective, independent of rewards.
Reference-model scoring is unchanged. Preference and GRPO MTP use an extra
policy forward when enabled; SFT reuses its existing forward. Other native
heads can implement `training_logits(tokens, hidden, attention_mask, model)`
and register as `model.mtp_head`; the built-in attachment helper currently
validates Qwen3.5 heads only.

For `train_type="full"`, attach the head before preparing the model so strict
full-checkpoint loading can restore it with the base. The CLI handles this order.
This trains all target weights and the MTP head together. The MTP objective also
backpropagates through the target hidden states and shared embeddings/output
projection. Full training requires floating-point weights and more memory;
preparation dequantizes packed target weights if necessary.

```python
head, _ = load_drafter("/path/to/matching-mtp", kind="mtp")
attach_mtp_head(model, head)
model = prepare_model_for_training(
    model, train_type="full", checkpoint_path=None,
)
args = VLMTrainingArgs(mtp_loss_weight=0.3, train_on_completions=True)
# Pass model and args to Trainer with an explicit optimizer.
```

For the CLI recipe above, add `--train-type full`. Full checkpoints contain both
target and `mtp_head.*` weights. Resume with the same model/head configuration
and `--resume-adapter-file`. A separately exported head must be paired with the
fine-tuned target, including its updated shared embeddings and output projection.

## Training and validation metrics

Every task loss returns a scalar loss and a dictionary of scalar metrics:

```python
def loss(model, batch):
    # Compute the objective and any diagnostics using MLX.
    loss_value = ...
    metrics = {
        "weight": supervised_tokens,
        "num_tokens": supervised_tokens,
        "my_quality_score": quality_score,
    }
    return loss_value, metrics
```

Both training and scheduled validation print every reported metric by iterating
through the dictionary. Metric names flow through to callbacks/W&B and
`trainer.log_history`, with `train_` or `val_` prefixes. `trainer.train()` returns
the last report and final scheduled validation; `trainer.evaluate()` returns
all validation metrics. For example:

```python
metrics = trainer.train()
for name, value in metrics.items():
    print(f"{name}: {value}")
report_history = trainer.log_history  # Reports from the latest train() run.
validation = trainer.evaluate()
```

`weight` controls the loss and diagnostic means (supervised tokens for SFT,
pairs for preference objectives); it defaults to 1 for an empty metrics dict.
Names starting with `num_` are summed counts. Other metrics are weighted means,
with separate denominators for metrics that are omitted in some batches.
Use nonnegative scalar weights and integer counts; loss and metrics must stay
in MLX inside a compiled loss, without `.item()` or Python tensor-dependent
branches. Distributed workers must emit the same metric keys for each batch.
Previous scalar losses and `(loss, weight)` custom callables are accepted for
compatibility. Unreduced tensor helpers such as `token_cross_entropy` continue
to return tensors for composing objectives.

SFT reports `token_accuracy` over supervised next-token targets and `nll`.
Perplexity is `exp(weighted_mean_nll)`, computed after aggregation. DPO reports
reward accuracy/margin, chosen/rejected rewards, and sequence log-probabilities.
ORPO reports preference accuracy, odds margin, chosen NLL, and preference loss.
These are training diagnostics; domain-specific held-out evaluations remain
necessary to assess OCR or instruction-following quality.

The shared engine also reports the actual optimizer learning rate, cumulative
supervised tokens, cumulative processed tokens, sequences, throughput, optimizer
updates, step/data preparation time, progress/ETA, and active/cache/peak MLX
memory in decimal GB. Counts are reduced globally across distributed workers;
timings and memory describe the reporting worker.

`processed_tokens` counts non-padding `input_ids[:, :-1]` positions passed to
the policy, including prompts and media placeholders. `trained_tokens` counts
supervised next-token targets. These counts include repeated training examples
but exclude DPO reference forwards and checkpoint recomputation; DPO separately
reports `num_reference_tokens`. `processed_tokens_per_second` uses synchronized
training compute time (forward, backward, and optimizer updates), excluding data
preparation. `end_to_end_tokens_per_second` also includes batch preparation,
but excludes validation/checkpoint/report overhead. Validation's
`val_processed_tokens_per_second` measures synchronized forward/loss compute
without backward or updates. `elapsed_time` includes validation, reporting,
and checkpoint overhead; ETA estimates from elapsed time per microstep. First
steps can include compilation and warm-up.

`train_num_vision_tokens` counts image/video input positions per reporting
interval; `total_vision_tokens` accumulates them across the run, and
`vision_tokens_per_second` reports their training throughput. Validation exposes
`val_num_vision_tokens` and `val_vision_tokens_per_second`. Counts use the model's
configured image/video token IDs, after processor expansion, and exclude padding
and the final token omitted by causal shifting. For Qwen this counts merged visual
embeddings presented to the language model, not the vision encoder's raw patches
or image boundary markers. Models that inject visual embeddings without expanded
token IDs need a model-specific mask to count those embeddings.

The shared `cross_entropy(..., vision_mask=...)` accepts a boolean mask aligned
with logits [B, T]. This is a forward-input mask, independent of the target loss
mask: prompt images are counted even with completion-only supervision. It adds
`num_vision_tokens` to the returned metrics without changing loss weighting,
accuracy, or gradients. Text-only batches report zero vision tokens.

A custom loss can report additional counts such as `num_processed_tokens`,
`num_padded_tokens`, and `num_sequences` to enable the engine's token throughput
and padding diagnostics. The custom-loss notebook shows this using
`vlm_batch_metrics(batch, model)`; replacing only the loss requires no engine changes.

## CLI

```sh
python -m mlx_vlm.train \
  --model mlx-community/Qwen2.5-VL-3B-Instruct-4bit \
  --data data --algorithm sft --train-on-completions \
  --batch-size 1 --gradient-accumulation-steps 4 \
  --iters 100 --learning-rate 1e-4 \
  --adapter-file adapters/sft/weights.safetensors

python -m mlx_vlm.train \
  --model mlx-community/Qwen2.5-VL-3B-Instruct-4bit \
  --data preferences --algorithm orpo --beta 0.1 \
  --adapter-file adapters/orpo/weights.safetensors
```

DPO uses `--algorithm dpo` and optionally `--reference-model`; otherwise it
loads a separate copy of `--model`. Use `--train-type dora` or `full` to change
model preparation. `--quantization-bits 4` enables optional base quantization.
`--train-vision` also unfreezes the vision tower/projector for CLI training.

`--data` loads a JSONL file, a folder with `train.jsonl` and optional
`validation.jsonl` / `valid.jsonl`, or a Hub dataset repository containing those
files. Relative image paths resolve against the split folder. For datasets
published in Parquet or other Hugging Face formats, use `--dataset owner/name`
and optionally `--hf-dataset-config name` instead. Select splits with
`--train-split` and `--validation-split`.

The previous CLI's main flag aliases are supported: `--model-path`,
`--train-mode`, `--split`, `--adapter-path`, `--output-path`, and
`--full-finetune`. `--output-path` accepts a weights file or an output folder.
`--dataset-config` now accepts a JSON object of preprocessing options; use
`--hf-dataset-config` for a Hugging Face configuration name.

Settings can be saved in JSON or YAML and loaded with `--config path`:

```yaml
model: mlx-community/Qwen2.5-VL-3B-Instruct-4bit
data: data
algorithm: sft
iters: 100
batch_size: 1
train_on_completions: true
adapter_file: adapters/sft/weights.safetensors
```

Explicit command-line flags override configuration values. `--epochs` counts
complete batches within each media group and cannot be combined with an explicit
`--iters`. `iters` counts microbatches; gradient accumulation reduces optimizer
updates. Incomplete global batches are dropped, so start with batch size 1.
`--steps-per-eval none` disables scheduled evaluation, `--val-batches -1`
evaluates the full prepared split, and `--cache-size` bounds the media cache.
Compilation is opt-in with `--compile`.

The CLI constructs the optimizer separately using `--optimizer` (default
`adamw`), `--learning-rate` (default `1e-5`), and `--weight-decay` (default
`0.0`). These CLI options are not fields of the training argument dataclasses.

Adam/AdamW are tuned with `--beta1`, `--beta2`, `--optimizer-eps` and
`--bias-correction`. `--grad-clip N` (a training argument) clips the global
gradient norm after accumulation and averaging, just before each update.

`--lr-schedule` takes a name or a JSON/YAML object and `--warmup-steps` adds a
linear ramp from `--warmup-init`:

```bash
--lr-schedule '{"name": "cosine_decay", "warmup": 10, "warmup_init": 1e-7, "arguments": [2e-4, 800, 2e-6]}'
--lr-schedule cosine_decay --warmup-steps 10 --min-learning-rate 2e-6
```

A bare `cosine_decay` decays from `--learning-rate` to `--min-learning-rate`
over the updates left after warmup. Schedule steps count optimizer updates,
not microsteps (`iters / gradient_accumulation_steps`, rounded up), including
`--epochs`-derived `iters`. Reported `learning_rate` follows the schedule.

## Self-describing CLI and run manager

The CLI reads its tasks, algorithms and options from the trainer registry and
the config dataclasses. Registering a new algorithm or modality is enough for
it to appear in every command below; nothing here lists them by hand.

```sh
python -m mlx_vlm.train --describe          # JSON: tasks, algorithms, options
python -m mlx_vlm.train --model <model> --iters 200 --dry-run   # validate only
python -m mlx_vlm.train --model <model> --progress-file progress.jsonl
```

`--describe` reports each option's flag, type, default, choices and help, and
takes an algorithm's description from the first docstring line of its config
class. `--progress-file` appends one JSON object per report (`start`, `train`,
`validation`, then `end` or `capped`).

Usage caps keep a run within a budget:

| Flag | Effect |
|---|---|
| `--max-iters N` | Refuse a run longer than `N` iterations, including `--epochs`-derived ones. |
| `--max-minutes M` | Save the weights and stop after `M` minutes of wall time. |
| `--max-memory-gb G` | Set MLX's memory limit to `G` and save and stop once active memory passes it. |

Time and memory are checked at each training report, so a run ends within
`steps_per_report` iterations of passing a cap. A capped run exits with status
0 and keeps its weights.

`mlx_vlm.train_runs` runs training in the background for a host application
(for example a Nativ extension). Every command prints one JSON document:

```sh
python -m mlx_vlm.train_runs describe
python -m mlx_vlm.train_runs validate-model <model>
python -m mlx_vlm.train_runs inspect-dataset --options '{"data": "data"}'
python -m mlx_vlm.train_runs check --options '{"model": "<model>", "algorithm": "sft"}'
python -m mlx_vlm.train_runs start --options-file options.json --name my-run
python -m mlx_vlm.train_runs status          # newest run; or pass a run id or name
python -m mlx_vlm.train_runs log --lines 50
python -m mlx_vlm.train_runs history       # every metric as [iteration, value] points
python -m mlx_vlm.train_runs list
python -m mlx_vlm.train_runs stop            # saves weights and trainer state first
python -m mlx_vlm.train_runs continue        # carry on an ended run in a new run
python -m mlx_vlm.train_runs config          # the options a run was started with
python -m mlx_vlm.train_runs sample          # latest generated output (GRPO)
python -m mlx_vlm.train_runs delete <run>    # remove an ended run and its files
python -m mlx_vlm.train_runs limits
```

Options are a JSON object keyed by the option names from `describe`, and are
validated by the training parser itself. Each run is a detached
`mlx_vlm.train` process with its own folder under `~/.mlx-vlm/runs/<run_id>/`
(`--runs-dir` or `MLX_VLM_RUNS_DIR`) holding `config.json`, `run.json`,
`train.log`, `progress.jsonl` and `adapters/`. State is on disk, so runs
survive a restart of the host. A run ends as `completed`, `capped`, `stopped`
or `failed`. Set `export_qat_path` in the options to also save a merged,
standalone model when training completes. Relative export paths resolve from
the caller's directory. A stopped or capped run saves its training checkpoint
and defers the export until a continuation finishes.

`stop` asks the run to end at its next report: it saves its weights and a
`trainer_state.safetensors` (optimizer state, random state and position)
beside them. `continue` then starts a new run that restores all of it and
trains the iterations that were left, so the two parts together match one
uninterrupted run, including the learning-rate schedule. A run that reached a
usage cap continues the same way. A run that failed or was killed saved no
state and continues from its last saved weights with a fresh optimizer. The
same works from the CLI with `--resume-adapter-file` plus `--resume-state`.
Validation and checkpoint intervals are counted from where the new run starts.
New trainer-state files also preserve pending gradients and their microbatch
count when a run stops between optimizer updates. Older files saved mid-window
start a fresh accumulation window because they lack those gradients.

Caps are set by whoever launches the manager, as flags before the command or
as environment variables, and are passed on to every run:

| Flag | Environment variable | Default |
|---|---|---|
| `--max-concurrent-runs` | `MLX_VLM_TRAIN_MAX_CONCURRENT_RUNS` | 1 |
| `--max-iters` | `MLX_VLM_TRAIN_MAX_ITERS` | unlimited |
| `--max-minutes` | `MLX_VLM_TRAIN_MAX_MINUTES` | unlimited |
| `--max-memory-gb` | `MLX_VLM_TRAIN_MAX_MEMORY_GB` | unlimited |
| `--max-runs-per-day` | `MLX_VLM_TRAIN_MAX_RUNS_PER_DAY` | unlimited |

A `limits.json` file in the runs folder sets the same caps for every client
of that folder, for example `{"max_iters": 2000, "max_minutes": 60}`; `null`
means unlimited. A flag or environment variable can tighten a cap from the
file but cannot loosen it.

`MLX_VLM_TRAIN_PYTHON` selects the Python that runs training when it differs
from the one running the manager.

## Row formats

SFT rows contain chat messages and optional images:

```json
{"images": ["images/red.png"], "messages": [{"role": "user", "content": "Which color?"}, {"role": "assistant", "content": "Red."}]}
```

`conversations` with `from`/`value` roles and `question`/`answer` rows are also
accepted. In Python, image values can be PIL images or decoded Hugging Face image
records. `train_on_completions=True` derives a mask from the tokenized assistant
prefix. Truncation that would remove image placeholders is rejected.

Preference rows share media and a prompt:

```json
{"images": ["images/red.png"], "prompt": "Which color?", "chosen": "Red.", "rejected": "Blue."}
```

Full chosen/rejected chat histories are supported too. Custom column names can
be passed through `dataset_config`, for example
`{"prompt_feature": "question", "chosen_feature": "good", "rejected_feature": "bad"}`.

## Speech recognition (ASR)

`--task asr` trains mlx-audio speech-to-text models on rows with an audio path
(relative to the split folder), a transcript and an optional language:

```json
{"audio": "clips/0001.wav", "text": "Hello there.", "language": "en"}
```

```bash
python -m mlx_vlm.train --task asr --model mlx-community/whisper-tiny-asr-fp16 --data speech
```

Use `--data` for Hub repositories with JSONL splits and relative audio paths.
This example uses the model's own audio loader and resampler.

```bash
python -m mlx_vlm.train --task asr --model mlx-community/parakeet-tdt_ctc-110m \
  --data Goekdeniz-Guelmez/mlx-omni-lora-stt-tts-demo
```

For Hugging Face datasets with an `Audio` column, use `--dataset`. Some
dataset builders require PyTorch and TorchCodec to create that column.
Split Whisper and Qwen2-Audio recordings into clips of at most 30 seconds
and give each clip its corresponding transcript.

The model picks its objective. Decoders (Whisper, Qwen3-ASR, Voxtral, Canary,
Granite Speech and others) use next-token cross-entropy on transcript tokens
only. Frame classifiers (Parakeet CTC, MMS, SenseVoice, Granite Speech 5 CTC)
use CTC. Empty CTC transcripts supervise blank frames. Each utterance runs
separately, with only the padding required by its model. Frozen BatchNorm
layers keep their running statistics during adapter training.

With `--compile`, Qwen3-ASR runs a frozen audio encoder before the compiled
decoder training step. When the audio encoder is trainable, Qwen3-ASR
compiles just the loss so the encoder can read sequence lengths on the host.
Fun-ASR-Nano, GLM-ASR, MOSS and VibeVoice-ASR also compile just the loss.
Gradients still flow through all trainable layers.

For Python adapter training, use `model = prepare_model_for_training(load(model_id))` with
`load` from `mlx_audio.stt`. Pass the returned module to
`Trainer(model, args, task="asr", ...)`. No processor is
needed, and `dataset_config={"language": "de"}` sets the default language.
A model of another family can define `training_objective`, `prepare_example`
and `forward_logits` itself (see `mlx_vlm/trainer/asr/models.py`).

## Saving and continuing training

Checkpoints contain trainable weights and `adapter_config.json`, including
adapter targets and base quantization metadata. Keep both together and reload
onto the original base:

```python
model, processor = load(MODEL_ID)
model = prepare_model_for_training(
    model,
    checkpoint_path="adapters/sft/weights.safetensors",
)
model.eval()
```

For full checkpoints, also pass `train_type="full"`. A checkpoint folder can
contain `weights.safetensors` or `adapters.safetensors`; pass a file to select
numbered checkpoints. Set `--resume-adapter-file` in the CLI to continue with
a fresh optimizer. Optimizer and RNG state are not saved.

Callbacks implement `TrainingCallback.on_train_loss_report` and
`on_val_loss_report`. Pass a callback through `training_callback`, or use
`--wandb project` after installing the optional `wandb` package.

## Backend structure and compatibility

`trainer/common` owns configuration, model preparation, the shared engine,
callbacks, and the `TrainingTask` contract. `trainer/datasets/loading.py` owns
JSONL loading and bounded caching. `trainer/vlm` owns VLM preprocessing and SFT,
ORPO, and DPO objectives. `trainer/peft` uses MLX-VLM's local LoRA/DoRA layers.
The registry in `trainer/api.py` selects the supported VLM tasks; a custom
`TrainingTask` can be passed directly to `Trainer`.

Existing functional SFT/ORPO trainers and dataset imports remain available.
They use their original argument classes. The public `ORPOTrainingArgs` now
configures the notebook/shared engine API; import
`mlx_vlm.trainer.vlm.orpo.trainer.ORPOTrainingArgs` (also exposed as
`mlx_vlm.trainer.vlm.LegacyORPOTrainingArgs`) for the older `ORPOTrainer` /
`train_orpo` recipe.

`train(..., args=TrainingArgs(...))` and `SFTTrainer.fit()` run on the shared
engine and keep their historical batch format, loss arguments, checkpoint names,
and `None` return value.

## GRPO with optional vision inputs

[Text-only GRPO notebook](../examples/training/grpo_text_only.ipynb) starts
from `mlx-community/Qwen3.5-2B-4bit`, loading the already quantized model directly.
It trains directly on `mlx-community/simple-grpo` using correctness and
`<think>...</think><answer>...</answer>` format rewards, inspired by
[DeepSeek-R1-Zero](https://arxiv.org/html/2501.12948v1#S2.SS2). The supplied
`valid` and `test` partitions remain separate from training. The notebook
includes baseline/final evaluation, numeric answer verification, KL against a
frozen copy of the starting checkpoint, and prompt-template saving/reload. It
uses the published training instruction from
[Table 1 of the R1 paper](https://arxiv.org/html/2501.12948v1#S2.T1), inserting
the question between `User:` and `Assistant:` without arithmetic-specific
instruction additions or a prefilled `<think>` token. Its map function builds
the complete prompt string and keeps the answer in a separate reward column.
`dataset_config={"apply_chat_template": False}` passes the mapped prompt directly
to the processor; no chat-template override is needed. This
checkpoint is already post-trained, so the tutorial adds reasoning rewards
without another SFT warm-up; it does not reproduce DeepSeek's pretrained-only
initialization, training scale, or reasoning results.

[Vision GRPO notebook](../examples/training/grpo_vision.ipynb) trains
`mlx-community/Qwen3.5-2B-4bit` on LaTeX OCR with image-conditioned sampled
responses, similarity/exact-match rewards, evaluation, and adapter saving.

```python
import mlx.optimizers as optim

from mlx_vlm.trainer import GRPOTrainingArgs, Trainer

args = GRPOTrainingArgs(
    group_size=4, max_completion_length=128, max_seq_length=4096,
    beta=0.0, grad_checkpoint=True,
)
rows = [{"prompt": "What color is the object?", "image": image, "answer": "red"}]
trainer = Trainer(
    model, args, processing_class=processor, train_dataset=rows,
    optimizer=optim.AdamW(learning_rate=1e-5, weight_decay=0.0),
    reward_funcs=[my_reward], reward_weights=[1.0],
)
metrics = trainer.train()
```

Omit `image` for text-only GRPO. Use `images` for multiple images, or `messages`
for a chat conversation ending with a user prompt. Optional `system` adds a
system message to string prompts. `dataset_config` accepts `prompt_feature`,
`answer_feature`, `image_feature`, and the existing image resize settings.
Answers are reward metadata only; they never enter the model prompt.
For a prompt already formatted by your dataset map function, set
`dataset_config={"apply_chat_template": False}`. Supply a non-empty string in
`prompt` containing the complete instruction and generation prefix; omit a
separate `system` field. The default applies the model's chat template to raw
questions or conversations. Keep the reference answer in `answer` for rewards.
Prepared rows have `inputs` (processor IDs, mask, and media), `prompt`, `answer`,
and optional `metadata`; even with `prepared=True`, GRPO needs a processor or
its tokenizer for decoding. Audio and video GRPO are not currently supported.

A reward callback accepts keyword arguments `prompts`, `completions`, `answer`,
`types`, and `metadata` (use `**kwargs` for unused fields) and returns one
float per completion. Multiple callbacks are combined with `reward_weights`.
`None`/NaN means an inapplicable reward; every completion needs at least one
valid reward. The default `accuracy_reward` compares stripped answers exactly,
including responses inside `<answer>...</answer>`. Reward normalization uses
CPU population standard deviation per prompt group and `advantage_epsilon`.
Equal rewards yield zero policy advantages; monitor `grouped_reward_std`.

The loss and optimizations follow
[MLX-LM-LoRA's GRPO implementation](https://github.com/Goekdeniz-Guelmez/mlx-lm-lora/blob/main/mlx_lm_lora/trainer/grpo_trainer.py):

- Preserve sampled token IDs, including EOS; decode only for rewards.
- Compute each reward once over complete groups on the CPU.
- Generate and differentiate one completion at a time, synchronizing gradients
  between completions to avoid retaining all rollout activation graphs.
- Normalize loss chunks by their actual denominator: sequence mean for `grpo`,
  total completion tokens for `bnpo`, fixed maximum length for `dr_grpo`.
- Score only completion positions. Qwen3.5 runs its vocabulary head in bounded
  `logit_chunk_size` chunks and reuses frozen vision features within each group.
  Other VLMs use their public model forward.
- Reuse the shared gradient accumulation, checkpointing, distributed gradient
  averaging, callbacks, metrics, and adapter persistence.

`importance_sampling_level="sequence"` enables GSPO-style sequence ratios;
`"token"` is the default. `epsilon_high` supplies the asymmetric upper clipping
width used by DAPO. Each rollout is consumed once before its generating policy
updates, so ratios start at one and clipping diagnostics normally remain zero;
this is not multi-epoch PPO or DAPO dynamic resampling. Keep adapter dropout at
zero for consistent rollout/scoring probabilities.

`beta=0` skips reference scoring. For KL regularization, set `beta>0` and pass a
separate compatible `reference_model`; the trainer freezes it. A reference is
never treated as the old policy. KL uses a stable `expm1` estimator, caps extreme
positive log ratios, and reports saturation as `kl_clip_ratio`. Sequence limits
include prompt, image, and generated tokens; oversized prompts raise an error
instead of truncating image slots. Evaluation samples fresh groups, so reward
means and actual completions are more useful quality measures than GRPO loss.

CLI example (JSONL rows use the same schema):

```sh
python -m mlx_vlm.train \
  --algorithm grpo --model mlx-community/Qwen3.5-2B-4bit \
  --data ./vision_grpo_data --group-size 4 \
  --max-completion-length 128 --max-seq-length 4096 \
  --grad-checkpoint --reward-functions accuracy_reward \
  --output-path adapters/grpo
```

Custom callbacks can be defined in `--reward-functions-file rewards.py`, selected
with `--reward-functions first_reward,second_reward`, and weighted with
`--reward-weights '[0.8, 0.2]'`. The CLI loads a separate base reference when
`--beta` is positive; override it with `--reference-model` if needed.

### Online PPO

`algorithm="ppo"` (or `PPOTrainingArgs`) uses the GRPO dataset and reward
callbacks. It records each generated token's log-probability under the sampler.
Replay applies the same media mask, top-p, min-p, top-k and temperature settings
to the updated policy before computing the clipped probability ratio.
Use a positive temperature and allow multiple candidates for a policy gradient.

Each buffer holds up to `gradient_accumulation_steps` rollouts. The trainer
makes `ppo_epochs` passes (default 2) over the buffer, with one optimizer update
per pass, including for a short buffer at the end of a dataset epoch.
`--epochs` counts dataset passes. `--iters` counts microbatches including
replays and can stop partway through a buffer. Completion counts include replays.

There is no value head. With the default `group_size=1`, rewards are whitened
across each rank's batch (`batch_size` defaults to 4 and needs at least two
prompts per rank); `group_size>1` keeps GRPO's per-prompt baseline. Defaults
otherwise follow PPO: `epsilon=0.2` and token-mean `grpo_loss_type="bnpo"`.
`beta>0` adds the same KL penalty against a frozen reference model.

```sh
python -m mlx_vlm.train \
  --algorithm ppo --model mlx-community/Qwen3.5-2B-4bit \
  --data ./vision_grpo_data --batch-size 4 --ppo-epochs 2 \
  --max-completion-length 128 --max-seq-length 4096 \
  --reward-functions accuracy_reward --output-path adapters/ppo
```

### Quantization-aware full training

Use weight-only affine QAT through the same preparation and Trainer path:

```python
model = prepare_model_for_training(
    model, train_type="full", qat=True, quantization_bits=4,
    quantization_group_size=64,
)
```

The equivalent CLI options are `--train-type full --qat --quantization-bits 4`.
QAT simulates quantization on eligible standard Linear weights with straight-through
gradients; embeddings and Linear layers whose input width is incompatible with
the group size remain floating point. It supports 4/8 bits and groups of 32/64/128.
Checkpoints contain floating-point master weights in the existing full checkpoint
format. Resume with `qat=True` (or `--qat`). This uses full-training memory.

Export packed inference weights after training with one call:

```python
from mlx_vlm import export_model

export_model(model, processor, "qat-inference", model_path=MODEL_ID)
# Load directly for inference:
model, processor = load("qat-inference")
```

The output must be a new directory. `export_model` automatically packs QAT layers
at their trained bit/group settings, preserves other layers, fuses LoRA/DoRA
adapters when present, and saves the config and processor assets. It derives
quantization metadata from the exported layers. The live training model is
restored after saving. The result is a standalone inference model.

An attached MTP head is saved separately in the export's `mtp/` directory using
its training weights. Load the target with `load(export_path)` and the head with
`load_drafter(str(export_path / "mtp"), kind="mtp")`.

For non-QAT training the same function keeps the current float/packed layout.
Force quantization of compatible float layers with:

```python
export_model(
    model, processor, "quantized-inference", model_path=MODEL_ID,
    quantize=True, bits=4, group_size=64,
)
```

With `quantize=True`, ordinary float layers default to 4 bits/group 64; QAT layers
keep their trained settings unless `bits`/`group_size` are explicitly supplied.
`quantize=False` saves QAT master weights without adding quantization; existing
packed layers remain packed. Forced quantization skips incompatible float layers.
Full QAT checkpoints now record their QAT settings, so preparation restores them
automatically on resume. Older checkpoints need explicit QAT settings.
Saved settings are also restored when `qat=True` or `--qat` is supplied. Explicit
bit/group settings must match the checkpoint; omit them to restore its settings.

All QAT notebooks end with `export_model(...)`. CLI training supports
`--export-model-path inference` (the old `--export-qat-path` remains an alias).
Add `--export-quantize` to force quantization. Float training checkpoints remain
separate for resuming. `export_qat_model` remains a compatibility wrapper.
