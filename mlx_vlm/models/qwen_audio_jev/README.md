# Qwen-Audio-3.1-Jev-Tiny

Jev answers named questions about audio with three trained heads. Use `mlx_vlm.predict` for a complete clip or `JevStreamingSession` for incoming audio. The original 927M-parameter checkpoint loads directly on Apple silicon. mlx-audio decodes file and URL inputs to mono 16 kHz. WAV, FLAC, and MP3 work without FFmpeg. In-memory inputs are mono float waveforms sampled at 16 kHz. [Model card](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny)

```python
from mlx_vlm import load, predict

model, processor = load("FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny")
questions = {
    "sound": {
        "type": "choice",
        "instructions": "Which sound is most prominent in audio_0?",
        "criteria": {"speech": "Human speech", "music": "Music", "noise": "Background noise"},
    }
}
result = predict(model, processor, None, questions, audio="recording.wav")
print(result["answers"]["sound"])
```

| Question type | Criteria | Answer |
| --- | --- | --- |
| `choice` | 2–64 labels, optionally mapped to descriptions | Winning label in `value` and a probability for each candidate |
| `bool` or `noul` | Optional descriptions keyed by `true` and `false` | Probability the proposition is true and a boolean `value` at threshold 0.5 |
| `score` | 2–10 level descriptions ordered from low to high | Expected zero-based level in `value` and probabilities keyed by level index |

For a score on a custom scale, add `"score_values": [1, 2, 3, 4, 5]` to a five-level question and read `answer["metadata"]["mapped_score"]`. For a comparison, pass `audio=[first, second]` and optionally `audio_roles=["reference", "comparison"]`. Refer to the clips as `audio_0` and `audio_1` in the question. Several named questions can share the same audio encoding.

```sh
python -m mlx_vlm decide --model FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny \
  --audio first.wav --audio second.wav \
  --questions '{"same":{"type":"bool","instructions":"Are audio_0 and audio_1 spoken by the same person?"}}'
```

The existing `POST /v1/decisions` endpoint accepts one clip in its `audio` field and the same `questions` object.

## Streaming

Jev produces one decision per 2,560 samples (160 ms). Each chunk has independent log-mel features. The decoder retains the audio and decision history. For a complete file, set `streaming=True` to get a sequence of timestamped decisions.

```python
question = {"type": "bool", "instructions": "Is human speech active now?"}
result = predict(
    model, processor, None, {"vad": question}, audio="recording.wav",
    streaming=True, pad_final_chunk=True,
)
for step in result["steps"]:
    print(step["time_seconds"], step["response"]["answers"]["vad"]["probability"])
```

For live input, keep one session per question and recording. `push()` accepts packets of any length and returns one result for each completed chunk. `finish(pad_final_chunk=True)` zero-pads a trailing partial chunk and timestamps it at the last real sample. The default context budget is 2,048 tokens, including the prompt and two tokens per streaming step.

```python
from mlx_vlm.models.qwen_audio_jev import JevStreamingSession

session = JevStreamingSession(model, processor, "vad", question)
for packet in mono_16khz_packets:
    for step in session.push(packet):
        print(step["time_seconds"], step["response"]["answers"]["vad"])
for step in session.finish(pad_final_chunk=True):
    print(step["time_seconds"], step["response"]["answers"]["vad"])
```

The standard quantizer targets the language backbone and preserves the audio encoder, adaptor and decision heads. Quantization can change probabilities. Use the original checkpoint when comparing calibration with the reference.

The checkpoint weights use CC BY-NC-SA 4.0. The upstream inference SDK uses MIT and credits its third-party components separately. [Weight license](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny/blob/main/LICENSE) · [SDK license](https://github.com/QwenAudio/Qwen-Audio-Jev/blob/main/LICENSE) · [Third-party notices](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny/blob/main/THIRD_PARTY_NOTICES.md)
