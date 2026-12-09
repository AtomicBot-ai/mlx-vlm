# Live diarization

`POST /v1/audio/diarizations` (also `/audio/diarizations`) can retain the model's
speaker cache across successive audio uploads. Without the fields below, it
continues to analyze each complete recording independently.

| Multipart field | Meaning |
| --- | --- |
| `stream_id` | Client-generated UUID, unique per recording and audio source. |
| `sample_offset` | Number of mono 16 kHz samples already accepted. Starts at `0`. |
| `stream_cancel` | `true` releases the session; defaults to `false`. |

Use the same model and revision throughout a session. The default is
`nativ-community/Nemotron-3-Diarization`. Models must expose MLX-Audio's streaming
state contract (`init_streaming_state`, `set_streaming_config`, `feed`, and a
copyable dataclass state whose array updates are not in-place). Unsupported
models return HTTP 400. Session IDs identify state within this server process;
they are not saved speaker profiles or cross-source identities.

Send consecutive audio, including quiet speech and pauses. Do not resend growing
ASR previews or leave gaps. Each upload accepts 512 samples through 60 seconds;
the session limit is eight hours. Normal audio files are decoded and resampled,
or use `input_format=pcm_f32le`, `sample_rate=16000` for mono little-endian float32.
Offsets count the decoded 16 kHz samples, not bytes or original-rate samples.

The JSON result retains `model`, `revision`, and `segments`, and adds `stream_id`
and `processed_until` (seconds of accepted audio). Segment timestamps are absolute
within the session. Each response replaces the last 60 seconds of speaker timings;
the trailing lookahead is provisional and may change with later audio. A preview
flush uses a copy of the streaming state, preserving its pending audio and speaker
cache for the next request. The model's low-latency preset applies only during
this request; ordinary saved-recording analysis keeps its original configuration.

Example for an existing mono 16 kHz float32 PCM file (no audio playback):

```python
import uuid
from pathlib import Path

import requests

url = "http://127.0.0.1:8080/v1/audio/diarizations"
session_id, offset = str(uuid.uuid4()), 0
# Supply Authorization: Bearer ... here if the server requires an API key.
headers = {}
fields = {"input_format": "pcm_f32le", "sample_rate": "16000", "stream_id": session_id}
try:
    with Path("conversation.f32").open("rb") as audio:
        while chunk := audio.read(5 * 16000 * 4):
            if len(chunk) < 512 * 4:  # pad a final partial frame with silence
                chunk += bytes(512 * 4 - len(chunk))
            response = requests.post(url, headers=headers,
                data={**fields, "sample_offset": str(offset)},
                files={"file": ("chunk.f32", chunk)}, timeout=120)
            response.raise_for_status()
            result = response.json()
            offset += len(chunk) // 4
            assert result["stream_id"] == session_id
            assert abs(result["processed_until"] * 16000 - offset) < 1
            print(result["segments"])
finally:
    response = requests.post(url, headers=headers,
        data={**fields, "sample_offset": str(offset), "stream_cancel": "true"},
        files={"file": ("empty.f32", bytes(512 * 4))}, timeout=120)
    response.raise_for_status()
```

Close is idempotent and does not load a model. Cancellation or an inference
failure discards partially consumed state. HTTP 409 rejects missing/expired
sessions, a changed model instance, and duplicate or out-of-order offsets;
rejected offsets do not advance an otherwise valid session. Do not blindly retry
a request after an ambiguous connection failure: start a fresh UUID if its
accepted offset is unknown. A UUID with a nonzero offset never silently resets.

The existing authenticated, serialized audio worker owns all model calls and
sessions. It admits at most 16 live sessions (HTTP 429 at capacity), prunes
sessions idle for 30 minutes on the next live request, and releases every session
when the worker stops or the server unloads. Sessions do not keep model weights
loaded. These options apply only to standalone diarization, not ECAPA embeddings
or saved-file `response_format=diarized_json` transcription.
