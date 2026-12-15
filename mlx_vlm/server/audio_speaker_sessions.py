"""Keep the diarizer's speaker cache for a live recording, on the audio worker.

The existing multipart endpoint and serialized audio queue own authentication,
model loading and cancellation. Ordinary file diarization is unchanged.
"""

import math
import time
import weakref
from dataclasses import dataclass, is_dataclass, replace

import numpy as np
from fastapi import HTTPException

SAMPLE_RATE = 16000
MAX_STREAM_SECONDS = 8 * 3600
MAX_CHUNK_SECONDS = 60


@dataclass(frozen=True)
class LiveOptions:
    stream_id: str
    sample_offset: int = 0
    cancel: bool = False


@dataclass
class LiveStream:
    model: object
    state: object
    segments: list
    touched: float


class LiveDiarization:
    def __init__(self):
        self.streams = {}

    def run(self, request, model, options):
        key, offset, cancel = options.stream_id, options.sample_offset, options.cancel
        now = time.monotonic()
        for expired in [k for k, s in self.streams.items() if now - s.touched > 1800]:
            del self.streams[expired]
        if cancel:
            self.streams.pop(key, None)
            return {
                "stream_id": key,
                "processed_until": offset / SAMPLE_RATE,
                "segments": [],
            }
        stream = self.streams.get(key)
        if stream is None:
            if offset != 0:
                raise HTTPException(
                    409, "Live speaker session expired; start a new recording."
                )
            if len(self.streams) >= 16:
                raise HTTPException(429, "Too many active speaker sessions.")
            if not hasattr(model, "config") or not all(
                callable(getattr(model, name, None))
                for name in ("init_streaming_state", "set_streaming_config", "feed")
            ):
                raise HTTPException(
                    400, "This diarization model does not support live sessions."
                )
            state = model.init_streaming_state()
            if not is_dataclass(state) or not hasattr(state, "samples_received"):
                raise HTTPException(
                    400, "This model does not expose a compatible streaming state."
                )
            stream = LiveStream(weakref.ref(model), state, [], now)
            self.streams[key] = stream
        if stream.model() is not model:
            self.streams.pop(key, None)
            raise HTTPException(
                409, "Live speaker model was unloaded; start a new recording."
            )
        if stream.state.samples_received != offset:
            raise HTTPException(
                409, "Live speaker audio must be contiguous and sent once."
            )
        # The cached model also handles saved recordings. Change only this request's
        # latency configuration and restore it before the serialized worker yields.
        original_config = model.config
        try:
            model.set_streaming_config("low")
            for pcm in request.payload.chunks(request.check_cancelled):
                result, stream.state = model.feed(
                    pcm, stream.state, sample_rate=SAMPLE_RATE
                )
                self._append(stream.segments, result.segments)
            request.check_cancelled()
            # Flush a COPY for provisional lookahead. The authoritative state keeps
            # its pending samples, so the next feed can revise the trailing second.
            # MLX-Audio's streaming state rebinds arrays instead of mutating them;
            # a dataclass copy isolates the flush without copying the GPU cache.
            preview, _ = model.feed(
                np.empty(0, dtype=np.float32), replace(stream.state), final=True
            )
            result_segments = [dict(s) for s in stream.segments]
            self._append(result_segments, preview.segments)
            end = stream.state.samples_received / SAMPLE_RATE
            cutoff = max(0, end - 60)
            stream.segments = [s for s in stream.segments if s["end"] > cutoff]
            stream.touched = time.monotonic()
            return {
                "stream_id": key,
                "processed_until": end,
                "segments": [
                    dict(s, start=max(cutoff, s["start"]))
                    for s in result_segments
                    if s["end"] > cutoff
                ],
            }
        except BaseException:
            # Never keep a partially consumed session after cancellation/failure.
            self.streams.pop(key, None)
            raise
        finally:
            model.config = original_config

    @staticmethod
    def _append(destination, incoming):
        last = {s["speaker"]: s for s in destination}
        for s in incoming:
            start, end, speaker = float(s.start), float(s.end), int(s.speaker)
            if (
                not all(math.isfinite(x) for x in (start, end))
                or start < 0
                or end <= start
                or speaker < 0
            ):
                raise ValueError("Invalid live speaker timings")
            previous = last.get(speaker)
            if previous is not None and start <= previous["end"] + 1e-6:
                previous["end"] = max(end, previous["end"])
            else:
                segment = {"start": start, "end": end, "speaker": speaker}
                destination.append(segment)
                last[speaker] = segment
        destination.sort(key=lambda s: (s["start"], s["speaker"]))
