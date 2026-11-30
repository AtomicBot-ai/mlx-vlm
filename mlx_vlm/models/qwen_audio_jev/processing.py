import json
import subprocess
import wave
from io import BytesIO
from pathlib import Path

import mlx.core as mx
import numpy as np
import requests
from mlx_audio.dsp import mel_filters
from transformers import PreTrainedTokenizerFast

from ..base import install_auto_processor_patch

SAMPLE_RATE = 16000
N_FFT = 400
CHUNK_SAMPLES = 2560
_SYSTEM = "You are an audio decision model. Base each answer on the supplied audio."


def decode_audio(source, *, streaming=False):
    """Use Jev's FFmpeg mono mix and resampler. In-memory waveforms are 16 kHz."""
    if isinstance(source, (np.ndarray, mx.array)):
        samples = np.asarray(source, dtype=np.float32)
        if samples.ndim != 1:
            raise ValueError("Jev expects a mono 16 kHz waveform")
        return samples
    if isinstance(source, str) and source.startswith(("http://", "https://")):
        try:
            response = requests.get(source, timeout=10)
            response.raise_for_status()
        except requests.RequestException as error:
            raise ValueError(f"Could not fetch Jev audio: {error}") from error
        source = BytesIO(response.content)
    if isinstance(source, BytesIO):
        data, path = source.getvalue(), "pipe:0"
    elif isinstance(source, (str, Path)):
        data, path = None, str(Path(source).expanduser().resolve())
    else:
        raise ValueError("Expected an audio file, URL, or mono 16 kHz array")

    try:
        result = subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-threads",
                "1",
                "-protocol_whitelist",
                "file" if data is None else "pipe",
                "-i",
                path,
                "-map",
                "0:a:0",
                "-ac",
                "1",
                "-ar",
                str(SAMPLE_RATE),
                "-f",
                "f32le",
                "-",
            ],
            input=data,
            capture_output=True,
            check=True,
            timeout=30,
        )
    except FileNotFoundError as error:
        raise ValueError("Install FFmpeg to decode Jev audio files") from error
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
        raise ValueError("FFmpeg could not decode the Jev audio input") from error
    samples = np.frombuffer(result.stdout, dtype="<f4")
    if not streaming:
        # The SDK trims a resampled PCM WAV to its declared duration. One
        # extra sample at a hop boundary changes the number of mel frames.
        try:
            with wave.open(path if data is None else BytesIO(data)) as wav:
                samples = samples[
                    : int(wav.getnframes() / wav.getframerate() * SAMPLE_RATE)
                ]
        except (wave.Error, EOFError):
            pass
    return samples


class JevProcessor:
    def __init__(self, tokenizer, filters=None, max_length=2048):
        self.tokenizer = tokenizer
        if filters is None:
            filters = mel_filters(
                SAMPLE_RATE, N_FFT, 128, norm="slaney", mel_scale="slaney", precise=True
            )
        self.filters = np.asarray(filters)
        self.max_length = max_length
        self.window = np.hanning(N_FFT + 1)[:-1].astype(np.float32)
        self.audio_start = self._token("<|audio_start|>")
        self.audio_end = self._token("<|audio_end|>")
        self.decide = self._token("<decide>")
        self.decide_streaming = self._token("<decide_streaming>")

    def _token(self, text):
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        if len(ids) != 1 or self.tokenizer.convert_ids_to_tokens(ids[0]) != text:
            raise ValueError(f"Jev requires a tokenizer with the trained token {text}")
        return ids[0]

    @classmethod
    def from_pretrained(cls, path, **kwargs):
        tokenizer = PreTrainedTokenizerFast.from_pretrained(path)
        return cls(tokenizer, max_length=kwargs.get("max_length", 2048))

    def save_pretrained(self, path):
        self.tokenizer.save_pretrained(path)

    def log_mel(self, waveform):
        """Centered Whisper STFT, dropping the final frame as in the Jev frontend."""
        x = np.asarray(waveform, dtype=np.float32)
        if x.ndim != 1 or len(x) <= N_FFT // 2 or not np.isfinite(x).all():
            raise ValueError(
                "Expected finite mono 16 kHz audio longer than 200 samples"
            )
        frames = np.lib.stride_tricks.sliding_window_view(
            np.pad(x, N_FFT // 2, mode="reflect"), N_FFT
        )
        frames = frames[::160][:-1]
        power = np.abs(np.fft.rfft(frames * self.window)) ** 2
        log = np.log10(np.maximum(power @ self.filters.T, 1e-10))
        return mx.array((np.maximum(log, log.max() - 8) + 4) / 4, dtype=mx.float32)

    def prefix(self, name, question, roles):
        request = {
            "state": {
                "audio": [
                    {"id": f"audio_{i}", "role": role} for i, role in enumerate(roles)
                ]
            },
            "model": "qwen-audio-jev",
            "questions": {name: question},
        }
        payload = json.dumps(request, ensure_ascii=False, separators=(",", ":"))
        if "<decide>" in payload or "<decide_streaming>" in payload:
            raise ValueError("Question text contains a reserved decision token")
        return self.tokenizer.encode(
            f"<|im_start|>system\n{_SYSTEM}\n\n{payload}<|im_end|>\n<|im_start|>user\n",
            add_special_tokens=False,
        )

    def pack(self, prefix, counts):
        if len(prefix) + sum(counts) + 2 * len(counts) + 1 > self.max_length:
            raise ValueError("Jev input exceeds the configured context length")
        ids, starts = list(prefix), []
        for count in counts:
            ids.append(self.audio_start)
            starts.append(len(ids))
            ids.extend([0] * count)
            ids.append(self.audio_end)
        ids.append(self.decide)
        return mx.array([ids]), starts


install_auto_processor_patch("qwen_audio_jev", JevProcessor)
