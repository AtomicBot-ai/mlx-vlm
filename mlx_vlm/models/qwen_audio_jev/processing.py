import json
import wave
from io import BytesIO
from pathlib import Path

import mlx.core as mx
import requests
from miniaudio import DecodeError
from mlx_audio.audio_io import read as read_audio
from mlx_audio.dsp import hanning, mel_filters, stft
from transformers import PreTrainedTokenizerFast

from ..base import install_auto_processor_patch

SAMPLE_RATE = 16000
N_FFT = 400
HOP_LENGTH = 160
CHUNK_SAMPLES = 2560
_SYSTEM = "You are an audio decision model. Base each answer on the supplied audio."


def as_float32(values):
    # MLX's DLPack importer cannot read views with negative strides.
    if any(stride < 0 for stride in getattr(values, "strides", ())):
        values = values.copy() if hasattr(values, "copy") else values.tolist()
    return mx.asarray(values, dtype=mx.float32)


def decode_audio(source, *, streaming=False) -> mx.array:
    """Decode files and URLs to mono 16 kHz. In-memory waveforms are already 16 kHz."""
    if isinstance(source, mx.array) or hasattr(source, "__array_interface__"):
        samples = as_float32(source)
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
        source = BytesIO(source.getvalue())
    elif isinstance(source, (str, Path)):
        source = str(Path(source).expanduser().resolve())
    else:
        raise ValueError("Expected an audio file, URL, or mono 16 kHz array")

    try:
        samples, _ = read_audio(
            source, dtype="float32", sample_rate=SAMPLE_RATE, nchannels=1
        )
    except (DecodeError, OSError, RuntimeError) as error:
        raise ValueError(f"Could not decode Jev audio: {error}") from error
    if not streaming:
        # The SDK trims a resampled PCM WAV to its declared duration. One
        # extra sample at a hop boundary changes the number of mel frames.
        try:
            if isinstance(source, BytesIO):
                source.seek(0)
            with wave.open(source) as wav:
                samples = samples[
                    : int(wav.getnframes() / wav.getframerate() * SAMPLE_RATE)
                ]
        except (wave.Error, EOFError):
            pass
    return mx.asarray(samples, dtype=mx.float32)


class JevProcessor:
    def __init__(self, tokenizer, filters=None, max_length=2048):
        self.tokenizer = tokenizer
        if filters is None:
            filters = mel_filters(
                SAMPLE_RATE, N_FFT, 128, norm="slaney", mel_scale="slaney", precise=True
            )
        self.filters = as_float32(filters)
        self.max_length = max_length
        self.window = hanning(N_FFT, periodic=True)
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
        x = as_float32(waveform)
        if x.ndim != 1 or len(x) <= N_FFT // 2 or not mx.isfinite(x).all().item():
            raise ValueError(
                "Expected finite mono 16 kHz audio longer than 200 samples"
            )
        return self._log_mel(x)

    def _log_mel(self, x):
        spectrum = stft(x, n_fft=N_FFT, hop_length=HOP_LENGTH, window=self.window)
        power = mx.square(mx.abs(spectrum[:-1]))
        # A matrix-vector product per frame preserves FP32 precision on M5.
        mel = (self.filters @ power[..., None]).squeeze(-1)
        log = mx.log10(mx.maximum(mel, 1e-10))
        return (mx.maximum(log, log.max() - 8) + 4) / 4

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
