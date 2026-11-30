import mlx.core as mx

from ..cache import ArraysCache, KVCache
from .decision import Question
from .processing import CHUNK_SAMPLES, SAMPLE_RATE, as_float32


class JevStreamingSession:
    """One question and one continuous mono 16 kHz stream, with session-local decoder state."""

    def __init__(self, model, processor, name, question, *, audio_role="input"):
        self.model = model
        self.processor = processor
        self.name = name
        self.question = Question.prepare(name, question, model.config, streaming=True)
        if audio_role not in ("input", "reference", "comparison"):
            raise ValueError("Invalid audio role")
        prefix = processor.prefix(
            name, self.question.prompt(streaming=True), [audio_role]
        )
        self.prefix = prefix + [processor.audio_start]
        self.cache = [
            ArraysCache(size=2) if layer.is_linear else KVCache()
            for layer in model.language_model.layers
        ]
        self.chunks = 0
        self.buffer = mx.zeros((0,), dtype=mx.float32)
        self.closed = False

    def _advance(self, samples, padding=0):
        chunks = samples.reshape(-1, CHUNK_SAMPLES)
        count = len(chunks)
        if len(self.prefix) + 2 * (self.chunks + count) > self.processor.max_length:
            raise ValueError("Streaming input exceeds the configured context length")
        # The packet was checked for finite samples before chunking.
        speech = [self.processor._log_mel(chunk) for chunk in chunks]
        acoustic = self.model.encode_audio(speech)
        if any(x.shape[0] != 1 for x in acoustic):
            raise ValueError("Jev streaming requires one audio token per 160 ms")
        prefix = [] if self.chunks else self.prefix
        offset = len(self.prefix) + 2 * self.chunks if self.chunks else 0
        starts = list(range(len(prefix), len(prefix) + 2 * count, 2))
        ids = mx.array([prefix + [0, self.processor.decide_streaming] * count])
        positions = [start + 1 for start in starts]
        try:
            output = self.model._decide(
                ids, acoustic, starts, positions, cache=self.cache, offset=offset
            )
            probabilities = self.question.probabilities(output)[0].tolist()
        except Exception:
            # A decoder failure may have advanced only a subset of the layers.
            self.closed = True
            raise
        steps = []
        for i, prob in enumerate(probabilities, self.chunks + 1):
            end = i * CHUNK_SAMPLES
            if i == self.chunks + count:
                end -= padding
            step = {
                "step": i,
                "end_sample": end,
                "time_seconds": end / SAMPLE_RATE,
                "response": {
                    "model": self.model.config.release_model_name,
                    "answers": {self.name: self.question.answer(prob)},
                },
            }
            if self.question.kind == "score":
                step["score_level"] = prob.index(max(prob))
            steps.append(step)
        if padding:
            steps[-1]["padded_samples"] = padding
        self.chunks += count
        return steps

    def push(self, samples):
        if self.closed:
            raise ValueError("Streaming session is closed")
        samples = as_float32(samples)
        if samples.ndim != 1:
            raise ValueError("push expects finite mono 16 kHz samples")
        pending = mx.concatenate([self.buffer, samples])
        end = len(pending) // CHUNK_SAMPLES * CHUNK_SAMPLES
        tail = mx.asarray(pending[end:], copy=True)
        finite = mx.isfinite(samples).all()
        mx.eval(finite, tail)
        if not finite.item():
            raise ValueError("push expects finite mono 16 kHz samples")
        steps = self._advance(pending[:end]) if end else []
        self.buffer = tail
        return steps

    def finish(self, *, pad_final_chunk=False):
        if self.closed:
            raise ValueError("Streaming session is closed")
        if not isinstance(pad_final_chunk, bool):
            raise ValueError("pad_final_chunk must be a boolean")
        steps = []
        if len(self.buffer):
            if not pad_final_chunk:
                raise ValueError("Partial 160 ms chunk requires pad_final_chunk=True")
            padding = CHUNK_SAMPLES - len(self.buffer)
            steps = self._advance(mx.pad(self.buffer, (0, padding)), padding)
        self.closed = True
        self.cache = []
        return steps


def predict_stream(model, processor, name, question, role, wave, pad_final_chunk):
    if wave.ndim != 1 or not len(wave) or not mx.isfinite(wave).all().item():
        raise ValueError("Expected nonempty finite mono audio")
    padding = -len(wave) % CHUNK_SAMPLES
    if padding and not pad_final_chunk:
        raise ValueError("Partial 160 ms chunk requires pad_final_chunk=True")
    session = JevStreamingSession(model, processor, name, question, audio_role=role)
    steps = session._advance(mx.pad(wave, (0, padding)), padding)
    return {
        "streaming": True,
        "sample_rate": SAMPLE_RATE,
        "chunk_samples": CHUNK_SAMPLES,
        "audio_samples": len(wave),
        "padded_samples": padding,
        "steps": steps,
    }
