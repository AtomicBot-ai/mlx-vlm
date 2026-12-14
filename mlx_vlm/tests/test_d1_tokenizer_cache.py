"""D1 prompt caches must not own the tokenizer or mix vocabularies."""

import gc
import weakref

from mlx_vlm.models.d1_lfm3_vl import prompt
from mlx_vlm.models.d1_lfm3_vl.grid import Grid


class Tokenizer:
    __slots__ = ("base", "calls")

    def __init__(self, base):
        self.base = base
        self.calls = 0

    @property
    def all_special_tokens(self):
        return [f"<{self.base}>"]

    def encode(self, text, add_special_tokens=False):
        self.calls += 1
        return [self.base + ord(text.strip())]


class EqualTokenizer(Tokenizer):
    # Equal and unhashable, but the vocabulary is specific to each instance.
    def __eq__(self, other):
        return isinstance(other, EqualTokenizer)


def exercise(tok):
    base = tok.base
    assert prompt.aliases(tok, ["A"]) == [("A", base + ord("A"))]
    assert prompt.plain(tok, f"<{base}>") == f"<{prompt.BREAK}{base}>"
    grid = Grid(0, 1, 2)
    ids = (base + ord("0"), base + ord("1"))
    assert prompt.number_ids(tok, grid) == ((ids[0],), (ids[1],))
    assert prompt.readout_table(tok, prompt.Number("", grid, 1))[0] == ids


def test_repeated_loads_release_tokenizers_and_keep_live_cache_hits():
    active = EqualTokenizer(100)
    exercise(active)
    calls = active.calls
    retired = []
    for base in range(200, 220):
        tok = EqualTokenizer(base)
        exercise(tok)
        retired.append(weakref.ref(tok))
        del tok
    gc.collect()
    exercise(active)
    assert active.calls == calls
    assert all(ref() is None for ref in retired)


def test_reused_tokenizer_id_cannot_return_a_retired_vocabulary(monkeypatch):
    monkeypatch.setattr(prompt, "id", lambda _: 123, raising=False)
    old = EqualTokenizer(10)
    exercise(old)
    del old
    gc.collect()
    exercise(EqualTokenizer(20))


def test_tokenizer_without_weakref_support():
    exercise(Tokenizer(30))
