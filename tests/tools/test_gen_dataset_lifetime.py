# SPDX-License-Identifier: Apache-2.0
"""Regression coverage for the cache simulator's dataset generator."""

# Standard
from pathlib import Path
import gc
import json
import weakref

# Third Party
import pytest

# First Party
from lmcache.tools.cache_simulator import gen_bench_dataset as dataset


def test_release_tokens_after_last_use(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Retain shared chunks across requests, but drop finished ones."""

    class Tokens(list):
        pass

    class Tokenizer:
        def decode(self, ids, **kwargs):
            return "".join(str(token) for token in ids)

    calls = []
    refs: dict[str, weakref.ReferenceType[Tokens]] = {}

    def generate(key, size, vocab):
        if key == "3":
            gc.collect()
            assert refs["1"]() is None
            assert refs["2"]() is not None
        if key == "4":
            gc.collect()
            assert refs["2"]() is None
        result = Tokens([int(key)] * size)
        refs[key] = weakref.ref(result)
        calls.append(key)
        return result

    monkeypatch.setattr(dataset, "build_safe_vocab", lambda _: list(range(10)))
    monkeypatch.setattr(dataset, "hash_to_tokens", generate)
    events = [
        {"chunk_hashes": keys, "chunk_size": 2, "seq_len": len(keys) * 2}
        for keys in (["1", "2"], ["3"], ["2", "2"], ["4"])
    ]
    path = tmp_path / "dataset.jsonl"
    assert dataset.gen_bench_dataset(events, Tokenizer(), 8, path) == 4
    assert calls == ["1", "2", "3", "4"]
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert [row["prompt"] for row in rows] == ["1122", "33", "2222", "44"]
