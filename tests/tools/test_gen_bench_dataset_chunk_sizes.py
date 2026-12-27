# SPDX-License-Identifier: Apache-2.0
"""Checks for synthetic lookup-log prompts."""

# Standard
from pathlib import Path
import json

# Third Party
import pytest

# First Party
from lmcache.tools.cache_simulator.gen_bench_dataset import gen_bench_dataset


class WordTokenizer:
    vocab_size = 16

    def decode(self, ids, **kwargs):
        return "".join(" " + chr(97 + i) for i in ids)

    def encode(self, text, **kwargs):
        return [ord(w) - 97 for w in text.split()]


@pytest.mark.parametrize("sizes", [(2, 4, 2), (4, 2, 4)])
def test_repeated_hash_with_different_chunk_sizes(tmp_path: Path, sizes):
    tokenizer = WordTokenizer()
    events = [
        {"chunk_hashes": ["0xaa"], "chunk_size": size, "seq_len": size + 1}
        for size in sizes
    ]
    output = tmp_path / "bench.jsonl"
    gen_bench_dataset(events, tokenizer, 8, output)
    prompts = [
        tokenizer.encode(json.loads(line)["prompt"])
        for line in output.read_text().splitlines()
    ]
    assert [len(p) for p in prompts] == [size + 1 for size in sizes]
    assert prompts[0][:-1] == prompts[2][:-1]
