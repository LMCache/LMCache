# SPDX-License-Identifier: Apache-2.0
# Standard
from pathlib import Path
from types import SimpleNamespace
import importlib.util

# Third Party
import pytest


def test_context_length_scales_with_tokens_per_repetition(monkeypatch):
    pytest.importorskip("matplotlib")
    monkeypatch.setattr("openai.OpenAI", lambda **kwargs: None)
    script = (
        Path(__file__).resolve().parents[3]
        / "benchmarks/ttft-estimator/ttft-estimator.py"
    )
    spec = importlib.util.spec_from_file_location("ttft_estimator", script)
    assert spec is not None and spec.loader is not None
    estimator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(estimator)

    # This tokenizer merges each pair of "hi" repetitions into one token.
    estimator.tokenizer = SimpleNamespace(encode=lambda text: range(len(text) // 4))
    estimator.args = SimpleNamespace(context_lengths="1000")
    prompts = []

    def measure(prompt):
        prompts.append(prompt)
        return 0.1

    monkeypatch.setattr(estimator, "query_and_measure_ttft", measure)
    monkeypatch.setattr(estimator, "draw_quadratic_interpolation", lambda: None)
    estimator.set_hi_multiplier()
    estimator.main()

    # Ignore the index used to break prefix caching.
    assert len(estimator.tokenizer.encode(prompts[-1][1:])) == 1000
