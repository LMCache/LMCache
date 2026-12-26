# SPDX-License-Identifier: Apache-2.0

# Standard
from pathlib import Path
from types import ModuleType
import json
import runpy
import sys

# Third Party
import pytest


@pytest.mark.parametrize(
    ("invalid_rows", "fraction", "expected_rows"),
    [(0, 1.0, 4), (1, 0.5, 2)],
)
def test_preprocessing_samples_valid_conversations(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    invalid_rows: int,
    fraction: float,
    expected_rows: int,
) -> None:
    """Sample the requested fraction of valid input conversations."""
    valid_row = {
        "conversations": [
            {"from": "human", "value": "hello"},
            {"from": "gpt", "value": "hi"},
        ]
    }
    trace = tmp_path / "trace.json"
    trace.write_text(
        json.dumps([valid_row] * 4 + [{"conversations": []}] * invalid_rows),
        encoding="utf-8",
    )

    class AutoTokenizer:
        @classmethod
        def from_pretrained(cls, model: str) -> "AutoTokenizer":
            return cls()

        def tokenize(self, text: str) -> list[str]:
            return text.split()

    transformers = ModuleType("transformers")
    monkeypatch.setattr(transformers, "AutoTokenizer", AutoTokenizer, raising=False)
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    monkeypatch.setattr(
        sys,
        "argv",
        ["data_preprocessing.py", "--trace", str(trace), "--parse", str(fraction)],
    )
    monkeypatch.chdir(tmp_path)

    script = (
        Path(__file__).resolve().parents[2]
        / "benchmarks/multi_round_qa/data_preprocessing.py"
    )
    runpy.run_path(str(script), run_name="__main__")

    output = json.loads((tmp_path / "ShareGPT.json").read_text(encoding="utf-8"))
    assert len(output) == expected_rows
    assert f"Excluded number of IDs: {invalid_rows}" in capsys.readouterr().out
