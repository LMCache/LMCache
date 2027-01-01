# SPDX-License-Identifier: Apache-2.0
# Standard
from pathlib import Path
import runpy

# Third Party
import pytest


@pytest.fixture(scope="module")
def benchmark():
    pytest.importorskip("pandas")
    script = (
        Path(__file__).resolve().parents[3] / "benchmarks/long_doc_qa/long_doc_qa.py"
    )
    return runpy.run_path(str(script))


@pytest.mark.parametrize("ratio", ["0:0", "-1:2", "2:-1", "1:2:3", "bad"])
def test_invalid_hit_miss_ratio_rejected_before_warmup(benchmark, ratio):
    args = benchmark["create_argument_parser"]().parse_args(
        [f"--hit-miss-ratio={ratio}"]
    )
    with pytest.raises(ValueError, match="--hit-miss-ratio"):
        benchmark["validate_args"](args)


@pytest.mark.parametrize("ratio", ["0:1", "1:0", "3:1"])
def test_valid_hit_miss_ratio(benchmark, ratio):
    args = benchmark["create_argument_parser"]().parse_args(
        [f"--hit-miss-ratio={ratio}"]
    )
    benchmark["validate_args"](args)
