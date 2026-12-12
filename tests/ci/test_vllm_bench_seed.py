# SPDX-License-Identifier: Apache-2.0
"""CPU-only regression coverage for the vllm_bench benchmark seed.

The vllm_bench throughput comparison was flaky: its random seed came from the
wall clock (seconds since epoch), which changes every second and made the
baseline-vs-LMCache comparison non-reproducible across CI retries. The fix
defaults the seed to a fixed value (42) while still allowing an explicit
RANDOM_SEED override for local debugging.

Run without loading the torch-dependent tests/conftest.py:
    uv run --no-sync --python 3.12 python -m pytest -q \
        --confcutdir=tests/ci tests/ci/test_vllm_bench_seed.py
"""

# Standard
from pathlib import Path

# Third Party
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
BENCH_SCRIPT = (
    REPO_ROOT
    / ".buildkite/k3_tests/multiprocess/scripts/workloads/vllm/vllm-bench.sh"
)
ALT_SCRIPT = (
    REPO_ROOT / ".buildkite/scripts/multiprocessing-test/run-vllm-bench.sh"
)
FIXED_SEED = "42"


def _seed_assignment_line(script_text: str) -> str:
    """Return the RANDOM_SEED assignment line, or empty string if absent."""
    for line in script_text.splitlines():
        if line.startswith("RANDOM_SEED="):
            return line
    return ""


class TestVLLMBenchSeedReproducibility:
    """The benchmark seed must be fixed, dated-free, overridable and shared."""

    def test_default_seed_is_the_fixed_value(self) -> None:
        """The default seed is the fixed value 42, not a wall-clock value."""
        seed_line = _seed_assignment_line(
            BENCH_SCRIPT.read_text(encoding="utf-8")
        )
        assert FIXED_SEED in seed_line, seed_line

    def test_seed_is_not_derived_from_the_wall_clock(self) -> None:
        """Neither benchmark script draws its seed from the current time."""
        for script in (BENCH_SCRIPT, ALT_SCRIPT):
            seed_line = _seed_assignment_line(
                script.read_text(encoding="utf-8")
            )
            assert "date" not in seed_line, f"{script}: {seed_line}"

    def test_seed_remains_overridable(self) -> None:
        """A set RANDOM_SEED still wins, so debuggability is preserved."""
        seed_line = _seed_assignment_line(
            BENCH_SCRIPT.read_text(encoding="utf-8")
        )
        assert ":-" in seed_line, seed_line

    def test_both_scripts_use_the_same_seed(self) -> None:
        """Every benchmark invocation path uses the identical default."""
        primary = _seed_assignment_line(BENCH_SCRIPT.read_text(encoding="utf-8"))
        alternate = _seed_assignment_line(
            ALT_SCRIPT.read_text(encoding="utf-8")
        )
        assert primary == alternate, (primary, alternate)

    def test_seed_default_is_documented(self) -> None:
        """The fixed seed carries a comment explaining why it is fixed."""
        lines = BENCH_SCRIPT.read_text(encoding="utf-8").splitlines()
        for index, line in enumerate(lines):
            if line.startswith("RANDOM_SEED="):
                context = lines[max(0, index - 3):index]
                assert any("reproducib" in c.lower() for c in context), context
                break
        else:
            pytest.fail("RANDOM_SEED assignment not found")
