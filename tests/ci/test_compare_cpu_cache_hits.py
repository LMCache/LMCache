# SPDX-License-Identifier: Apache-2.0
"""Contract tests for the CPU E2E native-versus-LMCache hit comparison.

Run without loading the torch-dependent tests/conftest.py:
    uv run --no-sync --python 3.12 python -m pytest -q \
        --confcutdir=tests/ci tests/ci/test_compare_cpu_cache_hits.py
"""

# Standard
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import importlib.util
import sys

# Third Party
import pytest

SCRIPT = (
    Path(__file__).resolve().parents[2] / ".github/scripts/compare_cpu_cache_hits.py"
)
SPEC = importlib.util.spec_from_file_location("compare_cpu_cache_hits", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
compare = importlib.util.module_from_spec(SPEC)
# Dataclass annotation resolution needs the module registered while it runs.
sys.modules[SPEC.name] = compare
SPEC.loader.exec_module(compare)

# Shaped like the Buildkite #7189 run: 498 prompt tokens, three 128-token chunks.
COLD = compare.Result(
    prompt_tokens=498,
    token_ids=[50118, 50118, 2],
    logprobs=[-0.5, -1.0, -2.0],
    top_logprobs=[
        {"token_id:50118": -0.5, "token_id:133": -0.75},
        {"token_id:50118": -1.0, "token_id:133": -1.25},
        {"token_id:2": -2.0, "token_id:4": -2.5},
    ],
    native_hit_tokens=0,
    lmcache_hit_tokens=0,
)
NATIVE = replace(
    COLD,
    token_ids=[50118, 133, 2],
    logprobs=[-0.5, -1.25, -2.0],
    top_logprobs=[
        COLD.top_logprobs[0],
        {"token_id:133": -1.25, "token_id:50118": -1.5},
        COLD.top_logprobs[2],
    ],
    native_hit_tokens=384,
)
LMCACHE = replace(NATIVE, native_hit_tokens=0, lmcache_hit_tokens=384)
HIT_COUNTS = (
    "native path: native hit=384, LMCache hit=0; "
    "LMCache path: native hit=0, LMCache hit=384"
)


def test_replays_the_exact_buildkite_7189_prompt() -> None:
    """The prompt is byte-identical to the one in vllm-project/vllm#71327."""
    assert (
        sha256(compare.BUILDKITE_7189_PROMPT.encode()).hexdigest()
        == "34e8f4cad254221c11380aa252efc5a8731127e768fe7615967122251a62e87d"
    )


def test_equal_hits_pass_although_the_cold_output_differs() -> None:
    """The cold output is never the reference."""
    assert COLD.token_ids != NATIVE.token_ids
    compare.verify_results(COLD, NATIVE, LMCACHE, 128)


def test_candidate_order_is_irrelevant() -> None:
    """Candidates are compared by token, not by their order in the response."""
    reordered = [dict(reversed(top.items())) for top in LMCACHE.top_logprobs]
    compare.verify_results(COLD, NATIVE, replace(LMCACHE, top_logprobs=reordered), 128)


@pytest.mark.parametrize(
    "cold,native,lmcache,message",
    [
        (
            replace(COLD, native_hit_tokens=384),
            NATIVE,
            LMCACHE,
            "Initial request was not cold: native hit=384, LMCache hit=0",
        ),
        (
            replace(COLD, lmcache_hit_tokens=384),
            NATIVE,
            LMCACHE,
            "Initial request was not cold: native hit=0, LMCache hit=384",
        ),
        (
            COLD,
            replace(NATIVE, native_hit_tokens=256),
            LMCACHE,
            "Native prefix cache must reuse exactly 384 tokens alone",
        ),
        (
            COLD,
            replace(NATIVE, lmcache_hit_tokens=128),
            LMCACHE,
            "Native prefix cache must reuse exactly 384 tokens alone",
        ),
        (
            COLD,
            NATIVE,
            replace(LMCACHE, lmcache_hit_tokens=256),
            "LMCache must reuse exactly 384 tokens alone",
        ),
        (
            COLD,
            NATIVE,
            replace(LMCACHE, native_hit_tokens=384, lmcache_hit_tokens=0),
            "LMCache must reuse exactly 384 tokens alone",
        ),
    ],
    ids=[
        "cold-hit-native-cache",
        "cold-hit-lmcache",
        "native-short-prefix",
        "native-also-used-lmcache",
        "lmcache-short-prefix",
        "lmcache-served-by-native-cache",
    ],
)
def test_each_request_must_take_its_intended_cache_path(
    cold: object, native: object, lmcache: object, message: str
) -> None:
    """Equal outputs do not excuse a wrong cache path or prefix length."""
    with pytest.raises(ValueError, match=message):
        compare.verify_results(cold, native, lmcache, 128)


def test_prompt_without_a_reusable_chunk_is_rejected() -> None:
    """The final prompt token is always computed, so 128 tokens reuse nothing."""
    results = [
        replace(result, prompt_tokens=128, native_hit_tokens=0, lmcache_hit_tokens=0)
        for result in (COLD, NATIVE, LMCACHE)
    ]
    with pytest.raises(ValueError, match="no 128-token chunk to reuse"):
        compare.verify_results(*results, 128)


@pytest.mark.parametrize(
    "lmcache,message",
    [
        (
            # The Buildkite #7189 symptom: the second greedy token changed.
            replace(LMCACHE, token_ids=[50118, 50118, 2]),
            "Token IDs differ at output position 1: native 133, LMCache 50118",
        ),
        (
            replace(LMCACHE, logprobs=[-0.5, -1.25, -2.0000001]),
            r"Selected-token logprobs differ at output position 2: "
            r"native -2\.0, LMCache -2\.0000001",
        ),
        (
            replace(
                LMCACHE,
                top_logprobs=[
                    {"token_id:50118": -0.5, "token_id:7": -0.75},
                    *LMCACHE.top_logprobs[1:],
                ],
            ),
            "Top-k candidate logprobs differ at output position 0",
        ),
        (
            # The earliest position wins, whichever field differs there.
            replace(
                LMCACHE,
                token_ids=[50118, 50118, 2],
                logprobs=[-0.5000001, -1.25, -2.0],
            ),
            r"Selected-token logprobs differ at output position 0: "
            r"native -0\.5, LMCache -0\.5000001",
        ),
    ],
    ids=["token-id", "selected-logprob", "candidate-token", "earlier-other-field"],
)
def test_mismatch_reports_first_position_and_both_hit_counts(
    lmcache: object, message: str
) -> None:
    """A failure is diagnosable from the message alone."""
    with pytest.raises(ValueError, match=message) as error:
        compare.verify_results(COLD, NATIVE, lmcache, 128)
    assert HIT_COUNTS in str(error.value)
