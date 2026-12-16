# SPDX-License-Identifier: Apache-2.0
"""Single flight of KV loads through the scheduler-side connector API.

Two requests branch from one context whose KV is in LMCache and not on the
GPU. Only the first may load it; the second must not look up or load while
that load is in flight, and must never be left waiting when the load goes
away or stalls.
"""

# Standard
from collections.abc import Callable, Iterator
from functools import partial
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock

# Third Party
import pytest

pytest.importorskip("vllm", reason="MP connector imports vLLM at module top")

# Third Party
from vllm.config import KVTransferConfig, VllmConfig  # noqa: E402
from vllm.distributed.kv_transfer.kv_connector.v1.base import (  # noqa: E402
    KVConnectorRole,
)
from vllm.v1.outputs import KVConnectorOutput  # noqa: E402
from vllm.v1.request import Request, RequestStatus  # noqa: E402

# First Party
from lmcache.integration.vllm import lmcache_mp_connector as connector_mod  # noqa: E402
from lmcache.integration.vllm.lmcache_mp_connector import (  # noqa: E402
    LMCacheMPConnector,
)
from lmcache.integration.vllm.single_flight import InflightLoads  # noqa: E402

BLOCK = 4
CONTEXT_BLOCKS = 4  # the shared context: 16 tokens
CONTEXT = CONTEXT_BLOCKS * BLOCK

MakeConnector = Callable[..., LMCacheMPConnector]


def _request(request_id: str, branch: int) -> Request:
    """A prompt of the shared context plus one block of its own."""
    hashes = [b"ctx%d" % i for i in range(CONTEXT_BLOCKS)] + [b"own%d" % branch]
    tokens = list(range(CONTEXT)) + [1000 + branch] * BLOCK
    return cast(
        Request,
        SimpleNamespace(
            request_id=request_id,
            cache_salt="",
            lora_request=None,
            all_token_ids=tokens,
            num_prompt_tokens=len(tokens),
            block_hashes=hashes,
            status=RequestStatus.WAITING,
            priority=0,
            arrival_time=1.0,
            resumable=False,
            num_computed_tokens=0,
            kv_transfer_params=None,
        ),
    )


def _empty_schedule() -> Any:
    return SimpleNamespace(
        scheduled_new_reqs=[],
        scheduled_cached_reqs=SimpleNamespace(
            req_ids=[], new_block_ids=[], resumed_req_ids=set(), num_computed_tokens=[]
        ),
        num_scheduled_tokens={},
        total_num_scheduled_tokens=0,
    )


class Clock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def adapter(monkeypatch: pytest.MonkeyPatch, clock: Clock) -> MagicMock:
    """Scheduler adapter stub: LMCache holds the whole shared context."""
    adapter = MagicMock(lmcache_tokens_per_chunk=BLOCK)
    adapter.check_lookup_result.return_value = CONTEXT
    adapter.report_request_snapshot.return_value = True
    monkeypatch.setattr(
        connector_mod, "LMCacheMPSchedulerAdapter", lambda **kw: adapter
    )
    monkeypatch.setattr(connector_mod, "print_banner_once", MagicMock())
    monkeypatch.setattr(connector_mod, "vllm_layout_hints", lambda config: {})
    # The test prompts are far shorter than a load worth waiting for.
    monkeypatch.setattr(
        connector_mod,
        "InflightLoads",
        partial(InflightLoads, min_tokens=BLOCK, clock=clock),
    )
    return adapter


def _connector(extra: dict[str, Any]) -> LMCacheMPConnector:
    config = cast(
        VllmConfig,
        SimpleNamespace(
            model_config=SimpleNamespace(model="test-model", use_mla=False),
            parallel_config=SimpleNamespace(
                world_size=1, rank=0, tensor_parallel_size=1, pipeline_parallel_size=1
            ),
            cache_config=SimpleNamespace(block_size=BLOCK, enable_prefix_caching=True),
            scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=True),
            kv_transfer_config=KVTransferConfig(
                kv_connector="LMCacheMPConnector",
                kv_role="kv_both",
                kv_connector_extra_config=extra,
            ),
        ),
    )
    return LMCacheMPConnector(config, KVConnectorRole.SCHEDULER)


@pytest.fixture
def make_connector(adapter: MagicMock) -> Iterator[MakeConnector]:
    made: list[LMCacheMPConnector] = []

    def make(**extra: Any) -> LMCacheMPConnector:
        made.append(_connector({k.replace("__", "."): v for k, v in extra.items()}))
        return made[-1]

    yield make
    for connector in made:
        connector.shutdown()


def _start_load(connector: LMCacheMPConnector, request: Request) -> None:
    """Drive `request` to the point where vLLM waits for its KV load."""
    assert connector.get_num_new_matched_tokens(request, 0) == (CONTEXT, True)
    blocks = MagicMock(get_block_ids=lambda: (list(range(CONTEXT_BLOCKS)),))
    connector.update_state_after_alloc(request, blocks, CONTEXT)


def _lookups(adapter: MagicMock) -> list[str]:
    return [call.args[0] for call in adapter.maybe_submit_lookup_request.call_args_list]


def test_follower_neither_looks_up_nor_loads_until_the_load_is_published(
    make_connector: MakeConnector, adapter: MagicMock
) -> None:
    connector = make_connector()
    leader, follower = _request("leader", 0), _request("follower", 1)
    _start_load(connector, leader)

    # In flight: "ask again later", not "waiting for remote KV".
    assert connector.get_num_new_matched_tokens(follower, 0) == (None, False)
    connector.build_connector_meta(_empty_schedule())
    assert connector.get_num_new_matched_tokens(follower, 0) == (None, False)
    assert _lookups(adapter) == ["leader"]

    # Landed, but vLLM publishes the blocks only when it reaches the leader
    # in its next pass; a follower examined first must still wait.
    connector.update_connector_output(KVConnectorOutput(finished_recving={"leader"}))
    assert connector.get_num_new_matched_tokens(follower, 0) == (None, False)
    connector.build_connector_meta(_empty_schedule())

    # Published: vLLM now reports the context as a local hit.
    assert connector.get_num_new_matched_tokens(follower, CONTEXT) == (0, False)
    assert _lookups(adapter) == ["leader", "follower"]


def test_request_with_another_prefix_is_not_held(
    make_connector: MakeConnector, adapter: MagicMock
) -> None:
    connector = make_connector()
    _start_load(connector, _request("leader", 0))
    other = _request("other", 2)
    other.block_hashes = [b"x%d" % i for i in range(CONTEXT_BLOCKS + 1)]
    adapter.check_lookup_result.return_value = 0
    assert connector.get_num_new_matched_tokens(other, 0) == (0, False)


def test_follower_is_released_when_the_loading_request_goes_away(
    make_connector: MakeConnector, adapter: MagicMock
) -> None:
    connector = make_connector()
    leader, follower = _request("leader", 0), _request("follower", 1)
    _start_load(connector, leader)
    assert connector.get_num_new_matched_tokens(follower, 0) == (None, False)

    # Cancelled or aborted while loading: nothing will be published.
    connector.request_finished(leader, [])

    assert connector.get_num_new_matched_tokens(follower, 0) == (CONTEXT, True)
    assert _lookups(adapter) == ["leader", "follower"]


def test_follower_is_released_when_the_load_fails(
    make_connector: MakeConnector, adapter: MagicMock
) -> None:
    connector = make_connector()
    leader, follower = _request("leader", 0), _request("follower", 1)
    _start_load(connector, leader)
    assert connector.get_num_new_matched_tokens(follower, 0) == (None, False)

    # A failed load is reported as finished, with its blocks invalid; vLLM
    # publishes nothing and the pass ends.
    connector.update_connector_output(KVConnectorOutput(finished_recving={"leader"}))
    connector.build_connector_meta(_empty_schedule())

    assert connector.get_num_new_matched_tokens(follower, 0) == (CONTEXT, True)


def test_follower_stops_waiting_for_a_stalled_load(
    make_connector: MakeConnector, adapter: MagicMock, clock: Clock
) -> None:
    connector = make_connector()
    leader, follower = _request("leader", 0), _request("follower", 1)
    _start_load(connector, leader)
    assert connector.get_num_new_matched_tokens(follower, 0) == (None, False)
    clock.now += 3600.0
    assert connector.get_num_new_matched_tokens(follower, 0) == (CONTEXT, True)


def test_switched_off_every_request_loads_its_own_copy(
    make_connector: MakeConnector, adapter: MagicMock
) -> None:
    connector = make_connector(lmcache__mp__single_flight=False)
    leader, follower = _request("leader", 0), _request("follower", 1)
    _start_load(connector, leader)
    assert connector.get_num_new_matched_tokens(follower, 0) == (CONTEXT, True)


def test_single_flight_option_must_be_a_boolean(make_connector: MakeConnector) -> None:
    with pytest.raises(ValueError, match="lmcache.mp.single_flight"):
        make_connector(lmcache__mp__single_flight="yes")
