# SPDX-License-Identifier: Apache-2.0
"""Tests for the coordinator eviction controller."""

# Standard
from collections.abc import Callable
from dataclasses import replace
import asyncio
import time

# Third Party
import httpx
import pytest

# First Party
from lmcache.v1.distributed.api import ObjectKey, Tier
from lmcache.v1.distributed.quota_manager import QuotaManager
from lmcache.v1.mp_coordinator.api import (
    UNKNOWN_TOKEN_OFFSET,
    CacheEventBatch,
    CacheEventEntry,
    CacheEventType,
)
from lmcache.v1.mp_coordinator.background_loops import BackgroundLoops
from lmcache.v1.mp_coordinator.config import MPCoordinatorConfig
from lmcache.v1.mp_coordinator.controllers import build_controllers
from lmcache.v1.mp_coordinator.controllers.base import ControllerRuntime
from lmcache.v1.mp_coordinator.controllers.eviction_controller import (
    FleetEvictionController,
    PinnedKey,
)
from lmcache.v1.mp_coordinator.views import build_views
from lmcache.v1.mp_coordinator.views.instance_registry import (
    InstanceRegistry,
    MPInstance,
)
from lmcache.v1.mp_coordinator.views.usage_manager import CacheUsageManager


def _make_key(salt: str, model: str = "m", rank: int = 0, h: str = "aa") -> ObjectKey:
    return ObjectKey(
        chunk_hash=bytes.fromhex(h),
        model_name=model,
        kv_rank=rank,
        cache_salt=salt,
    )


def _setup(
    eviction_ratio: float = 0.5,
    trigger_watermark: float = 1.0,
    default_limit_bytes: int | None = 0,
    check_interval: float = 0.0,
    instances: tuple[MPInstance, ...] = (),
) -> tuple[FleetEvictionController, QuotaManager, CacheUsageManager]:
    """Build the controller plus the quota registry it owns and the
    usage view it reads.

    ``default_limit_bytes=0`` (the helper default) arms strict allowlist
    enforcement — the steady state a quota controller configures via
    ``PUT /quota/config`` after re-syncing quotas — so most tests exercise
    armed behavior. Pass ``default_limit_bytes=None`` to exercise the
    exempt boot state instead.
    """
    usage = CacheUsageManager()
    ctrl = FleetEvictionController(
        usage_manager=usage,
        registry=_make_registry(*instances),
        eviction_ratio=eviction_ratio,
        trigger_watermark=trigger_watermark,
        check_interval=check_interval,
    )
    ctrl.quota.set_default_limit_bytes(default_limit_bytes)
    return ctrl, ctrl.quota, usage


def _l2_batch(
    event_type: CacheEventType, key: ObjectKey, size: int = 0
) -> CacheEventBatch:
    return CacheEventBatch(
        instance_id="node-a",
        incarnation=1,
        seq=1,
        event_type=event_type,
        tier=Tier.L2,
        backend="fs",
        entries=[CacheEventEntry(key=key.to_encoded_object_key(), size_bytes=size)],
    )


def _prompt_batch(
    event_type: CacheEventType,
    keys: list[ObjectKey],
    size: int = 0,
    offsets: list[int] | None = None,
    parents: list[ObjectKey | None] | None = None,
) -> CacheEventBatch:
    """One batch carrying chunks in emission order, with ``offsets`` as
    their token offsets and ``parents`` as their parent chunks when given."""
    return CacheEventBatch(
        instance_id="node-a",
        incarnation=1,
        seq=1,
        event_type=event_type,
        tier=Tier.L2,
        backend="fs",
        entries=[
            CacheEventEntry(
                key=k.to_encoded_object_key(),
                size_bytes=size,
                token_offset=offset,
                parent_hash_hex=parent.chunk_hash.hex() if parent else "",
            )
            for k, offset, parent in zip(
                keys,
                offsets or [UNKNOWN_TOKEN_OFFSET] * len(keys),
                parents or [None] * len(keys),
                strict=True,
            )
        ],
    )


def _broadcast(
    ctrl: FleetEvictionController, usage: CacheUsageManager, batch: CacheEventBatch
) -> None:
    """Helper: hand one batch to both consumers in the order the
    broadcaster does — usage first, so the controller's size reads see it."""
    usage.consume(batch)
    ctrl.consume(batch)


def _store(
    ctrl: FleetEvictionController,
    usage: CacheUsageManager,
    key: ObjectKey,
    size: int,
) -> None:
    """Helper: feed one store event to both consumers."""
    _broadcast(ctrl, usage, _l2_batch(CacheEventType.STORE, key, size))


def _remove(
    ctrl: FleetEvictionController, usage: CacheUsageManager, key: ObjectKey
) -> None:
    """Helper: feed one delete event to both consumers."""
    _broadcast(ctrl, usage, _l2_batch(CacheEventType.DELETE, key))


def test_on_store_tracks_key():
    ctrl, _, kd = _setup(eviction_ratio=1.0)
    k = _make_key("a")
    _store(ctrl, kd, k, 100)
    result = ctrl.compute_eviction_plan()
    assert result["a"] == [k]


def test_on_lookup_touches_key():
    ctrl, _, kd = _setup(eviction_ratio=1.0)
    k1 = _make_key("a", h="01")
    k2 = _make_key("a", h="02")
    _store(ctrl, kd, k1, 100)
    _store(ctrl, kd, k2, 100)
    ctrl.on_lookup([k1])
    result = ctrl.compute_eviction_plan()
    assert result["a"][0] == k2


def test_on_lookup_unknown_key_is_noop():
    ctrl, _, kd = _setup(eviction_ratio=1.0)
    k = _make_key("a")
    ctrl.on_lookup([k])
    # Lookup without prior store ⇒ key never tracked. Add an
    # unrelated key so the salt has some usage, but the unknown key
    # mustn't show up in the plan.
    other = _make_key("a", h="ff")
    _store(ctrl, kd, other, 100)
    result = ctrl.compute_eviction_plan()
    assert k not in result.get("a", [])


def test_on_remove():
    ctrl, _, kd = _setup(eviction_ratio=1.0)
    k1 = _make_key("a", h="01")
    k2 = _make_key("a", h="02")
    _store(ctrl, kd, k1, 100)
    _store(ctrl, kd, k2, 200)
    _remove(ctrl, kd, k1)
    # _remove drops k1 from both the LRU and the directory's ledger.
    assert kd.get_key_bytes(Tier.L2, k1) == 0
    assert kd.get_key_bytes(Tier.L2, k2) > 0
    result = ctrl.compute_eviction_plan()
    assert result["a"] == [k2]


def test_on_remove_subtracts_bytes_from_usage():
    ctrl, _, kd = _setup(eviction_ratio=1.0)
    k1 = _make_key("a", h="01")
    k2 = _make_key("a", h="02")
    _store(ctrl, kd, k1, 100)
    _store(ctrl, kd, k2, 200)
    assert kd.get_salt_bytes(Tier.L2, "a") == 300
    _remove(ctrl, kd, k1)
    # Bucket loses exactly k1's bytes.
    assert kd.get_salt_bytes(Tier.L2, "a") == 200


def test_on_remove_cleans_empty_bucket():
    ctrl, _, kd = _setup(eviction_ratio=1.0)
    k = _make_key("a")
    _store(ctrl, kd, k, 100)
    _remove(ctrl, kd, k)
    assert kd.get_salt_bytes(Tier.L2, "a") == 0
    result = ctrl.compute_eviction_plan()
    assert result == {}


def test_no_quota_evicts_all_when_default_armed():
    """Armed default (0): a salt with no explicit quota is fully evicted."""
    ctrl, _, kd = _setup(eviction_ratio=1.0)
    k = _make_key("a")
    _store(ctrl, kd, k, 1000)
    result = ctrl.compute_eviction_plan()
    assert "a" in result
    assert result["a"] == [k]


# ============================================================================
# Default-limit gating (exempt boot state vs armed allowlist)
# ============================================================================


def test_unquotad_salt_exempt_until_default_set():
    """Boot state (default None): unquota'd salts are skipped entirely —
    a restarted coordinator with an empty quota table must not plan a
    mass eviction of unknown tenants."""
    ctrl, _, kd = _setup(eviction_ratio=1.0, default_limit_bytes=None)
    _store(ctrl, kd, _make_key("a", h="01"), 1000)
    _store(ctrl, kd, _make_key("b", h="02"), 2000)
    assert ctrl.compute_eviction_plan() == {}


def test_explicit_quota_enforced_even_while_default_unset():
    """Per-salt quotas take effect as soon as they are registered, even
    before the controller arms the default — over-quota tenants are
    evicted while unquota'd tenants stay exempt."""
    ctrl, qs, kd = _setup(eviction_ratio=1.0, default_limit_bytes=None)
    ka = _make_key("a", h="01")
    kb = _make_key("b", h="02")
    _store(ctrl, kd, ka, 1000)
    _store(ctrl, kd, kb, 1000)
    qs.set_quota("a", 500)  # over quota
    result = ctrl.compute_eviction_plan()
    assert result.get("a") == [ka]
    assert "b" not in result  # unquota'd, default unset ⇒ exempt


def test_setting_default_zero_arms_allowlist_eviction():
    """The controller's ``PUT /quota/config`` signal: flipping the default
    from None to 0 makes previously-exempt unquota'd bytes evictable."""
    ctrl, qs, kd = _setup(eviction_ratio=1.0, default_limit_bytes=None)
    k = _make_key("a")
    _store(ctrl, kd, k, 1000)
    assert ctrl.compute_eviction_plan() == {}

    qs.set_default_limit_bytes(0)
    result = ctrl.compute_eviction_plan()
    assert result.get("a") == [k]


def test_positive_default_acts_as_budget_for_unquotad_salts():
    """A positive default gives unquota'd salts a real byte budget."""
    ctrl, qs, kd = _setup(eviction_ratio=1.0, default_limit_bytes=None)
    qs.set_default_limit_bytes(1500)
    under = _make_key("a", h="01")
    over = _make_key("b", h="02")
    _store(ctrl, kd, under, 1000)  # under the 1500 default
    _store(ctrl, kd, over, 2000)  # over it
    result = ctrl.compute_eviction_plan()
    assert "a" not in result
    assert result.get("b") == [over]


def test_under_quota():
    ctrl, qs, kd = _setup()
    qs.set_quota("a", 2000)
    _store(ctrl, kd, _make_key("a"), 1000)
    result = ctrl.compute_eviction_plan()
    assert result == {}


def test_over_quota():
    ctrl, qs, kd = _setup(eviction_ratio=1.0)
    qs.set_quota("a", 500)
    k1 = _make_key("a", h="01")
    k2 = _make_key("a", h="02")
    _store(ctrl, kd, k1, 400)
    _store(ctrl, kd, k2, 600)
    result = ctrl.compute_eviction_plan()
    assert "a" in result
    assert k1 in result["a"]
    assert k2 in result["a"]


def test_eviction_ratio():
    ctrl, qs, kd = _setup(eviction_ratio=0.5)
    qs.set_quota("a", 500)
    k1 = _make_key("a", h="01")
    k2 = _make_key("a", h="02")
    _store(ctrl, kd, k1, 200)
    _store(ctrl, kd, k2, 800)
    result = ctrl.compute_eviction_plan()
    assert "a" in result
    assert len(result["a"]) == 1
    assert result["a"][0] == k1


def test_zero_quota_evicts_all():
    ctrl, qs, kd = _setup(eviction_ratio=1.0)
    qs.set_quota("a", 0)
    k = _make_key("a")
    _store(ctrl, kd, k, 1000)
    result = ctrl.compute_eviction_plan()
    assert "a" in result
    assert result["a"] == [k]


def test_multiple_salts_independent():
    ctrl, qs, kd = _setup(eviction_ratio=1.0)
    qs.set_quota("a", 100)
    qs.set_quota("b", 5000)
    ka = _make_key("a", h="01")
    kb = _make_key("b", h="02")
    _store(ctrl, kd, ka, 500)
    _store(ctrl, kd, kb, 1000)
    result = ctrl.compute_eviction_plan()
    assert "a" in result
    assert "b" not in result


def test_watermark_below_threshold_skips():
    ctrl, qs, kd = _setup(trigger_watermark=0.8)
    qs.set_quota("a", 1000)
    _store(ctrl, kd, _make_key("a"), 700)
    result = ctrl.compute_eviction_plan()
    assert result == {}


def test_watermark_above_threshold_evicts():
    ctrl, qs, kd = _setup(eviction_ratio=1.0, trigger_watermark=0.8)
    qs.set_quota("a", 1000)
    k = _make_key("a")
    _store(ctrl, kd, k, 900)
    result = ctrl.compute_eviction_plan()
    assert "a" in result
    assert result["a"] == [k]


# ============================================================================
# execute_evictions (async dispatch)
# ============================================================================


def _make_registry(*instances: MPInstance) -> InstanceRegistry:
    reg = InstanceRegistry()
    for inst in instances:
        reg.register(inst)
    return reg


def _instance(instance_id: str, ip: str = "10.0.0.1", port: int = 8000) -> MPInstance:
    now = time.time()
    return MPInstance(
        instance_id=instance_id,
        ip=ip,
        http_port=port,
        registration_time=now,
        last_heartbeat_time=now,
    )


@pytest.mark.asyncio
async def test_execute_evictions_dispatches_to_registered_instance():
    """Computed plan must DELETE /cache/objects to a registered MP server with
    the right body shape. The LRU is NOT cleared by ``execute_evictions``
    itself — that happens later via the coordinator's cache-event stream
    handler when the MP server reports the deletion back."""
    ctrl, qs, kd = _setup(
        eviction_ratio=1.0,
        instances=(_instance("mp-1", ip="10.0.0.7", port=8765),),
    )
    k = _make_key("alice", h="aa")
    _store(ctrl, kd, k, 100)
    qs.set_quota("alice", 0)  # ratio=1.0 → full eviction

    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["json"] = (request.read() or b"").decode()
        return httpx.Response(200, json={"requested": 1, "adapter": "s3", "ok": True})

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        plan = await ctrl.execute_evictions(client)
        # Dispatch is fire-and-forget — wait for the background task
        # to actually issue the HTTP call before the client closes.
        await ctrl.wait_for_in_flight_dispatches()

    assert plan == {"alice": [k]}
    # Hit the single registered instance.
    assert captured["url"] == "http://10.0.0.7:8765/cache/objects"
    # Body shape matches the MP endpoint's contract.
    # Standard
    import json as _json

    body = _json.loads(captured["json"])
    assert body == {
        "keys": [
            {
                "chunk_hash_hex": "aa",
                "model_name": "m",
                "kv_rank": 0,
                "object_group_id": 0,
                "cache_salt": "alice",
                "tags": {},
            }
        ]
    }
    # LRU + usage are UNCHANGED at this point — the DELETE event hasn't
    # arrived yet. Cleanup happens once the MP server flushes its
    # ``on_l2_keys_deleted`` events back through the cache-event stream.
    assert ctrl.compute_eviction_plan() == {"alice": [k]}
    assert kd.get_salt_bytes(Tier.L2, "alice") == 100


@pytest.mark.asyncio
async def test_execute_evictions_no_instances_skips_dispatch_and_keeps_lru():
    """No registered MP servers ⇒ the plan is logged but neither
    dispatched nor cleared from the LRU."""
    ctrl, qs, kd = _setup(eviction_ratio=1.0)  # no registered instances
    k = _make_key("alice", h="bb")
    _store(ctrl, kd, k, 100)
    qs.set_quota("alice", 0)

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda r: pytest.fail("must not be called")  # type: ignore[arg-type]
        )
    ) as client:
        plan = await ctrl.execute_evictions(client)
        await ctrl.wait_for_in_flight_dispatches()

    assert plan == {"alice": [k]}
    # LRU UNCHANGED — the same plan should re-emerge next cycle.
    assert ctrl.compute_eviction_plan() == {"alice": [k]}


@pytest.mark.asyncio
async def test_execute_evictions_http_failure_keeps_lru():
    """A non-2xx (or transport error) from the MP server must NOT
    clear the LRU — the next cycle should retry."""
    ctrl, qs, kd = _setup(eviction_ratio=1.0, instances=(_instance("mp-1"),))
    k = _make_key("alice", h="cc")
    _store(ctrl, kd, k, 100)
    qs.set_quota("alice", 0)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "internal"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        plan = await ctrl.execute_evictions(client)
        await ctrl.wait_for_in_flight_dispatches()

    assert plan == {"alice": [k]}
    # LRU UNCHANGED — retry on the next cycle.
    assert ctrl.compute_eviction_plan() == {"alice": [k]}


@pytest.mark.asyncio
async def test_execute_evictions_chunks_large_plan(monkeypatch):
    """A plan larger than ``MAX_KEYS_PER_DELETE`` is split into multiple DELETE
    requests, each within the cap, together covering every key. Guards against
    the MP endpoint's per-request key limit (object_service.MAX_DELETE_BATCH),
    which rejects an oversized single request with HTTP 400."""
    # First Party
    import lmcache.v1.mp_coordinator.controllers.eviction_controller as em

    monkeypatch.setattr(em, "MAX_DELETE_BATCH", 2)

    ctrl, qs, kd = _setup(eviction_ratio=1.0, instances=(_instance("mp-1"),))
    keys = [_make_key("alice", h=f"{i:02x}") for i in range(5)]
    for k in keys:
        _store(ctrl, kd, k, 100)
    qs.set_quota("alice", 0)  # ratio=1.0 → full eviction of all 5 keys

    # Standard
    import json as _json

    batch_sizes: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = _json.loads((request.read() or b"").decode())
        batch_sizes.append(len(body["keys"]))
        return httpx.Response(200, json={"requested": len(body["keys"]), "ok": True})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        plan = await ctrl.execute_evictions(client)
        await ctrl.wait_for_in_flight_dispatches()

    assert plan == {"alice": keys}
    # 5 keys, cap 2 → three requests of 2, 2, 1; none exceeds the cap.
    assert sum(batch_sizes) == 5
    assert all(n <= 2 for n in batch_sizes)
    assert sorted(batch_sizes, reverse=True) == [2, 2, 1]


@pytest.mark.asyncio
async def test_execute_evictions_empty_plan_is_noop():
    """No salts over threshold ⇒ no HTTP dispatch."""
    ctrl, _, kd = _setup()

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda r: pytest.fail("must not be called")  # type: ignore[arg-type]
        )
    ) as client:
        plan = await ctrl.execute_evictions(client)
        await ctrl.wait_for_in_flight_dispatches()

    assert plan == {}


# =============================================================================
# L2 pin / unpin (eviction exclusion)
# =============================================================================


def test_pin_excludes_key_from_eviction_plan():
    """A pinned key is never selected for eviction, even over-quota."""
    ctrl, _, kd = _setup(eviction_ratio=1.0)
    k1 = _make_key("a", h="01")
    k2 = _make_key("a", h="02")
    _store(ctrl, kd, k1, 100)
    _store(ctrl, kd, k2, 100)

    ctrl.pin([k1])
    plan = ctrl.compute_eviction_plan()
    assert k1 not in plan.get("a", [])
    assert k2 in plan["a"]


def test_unpin_restores_eviction_eligibility():
    """After unpin, a previously pinned key can be evicted again."""
    ctrl, _, kd = _setup(eviction_ratio=1.0)
    k = _make_key("a")
    _store(ctrl, kd, k, 100)

    ctrl.pin([k])
    assert ctrl.compute_eviction_plan() == {}

    ctrl.unpin([k])
    assert ctrl.compute_eviction_plan()["a"] == [k]


def test_pin_is_reference_counted():
    """Two pins require two unpins before the key can be evicted."""
    ctrl, _, kd = _setup(eviction_ratio=1.0)
    k = _make_key("a")
    _store(ctrl, kd, k, 100)

    ctrl.pin([k])
    ctrl.pin([k])
    assert ctrl.compute_eviction_plan() == {}

    ctrl.unpin([k])
    assert ctrl.compute_eviction_plan() == {}  # still pinned once

    ctrl.unpin([k])
    assert ctrl.compute_eviction_plan()["a"] == [k]


def test_unpin_unknown_key_is_noop():
    """Unpinning a key that was never pinned does not go negative."""
    ctrl, _, kd = _setup(eviction_ratio=1.0)
    k = _make_key("a")
    _store(ctrl, kd, k, 100)

    ctrl.unpin([_make_key("a", h="ff")])  # never pinned
    assert ctrl.compute_eviction_plan()["a"] == [k]


# =============================================================================
# L2 delete helpers (filter_unpinned / drop_pins)
# =============================================================================


def test_filter_unpinned_returns_only_unpinned_keys():
    """filter_unpinned keeps unpinned keys and drops pinned ones, in order."""
    ctrl, _, kd = _setup()
    k1 = _make_key("a", h="01")
    k2 = _make_key("a", h="02")
    k3 = _make_key("a", h="03")
    ctrl.pin([k2])

    assert ctrl.filter_unpinned([k1, k2, k3]) == [k1, k3]


def test_drop_pins_purges_pin_regardless_of_count():
    """drop_pins removes a key from the pin set even if pinned multiple times."""
    ctrl, _, kd = _setup(eviction_ratio=1.0)
    k = _make_key("a")
    _store(ctrl, kd, k, 100)
    ctrl.pin([k])
    ctrl.pin([k])  # pinned twice

    ctrl.drop_pins([k])
    # A single drop clears all pin counts: the key is evictable again.
    assert ctrl.compute_eviction_plan()["a"] == [k]
    assert ctrl.filter_unpinned([k]) == [k]


def test_drop_pins_unknown_key_is_noop():
    """drop_pins on a never-pinned key does not raise."""
    ctrl, _, kd = _setup()
    ctrl.drop_pins([_make_key("a", h="ff")])  # no error


def test_list_pins_reports_counts_in_first_pinned_order():
    """list_pins returns every pinned key with its count, oldest pin first."""
    ctrl, _, _ = _setup()
    k1 = _make_key("a", h="01")
    k2 = _make_key("a", h="02")
    ctrl.pin([k2])
    ctrl.pin([k1, k2])

    total, page = ctrl.list_pins("", "", 0, 10)
    assert total == 2
    assert page == [PinnedKey(k2, 2), PinnedKey(k1, 1)]


def test_list_pins_filters_by_salt_and_model():
    """Salt and model filters narrow both the total and the page."""
    ctrl, _, _ = _setup()
    ka = _make_key("a", h="01")
    kb = _make_key("b", h="02")
    kn = _make_key("a", model="n", h="03")
    ctrl.pin([ka, kb, kn])

    assert ctrl.list_pins("a", "", 0, 10) == (2, [PinnedKey(ka, 1), PinnedKey(kn, 1)])
    assert ctrl.list_pins("", "n", 0, 10) == (1, [PinnedKey(kn, 1)])
    assert ctrl.list_pins("b", "n", 0, 10) == (0, [])


def test_list_pins_pages_with_offset_and_limit():
    """total counts the filtered set; offset and limit slice the page."""
    ctrl, _, _ = _setup()
    keys = [_make_key("a", h=f"{i:02x}") for i in range(5)]
    ctrl.pin(keys)

    total, page = ctrl.list_pins("", "", 2, 2)
    assert total == 5
    assert [p.key for p in page] == keys[2:4]
    assert ctrl.list_pins("", "", 5, 2) == (5, [])


def test_list_pins_reflects_unpin_and_drop():
    """A fully unpinned or dropped key leaves the listing."""
    ctrl, _, _ = _setup()
    k1 = _make_key("a", h="01")
    k2 = _make_key("a", h="02")
    ctrl.pin([k1, k2])
    ctrl.pin([k1])

    ctrl.unpin([k1])
    assert ctrl.list_pins("", "", 0, 10) == (2, [PinnedKey(k1, 1), PinnedKey(k2, 1)])
    ctrl.unpin([k1])
    ctrl.drop_pins([k2])
    assert ctrl.list_pins("", "", 0, 10) == (0, [])


# =============================================================================
# consume / fence_instance (CacheEventBroadcaster consumer hooks)
# =============================================================================


def test_consume_maps_l2_events_onto_the_lru():
    """STORE registers, ACCESS touches, DELETE drops."""
    ctrl, _, kd = _setup(eviction_ratio=1.0)
    k1 = _make_key("a", h="01")
    k2 = _make_key("a", h="02")
    for k in (k1, k2):
        _broadcast(ctrl, kd, _l2_batch(CacheEventType.STORE, k, 100))
    _broadcast(ctrl, kd, _l2_batch(CacheEventType.ACCESS, k1))
    plan = ctrl.compute_eviction_plan()
    assert plan["a"][0] == k2  # k1 touched to MRU

    _broadcast(ctrl, kd, _l2_batch(CacheEventType.DELETE, k2))
    assert ctrl.compute_eviction_plan()["a"] == [k1]


def test_consume_evicts_a_stored_prompt_from_its_last_chunk():
    """Chunk hashes are prefix-chained, so evicting a prompt's first
    chunk strands the rest; the last chunk must be the first victim."""
    ctrl, qs, kd = _setup(eviction_ratio=0.25)
    qs.set_quota("a", 100)
    chunks = [_make_key("a", h=f"0{i}") for i in range(4)]
    _broadcast(ctrl, kd, _prompt_batch(CacheEventType.STORE, chunks, 100))
    assert ctrl.compute_eviction_plan()["a"] == [chunks[-1]]


def test_consume_keeps_an_accessed_prompt_evictable_from_its_last_chunk():
    """A lookup of the whole prompt must not turn its first chunk into
    the next victim."""
    ctrl, qs, kd = _setup(eviction_ratio=0.25)
    qs.set_quota("a", 100)
    chunks = [_make_key("a", h=f"0{i}") for i in range(4)]
    _broadcast(ctrl, kd, _prompt_batch(CacheEventType.STORE, chunks, 100))
    _broadcast(ctrl, kd, _prompt_batch(CacheEventType.ACCESS, chunks))
    assert ctrl.compute_eviction_plan()["a"] == [chunks[-1]]


def test_consume_evicts_the_earlier_of_two_prompts_stored_in_one_batch():
    """Each prompt loses its last chunk first, and the earlier prompt goes
    before the later one."""
    ctrl, qs, kd = _setup(eviction_ratio=1.0)
    qs.set_quota("a", 100)
    first = [_make_key("a", h=f"1{i}") for i in range(2)]
    second = [_make_key("a", h=f"2{i}") for i in range(2)]
    batch = _prompt_batch(
        CacheEventType.STORE, first + second, 100, offsets=[0, 256, 0, 256]
    )
    _broadcast(ctrl, kd, batch)
    assert ctrl.compute_eviction_plan()["a"] == [*first[::-1], *second[::-1]]


def test_consume_files_an_unreported_head_with_its_prompt():
    """A chunk stored without an offset, followed by an offset that starts
    a new prompt, opens that prompt: filed with the earlier prompt, it
    would be evicted before its own prompt's last chunk."""
    ctrl, qs, kd = _setup(eviction_ratio=1.0)
    qs.set_quota("a", 100)
    first = [_make_key("a", h=f"1{i}") for i in range(2)]
    second = [_make_key("a", h=f"2{i}") for i in range(2)]
    batch = _prompt_batch(
        CacheEventType.STORE,
        first + second,
        100,
        offsets=[0, 256, UNKNOWN_TOKEN_OFFSET, 256],
    )
    _broadcast(ctrl, kd, batch)
    assert ctrl.compute_eviction_plan()["a"] == [*first[::-1], *second[::-1]]


def test_consume_files_an_unreported_tail_with_its_prompt():
    """Nothing precedes offset 0 in its prompt, so a chunk stored without
    an offset just before it is the earlier prompt's last chunk."""
    ctrl, qs, kd = _setup(eviction_ratio=1.0)
    qs.set_quota("a", 100)
    first = [_make_key("a", h=f"1{i}") for i in range(2)]
    second = [_make_key("a", h=f"2{i}") for i in range(2)]
    batch = _prompt_batch(
        CacheEventType.STORE,
        first + second,
        100,
        offsets=[0, UNKNOWN_TOKEN_OFFSET, 0, 256],
    )
    _broadcast(ctrl, kd, batch)
    assert ctrl.compute_eviction_plan()["a"] == [*first[::-1], *second[::-1]]


def test_consume_splits_an_unrelated_prompt_whose_offsets_keep_rising():
    """A prompt stored from offset 512 after another prompt's chunk at 256
    is a new request when its parent is not that chunk: merged, the newer
    prompt would be evicted first."""
    ctrl, qs, kd = _setup(eviction_ratio=1.0)
    qs.set_quota("a", 100)
    first = [_make_key("a", h=f"1{i}") for i in range(2)]
    second = [_make_key("a", h=f"2{i}") for i in range(2)]
    unstored = _make_key("a", h="2f")
    batch = _prompt_batch(
        CacheEventType.STORE,
        first + second,
        100,
        offsets=[0, 256, 512, 768],
        parents=[None, first[0], unstored, second[0]],
    )
    _broadcast(ctrl, kd, batch)
    assert ctrl.compute_eviction_plan()["a"] == [*first[::-1], *second[::-1]]


def test_consume_splits_an_unrelated_prompt_after_a_chunk_without_offset():
    """The parent also decides when the chunk before has no offset: that
    chunk is the earlier prompt's last one, not part of the new prompt."""
    ctrl, qs, kd = _setup(eviction_ratio=1.0)
    qs.set_quota("a", 100)
    first = [_make_key("a", h=f"1{i}") for i in range(2)]
    second = [_make_key("a", h=f"2{i}") for i in range(2)]
    unstored = _make_key("a", h="2f")
    batch = _prompt_batch(
        CacheEventType.STORE,
        first + second,
        100,
        offsets=[0, UNKNOWN_TOKEN_OFFSET, 512, 768],
        parents=[None, None, unstored, second[0]],
    )
    _broadcast(ctrl, kd, batch)
    assert ctrl.compute_eviction_plan()["a"] == [*first[::-1], *second[::-1]]


def test_consume_keeps_a_continuation_with_the_prompt_it_extends():
    """Chunks whose parent is the previous chunk extend that prompt, so
    they are evicted before the prefix they depend on."""
    ctrl, qs, kd = _setup(eviction_ratio=1.0)
    qs.set_quota("a", 100)
    chunks = [_make_key("a", h=f"1{i}") for i in range(4)]
    batch = _prompt_batch(
        CacheEventType.STORE,
        chunks,
        100,
        offsets=[0, 256, 512, 768],
        parents=[None, *chunks[:-1]],
    )
    _broadcast(ctrl, kd, batch)
    assert ctrl.compute_eviction_plan()["a"] == chunks[::-1]


def test_consume_links_a_continuation_stored_after_another_prompt():
    """A prompt that goes on after another one was stored is the later one of
    the two. Its first chunks move along, or evicting them would strand the
    continuation."""
    ctrl, qs, kd = _setup(eviction_ratio=1.0)
    qs.set_quota("a", 100)
    first = [_make_key("a", h=f"1{i}") for i in range(4)]
    second = [_make_key("a", h=f"2{i}") for i in range(2)]
    batch = _prompt_batch(
        CacheEventType.STORE,
        first[:2] + second + first[2:],
        100,
        offsets=[0, 256, 0, 256, 512, 768],
        parents=[None, first[0], None, second[0], first[1], first[2]],
    )
    _broadcast(ctrl, kd, batch)
    assert ctrl.compute_eviction_plan()["a"] == [*second[::-1], *first[::-1]]


def test_consume_links_a_continuation_to_the_parent_on_its_own_rank():
    """Each rank stores its own copy of a chunk under the same hash. The copy
    of another rank just before a continuation is not its parent."""
    ctrl, qs, kd = _setup(eviction_ratio=1.0)
    qs.set_quota("a", 100)
    rank0, rank1 = (
        [_make_key("a", rank=rank, h=f"0{i}") for i in range(3)] for rank in range(2)
    )
    batch = _prompt_batch(
        CacheEventType.STORE,
        [key for copies in zip(rank0, rank1, strict=True) for key in copies],
        100,
        offsets=[0, 0, 256, 256, 512, 512],
        parents=[None, None, rank0[0], rank1[0], rank0[1], rank1[1]],
    )
    _broadcast(ctrl, kd, batch)
    assert ctrl.compute_eviction_plan()["a"] == [*rank0[::-1], *rank1[::-1]]


def test_consume_evicts_two_branches_before_their_shared_prefix():
    """Two prompts can continue the same chunk. It is evicted after both."""
    ctrl, qs, kd = _setup(eviction_ratio=1.0)
    qs.set_quota("a", 100)
    shared = _make_key("a", h="00")
    first = [_make_key("a", h=f"1{i}") for i in range(2)]
    second = [_make_key("a", h=f"2{i}") for i in range(2)]
    batch = _prompt_batch(
        CacheEventType.STORE,
        [shared, *first, *second],
        100,
        offsets=[0, 256, 512, 256, 512],
        parents=[None, shared, first[0], shared, second[0]],
    )
    _broadcast(ctrl, kd, batch)
    plan = ctrl.compute_eviction_plan()["a"]
    assert plan == [*first[::-1], *second[::-1], shared]


@pytest.mark.parametrize(
    "write",
    [lambda h: h.hex().upper(), lambda h: h.hex(" ")],
    ids=["upper_case", "spaced"],
)
def test_consume_reads_a_parent_hash_in_any_hex_form(write: Callable[[bytes], str]):
    """``POST /events`` accepts every form that ``bytes.fromhex`` reads, so a
    continuation stays with its prompt however its parent is written."""
    ctrl, qs, kd = _setup(eviction_ratio=1.0)
    qs.set_quota("a", 100)
    chunks = [_make_key("a", h=f"ab0{i}") for i in range(3)]
    batch = _prompt_batch(
        CacheEventType.STORE,
        chunks,
        100,
        offsets=[0, 256, 512],
        parents=[None, *chunks[:-1]],
    )
    batch.entries[1:] = [
        replace(entry, parent_hash_hex=write(parent.chunk_hash))
        for entry, parent in zip(batch.entries[1:], chunks[:-1], strict=True)
    ]
    _broadcast(ctrl, kd, batch)
    assert ctrl.compute_eviction_plan()["a"] == chunks[::-1]


def test_consume_keeps_key_in_lru_while_another_placement_remains():
    """Deleting one of a key's L2 placements must not drop it from the
    LRU: the remaining copy's bytes still count against quota, so the
    key must stay selectable by the planner."""
    ctrl, _, kd = _setup(eviction_ratio=1.0)
    k = _make_key("a")

    private = _l2_batch(CacheEventType.STORE, k, 100)
    shared = CacheEventBatch(
        instance_id="node-b",
        incarnation=1,
        seq=1,
        event_type=CacheEventType.STORE,
        tier=Tier.L2,
        backend="s3",
        shared=True,
        entries=[CacheEventEntry(key=k.to_encoded_object_key(), size_bytes=100)],
    )
    for b in (private, shared):
        _broadcast(ctrl, kd, b)

    # Delete the private copy; the shared copy remains.
    _broadcast(ctrl, kd, _l2_batch(CacheEventType.DELETE, k))
    assert kd.get_key_bytes(Tier.L2, k) == 100
    assert ctrl.compute_eviction_plan()["a"] == [k]  # still evictable

    # Delete the last placement: now the LRU lets go.
    delete_shared = CacheEventBatch(
        instance_id="node-b",
        incarnation=1,
        seq=2,
        event_type=CacheEventType.DELETE,
        tier=Tier.L2,
        backend="s3",
        shared=True,
        entries=[CacheEventEntry(key=k.to_encoded_object_key())],
    )
    _broadcast(ctrl, kd, delete_shared)
    assert kd.get_key_bytes(Tier.L2, k) == 0
    assert ctrl.compute_eviction_plan() == {}


def test_consume_ignores_l1_batches():
    ctrl, _, kd = _setup(eviction_ratio=1.0)
    k = _make_key("a")
    batch = CacheEventBatch(
        instance_id="node-a",
        incarnation=1,
        seq=1,
        event_type=CacheEventType.STORE,
        tier=Tier.L1,
        backend="dram",
        entries=[CacheEventEntry(key=k.to_encoded_object_key(), size_bytes=100)],
    )
    _broadcast(ctrl, kd, batch)
    assert ctrl.compute_eviction_plan() == {}


def test_l1_batches_leave_the_l2_rollup_untouched():
    """The usage view accounts L1 on its own tier; nothing the eviction
    controller enforces against moves."""
    ctrl, _, kd = _setup(eviction_ratio=1.0)
    k = _make_key("a")
    _broadcast(
        ctrl,
        kd,
        CacheEventBatch(
            instance_id="node-a",
            incarnation=1,
            seq=1,
            event_type=CacheEventType.STORE,
            tier=Tier.L1,
            backend="dram",
            entries=[CacheEventEntry(key=k.to_encoded_object_key(), size_bytes=100)],
        ),
    )
    assert kd.get_salt_bytes(Tier.L2, "a") == 0
    assert kd.get_salt_bytes(Tier.L1, "a") == 100


def test_broadcast_order_feeds_usage_before_the_lru():
    """The controller reads sizes from a view that already consumed the
    same batch, which registration order in ``create_app`` guarantees."""
    ctrl, _, kd = _setup(eviction_ratio=1.0)
    k = _make_key("a")

    _store(ctrl, kd, k, 100)

    assert kd.get_salt_bytes(Tier.L2, "a") == 100
    assert ctrl.compute_eviction_plan()["a"] == [k]


def test_fence_instance_keeps_l2_usage_and_lru():
    """A reporter restart voids only L1 state; the L2 bytes it reported
    outlive the process, so neither the usage view nor the LRU forgets."""
    ctrl, _, kd = _setup(eviction_ratio=1.0)
    k = _make_key("a")
    _store(ctrl, kd, k, 100)

    ctrl.fence_instance("node-a")

    assert kd.get_salt_bytes(Tier.L2, "a") == 100
    assert ctrl.compute_eviction_plan()["a"] == [k]


# ============================================================================
# start / stop (the control loop)
# ============================================================================


def _recorder() -> tuple[list[str], Callable[[httpx.Request], httpx.Response]]:
    """Return a list of dispatched URLs and the handler that fills it."""
    dispatched: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        dispatched.append(str(request.url))
        return httpx.Response(200, json={"requested": 1, "adapter": "s3", "ok": True})

    return dispatched, handler


@pytest.mark.asyncio
async def test_a_zero_interval_starts_no_loop():
    """The cadence is how an operator switches eviction off, so ``start``
    has to accept zero rather than reject it -- and ``stop`` must still be
    safe when nothing was started."""
    ctrl, qs, kd = _setup(eviction_ratio=1.0, check_interval=0.0)
    _store(ctrl, kd, _make_key("alice", h="aa"), 100)
    qs.set_quota("alice", 0)
    dispatched, handler = _recorder()

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        async with ctrl.run(ControllerRuntime(http_client=client)):
            await asyncio.sleep(0.05)

    assert dispatched == []


@pytest.mark.asyncio
async def test_the_loop_evicts_on_each_tick_until_stopped():
    """The loop dispatches an over-quota salt's victims, and ``stop`` ends
    it (how the app lifespan shuts it down)."""
    ctrl, qs, kd = _setup(
        eviction_ratio=1.0, check_interval=0.01, instances=(_instance("mp-1"),)
    )
    k = _make_key("alice", h="aa")
    _store(ctrl, kd, k, 100)
    qs.set_quota("alice", 0)  # ratio=1.0 → full eviction
    dispatched: list[str] = []
    arrived = asyncio.Event()

    def handler(request: httpx.Request) -> httpx.Response:
        dispatched.append(str(request.url))
        arrived.set()
        return httpx.Response(200, json={"requested": 1, "adapter": "s3", "ok": True})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        async with ctrl.run(ControllerRuntime(http_client=client)):
            await asyncio.wait_for(arrived.wait(), timeout=5.0)

    assert dispatched, "the loop never dispatched an eviction"
    assert dispatched[0] == "http://10.0.0.1:8000/cache/objects"


def _ok(request: httpx.Request) -> httpx.Response:
    return httpx.Response(200, json={"requested": 0, "adapter": "s3", "ok": True})


@pytest.mark.asyncio
async def test_the_sweep_is_reported_as_the_eviction_background_loop():
    ctrl, _, _ = _setup(eviction_ratio=1.0, check_interval=0.01)
    loops = BackgroundLoops()

    async with httpx.AsyncClient(transport=httpx.MockTransport(_ok)) as client:
        async with ctrl.run(
            ControllerRuntime(http_client=client, background_loops=loops)
        ):
            while not loops.stats()["eviction"].passes_ok:
                await asyncio.sleep(0.005)

    assert loops.stats()["eviction"].interval_seconds == 0.01


@pytest.mark.asyncio
async def test_the_loop_sleeps_before_the_first_check():
    """Startup must not race the first pass: nothing is dispatched before
    one interval has elapsed."""
    ctrl, qs, kd = _setup(eviction_ratio=1.0, check_interval=30.0)
    _store(ctrl, kd, _make_key("alice", h="aa"), 100)
    qs.set_quota("alice", 0)
    dispatched, handler = _recorder()

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        async with ctrl.run(ControllerRuntime(http_client=client)):
            await asyncio.sleep(0.05)

    assert dispatched == []


@pytest.mark.asyncio
async def test_stop_drains_a_dispatch_the_last_sweep_sent():
    """A dispatch is fire-and-forget, so shutdown has to wait for one the
    loop launched but never awaited, or the DELETE dies with the process."""
    ctrl, qs, kd = _setup(
        eviction_ratio=1.0, check_interval=0.01, instances=(_instance("mp-1"),)
    )
    _store(ctrl, kd, _make_key("alice", h="aa"), 100)
    qs.set_quota("alice", 0)
    arrived = asyncio.Event()
    released = asyncio.Event()
    completed: list[str] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        arrived.set()
        await released.wait()
        completed.append(str(request.url))
        return httpx.Response(200, json={"requested": 1, "adapter": "s3", "ok": True})

    async def serve(ready: asyncio.Event, done: asyncio.Event) -> None:
        async with ctrl.run(ControllerRuntime(http_client=client)):
            ready.set()
            await done.wait()

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        ready, done = asyncio.Event(), asyncio.Event()
        serving = asyncio.create_task(serve(ready, done))
        await asyncio.wait_for(ready.wait(), timeout=5.0)
        await asyncio.wait_for(arrived.wait(), timeout=5.0)
        done.set()  # begins the exit half, which must wait for the dispatch
        await asyncio.sleep(0.05)
        assert not serving.done(), "exited while a dispatch was in flight"
        released.set()
        await asyncio.wait_for(serving, timeout=5.0)

    assert completed, "the in-flight dispatch never finished"


# ============================================================================
# wiring: the controller reads the shared views, not private copies
# ============================================================================


@pytest.mark.asyncio
async def test_the_controller_dispatches_to_the_shared_membership_view():
    """Fleet membership is a view, so a controller built by discovery must
    dispatch to an instance registered *after* it was constructed. A private
    copy would see an empty fleet and silently evict nothing."""
    config = MPCoordinatorConfig()
    views = build_views(config)
    ctrl = build_controllers(config, views).get(FleetEvictionController)
    usage = views.get(CacheUsageManager)

    # Registered through the view, well after the controller was built.
    views.get(InstanceRegistry).register(_instance("mp-late", ip="10.9.9.9"))

    k = _make_key("alice", h="aa")
    ctrl.quota.set_default_limit_bytes(0)
    _store(ctrl, usage, k, 100)

    dispatched: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        dispatched.append(str(request.url))
        return httpx.Response(200, json={"requested": 1, "adapter": "s3", "ok": True})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        assert await ctrl.execute_evictions(client) == {"alice": [k]}
        await ctrl.wait_for_in_flight_dispatches()

    assert dispatched == ["http://10.9.9.9:8000/cache/objects"]


# -- Pins across object groups ------------------------------------------------
#
# A pin protects a chunk, and under --separate-object-groups a chunk is stored
# once per object group, so a pin on any group's key covers all of them.


def _in_group(key: ObjectKey, group: int) -> ObjectKey:
    return replace(key, identity=replace(key.identity, object_group_id=group))


def test_a_pin_covers_its_chunk_in_every_object_group():
    ctrl, _, kd = _setup(eviction_ratio=1.0)
    k = _make_key("a")
    for group in (0, 1, 2):
        _store(ctrl, kd, _in_group(k, group), 100)

    ctrl.pin([k])

    assert ctrl.compute_eviction_plan() == {}
    assert ctrl.filter_unpinned([_in_group(k, 1), _in_group(k, 2)]) == []


def test_pins_on_different_groups_of_one_chunk_share_a_count():
    """One entry per chunk, so pins taken through different groups add up
    and each needs its own unpin."""
    ctrl, _, _ = _setup()
    k = _make_key("a")

    ctrl.pin([_in_group(k, 1)])
    ctrl.pin([_in_group(k, 2)])
    ctrl.unpin([k])

    assert ctrl.filter_unpinned([k]) == []
    assert ctrl.list_pins("", "", 0, 10)[0] == 1


def test_drop_pins_clears_every_group():
    ctrl, _, _ = _setup()
    k = _make_key("a")
    ctrl.pin([k])

    ctrl.drop_pins([_in_group(k, 2)])

    assert ctrl.filter_unpinned([k, _in_group(k, 1)]) == [k, _in_group(k, 1)]


def test_restored_pins_on_other_groups_merge_into_one_entry():
    """A captured table with entries for several groups of one chunk loads
    as one entry carrying their combined count, so it takes that many
    unpins to release."""
    source, _, _ = _setup()
    k = _make_key("a")
    source.pin([k])
    entry = dict(source.capture()["entries"][0])
    other_group = {**entry, "key": {**entry["key"], "object_group_id": 2}}

    ctrl, _, _ = _setup()
    ctrl.restore({"entries": [entry, other_group]})

    total, pins = ctrl.list_pins("", "", 0, 10)
    assert total == 1
    ctrl.unpin([k])
    assert ctrl.filter_unpinned([k]) == []  # one of the two pins remains
    ctrl.unpin([k])
    assert ctrl.filter_unpinned([k]) == [k]


# -- Pins across ranks ----------------------------------------------------------
#
# A TP=2 chunk is stored once per rank. A pin on any rank's key covers every
# rank of that world size: otherwise eviction or a delete could take one rank's
# share and leave the pinned chunk unusable.


def _on_rank(key: ObjectKey, world_size: int, rank: int) -> ObjectKey:
    kv_rank = ObjectKey.ComputeKVRank(world_size, rank, world_size, rank)
    return replace(key, identity=replace(key.identity, kv_rank=kv_rank))


def test_a_pin_covers_its_chunk_on_every_rank_of_its_world_size():
    ctrl, _, kd = _setup(eviction_ratio=1.0)
    k = _make_key("a")
    rank0, rank1 = _on_rank(k, 2, 0), _on_rank(k, 2, 1)
    other_setup = _on_rank(k, 1, 0)
    for key in (rank0, rank1, other_setup):
        _store(ctrl, kd, key, 100)

    ctrl.pin([rank0])

    assert ctrl.compute_eviction_plan()["a"] == [other_setup]
    assert ctrl.filter_unpinned([rank1, other_setup]) == [other_setup]


def test_one_pin_call_counts_each_chunk_once():
    """A tokens-form pin at TP=2 names each chunk once per rank; it counts
    once, so one unpin, by any rank's key, releases it."""
    ctrl, _, _ = _setup()
    rank0, rank1 = _on_rank(_make_key("a"), 2, 0), _on_rank(_make_key("a"), 2, 1)

    ctrl.pin([rank0, rank1])
    ctrl.unpin([rank1])

    assert ctrl.filter_unpinned([rank0, rank1]) == [rank0, rank1]


def test_restored_per_rank_pins_load_as_one_pin():
    """A table saved while pins were per rank holds one entry per rank of a
    chunk, written by the same pin calls; they load as one pin, not their sum,
    so the matching unpins still release it."""
    source, _, _ = _setup()
    rank0, rank1 = _on_rank(_make_key("a"), 2, 0), _on_rank(_make_key("a"), 2, 1)
    source.pin([rank0])
    entry = dict(source.capture()["entries"][0])
    rank1_entry = {**entry, "key": {**entry["key"], "kv_rank": rank1.kv_rank}}

    ctrl, _, _ = _setup()
    ctrl.restore({"entries": [entry, rank1_entry]})

    assert ctrl.list_pins("", "", 0, 10)[0] == 1
    ctrl.unpin([rank0])
    assert ctrl.filter_unpinned([rank1]) == [rank1]
