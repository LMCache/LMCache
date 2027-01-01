# SPDX-License-Identifier: Apache-2.0
"""HTTP-level tests for the MP server's ``/cache/*`` surface (``cache_api``).

Covers the object endpoints (``/cache/objects``), the
prefetch endpoints (``/cache/prefetches``), and the diagnostics endpoints
(``/cache/clear``, ``/cache/checksums``). Handlers are thin over the typed
services resolved from the app context, so these inject a fake engine via
``build_context`` and exercise the HTTP layer without a real cache engine.
"""

# Standard
from dataclasses import dataclass, field
from typing import Optional, cast

# Third Party
from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest
import torch

# First Party
from lmcache.lmcache_native import Bitmap
from lmcache.v1.distributed.api import (
    KeyEntry,
    KeyListPage,
    L1ManagerId,
    MemoryLayoutDesc,
    MemoryResidency,
    MemorySegment,
    MemoryTags,
    ObjectKey,
    PrefetchResult,
)
from lmcache.v1.distributed.internal_api import L1MemoryInfo
from lmcache.v1.multiprocess.cache_control.key_resolver import MAX_KEYS_PER_REQUEST
from lmcache.v1.multiprocess.cache_control.object_service import MAX_DELETE_BATCH
from lmcache.v1.multiprocess.engine_context import LayoutDescEntry, LayoutDescRegistry
from lmcache.v1.multiprocess.http_apis.cache_api import router as cache_router
from lmcache.v1.multiprocess.http_apis.dependencies import build_context
from lmcache.v1.multiprocess.http_apis.error_handlers import register_error_handlers
from lmcache.v1.multiprocess.http_apis.schemas import PrefetchRequest


@dataclass
class _FakeConfig:
    """Minimal adapter config — only ``shared`` is read (listing, delete)."""

    shared: bool = False


@dataclass
class _FakeDescriptor:
    """Minimal descriptor — only ``type_name`` and ``config.shared`` are read."""

    type_name: str = "s3"
    config: _FakeConfig = field(default_factory=_FakeConfig)


L1_TAGS = MemoryTags(MemorySegment.DRAM, MemoryResidency.LOCAL)
LOCAL_STORAGE = MemoryTags(MemorySegment.STORAGE, MemoryResidency.LOCAL)
REMOTE_STORAGE = MemoryTags(MemorySegment.STORAGE, MemoryResidency.REMOTE)


@dataclass
class _FakeAdapter:
    """Reports its memory tags and serves canned listing responses."""

    memory_tags: MemoryTags = REMOTE_STORAGE
    shared: bool = False

    list_page: Optional[KeyListPage] = None
    list_raises: Optional[BaseException] = None
    last_list_kwargs: dict[str, object] = field(default_factory=dict)

    def get_memory_tags(self) -> MemoryTags:
        return self.memory_tags

    def list_l2_keys(
        self,
        model_name: Optional[str] = None,
        page_size: int = 500,
        cursor: Optional[str] = None,
    ) -> KeyListPage:
        self.last_list_kwargs = {
            "model_name": model_name,
            "page_size": page_size,
            "cursor": cursor,
        }
        if self.list_raises is not None:
            raise self.list_raises
        return self.list_page or KeyListPage(entries=(), next_page_token=None)


@dataclass
class _FakeStorageManager:
    """Implements ``describe_l1_memory()``, ``l2_adapters()`` and ``delete_keys()``.
    An empty adapter list reproduces the "no L2 adapters configured" condition."""

    adapters: list[tuple[str, _FakeAdapter]] = field(default_factory=list)
    # Records (keys, l1_memory_tags, l2_memory_tags, force) per delete_keys call.
    delete_calls: list[tuple[list, object, object, bool]] = field(default_factory=list)
    delete_raises: Optional[BaseException] = None

    def describe_l1_memory(self) -> dict[L1ManagerId, L1MemoryInfo]:
        return {
            L1ManagerId(0): L1MemoryInfo(
                memory_tags=L1_TAGS, memory_desc=None, read_ttl_seconds=300
            )
        }

    def l2_adapters(self) -> list[tuple[_FakeDescriptor, _FakeAdapter]]:
        return [
            (_FakeDescriptor(type_name=n, config=_FakeConfig(shared=a.shared)), a)
            for n, a in self.adapters
        ]

    def delete_keys(
        self,
        keys: list,
        *,
        l1_memory_tags: frozenset[MemoryTags] | None,
        l2_memory_tags: frozenset[MemoryTags] | None,
        force: bool = False,
    ) -> None:
        self.delete_calls.append((list(keys), l1_memory_tags, l2_memory_tags, force))
        if self.delete_raises is not None:
            raise self.delete_raises


class _FakeEngine:
    def __init__(self, sm: _FakeStorageManager):
        self.storage_manager = sm


def _make_app(sm: Optional[_FakeStorageManager]) -> FastAPI:
    """Build an app with the cache router and a context wrapping a fake engine
    (or no context, reproducing the not-initialized condition)."""
    app = FastAPI()
    app.include_router(cache_router)
    register_error_handlers(app)
    if sm is not None:
        app.state.context = build_context(_FakeEngine(sm))
    return app


def _hex(n: int, width: int = 4) -> str:
    return n.to_bytes(width, "big").hex()


def _sm_with(*entries: tuple[str, _FakeAdapter]) -> _FakeStorageManager:
    return _FakeStorageManager(adapters=list(entries))


# =============================================================================
# Delete objects
# =============================================================================


class TestDeleteObjectsEndpoint:
    def test_happy_path_defaults_to_primary(self):
        primary = _FakeAdapter()
        secondary = _FakeAdapter(memory_tags=LOCAL_STORAGE)
        sm = _sm_with(("s3", primary), ("fs", secondary))
        client = TestClient(_make_app(sm))

        resp = client.request(
            "DELETE",
            "/cache/objects",
            json={
                "keys": [
                    {
                        "chunk_hash_hex": _hex(1),
                        "model_name": "llama",
                        "kv_rank": 0,
                        "cache_salt": "alice",
                    },
                    {"chunk_hash_hex": _hex(2), "model_name": "llama", "kv_rank": 0},
                ],
            },
        )
        assert resp.status_code == 200, resp.text
        # Default tier is l2: 2 keys accepted for the primary adapter's
        # medium, no L1. The reply carries no deleted/skipped counts.
        assert resp.json() == {"accepted": 2, "ok": True}
        assert len(sm.delete_calls) == 1
        forwarded, l1_tags, l2_tags, force = sm.delete_calls[0]
        assert (l1_tags, l2_tags, force) == (None, frozenset({REMOTE_STORAGE}), False)
        assert forwarded[0] == ObjectKey(
            chunk_hash=b"\x00\x00\x00\x01",
            model_name="llama",
            kv_rank=0,
            cache_salt="alice",
        )
        assert forwarded[1].cache_salt == ""

    def test_adapter_in_body_selects_non_primary(self):
        primary = _FakeAdapter()
        secondary = _FakeAdapter(memory_tags=LOCAL_STORAGE)
        sm = _sm_with(("s3", primary), ("fs", secondary))
        client = TestClient(_make_app(sm))

        resp = client.request(
            "DELETE",
            "/cache/objects",
            json={
                "adapter": "fs",
                "keys": [{"chunk_hash_hex": _hex(1), "model_name": "m", "kv_rank": 0}],
            },
        )
        assert resp.status_code == 200, resp.text
        assert resp.json()["accepted"] == 1
        assert sm.delete_calls[0][1:3] == (None, frozenset({LOCAL_STORAGE}))

    @pytest.mark.parametrize("shared_first", [False, True])
    @pytest.mark.parametrize("shared", [False, True])
    def test_shared_in_body_picks_the_adapter_with_that_flag(
        self, shared: bool, shared_first: bool
    ):
        """``shared`` tells a local and a shared adapter of one type apart,
        whichever is configured first."""
        local = _FakeAdapter(memory_tags=LOCAL_STORAGE)
        pool = _FakeAdapter(shared=True)
        entries = [("fs", local), ("fs", pool)]
        sm = _sm_with(*(reversed(entries) if shared_first else entries))
        client = TestClient(_make_app(sm))

        resp = client.request(
            "DELETE",
            "/cache/objects",
            json={
                "adapter": "fs",
                "shared": shared,
                "keys": [{"chunk_hash_hex": _hex(1), "model_name": "m", "kv_rank": 0}],
            },
        )
        assert resp.status_code == 200, resp.text
        target = pool if shared else local
        assert sm.delete_calls[0][1:3] == (None, frozenset({target.memory_tags}))

    def test_shared_without_adapter_targets_the_primary(self):
        primary = _FakeAdapter(memory_tags=LOCAL_STORAGE)
        pool = _FakeAdapter(shared=True)
        sm = _sm_with(("fs", primary), ("fs", pool))
        client = TestClient(_make_app(sm))

        resp = client.request(
            "DELETE",
            "/cache/objects",
            json={
                "shared": True,
                "keys": [{"chunk_hash_hex": _hex(1), "model_name": "m", "kv_rank": 0}],
            },
        )
        assert resp.status_code == 200, resp.text
        assert sm.delete_calls[0][1:3] == (None, frozenset({LOCAL_STORAGE}))

    def test_404_when_no_adapter_of_the_type_has_the_shared_flag(self):
        client = TestClient(_make_app(_sm_with(("fs", _FakeAdapter()))))
        resp = client.request(
            "DELETE",
            "/cache/objects",
            json={"adapter": "fs", "shared": True, "keys": []},
        )
        assert resp.status_code == 404
        assert "shared=True" in resp.json()["detail"]

    def test_404_when_adapter_no_match(self):
        client = TestClient(_make_app(_sm_with(("s3", _FakeAdapter()))))
        resp = client.request(
            "DELETE", "/cache/objects", json={"adapter": "nope", "keys": []}
        )
        assert resp.status_code == 404
        assert "nope" in resp.json()["detail"]

    def test_propagates_delete_failure_in_body(self):
        sm = _sm_with(("s3", _FakeAdapter()))
        sm.delete_raises = RuntimeError("s3 down")
        client = TestClient(_make_app(sm))
        resp = client.request("DELETE", "/cache/objects", json={"keys": []})
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["ok"] is False
        assert body["accepted"] == 0
        assert "s3 down" in body["error"]

    def test_tier_l1_deletes_l1_only(self):
        """tier=l1 deletes from L1 and never touches an L2 adapter."""
        adapter = _FakeAdapter()
        sm = _sm_with(("s3", adapter))
        client = TestClient(_make_app(sm))
        resp = client.request(
            "DELETE",
            "/cache/objects",
            json={
                "tier": "l1",
                "keys": [{"chunk_hash_hex": _hex(1), "model_name": "m", "kv_rank": 0}],
            },
        )
        assert resp.status_code == 200, resp.text
        assert resp.json() == {"accepted": 1, "ok": True}
        # Every L1 is named; L2 is untouched.
        assert sm.delete_calls[0][1:] == (frozenset({L1_TAGS}), None, False)

    def test_tier_all_deletes_both_and_force_plumbs(self):
        """tier=all deletes L1 + L2 and forwards ``force`` to the L1 delete."""
        adapter = _FakeAdapter()
        sm = _sm_with(("s3", adapter))
        client = TestClient(_make_app(sm))
        resp = client.request(
            "DELETE",
            "/cache/objects",
            json={
                "tier": "all",
                "force": True,
                "keys": [{"chunk_hash_hex": _hex(1), "model_name": "m", "kv_rank": 0}],
            },
        )
        assert resp.status_code == 200, resp.text
        # One key accepted, whatever the number of tiers; force forwarded.
        assert resp.json() == {"accepted": 1, "ok": True}
        assert sm.delete_calls[0][1:] == (
            frozenset({L1_TAGS}),
            frozenset({REMOTE_STORAGE}),
            True,
        )

    def test_tier_l1_needs_no_l2_adapter(self):
        """A pure L1 delete works on a server with no L2 adapters."""
        sm = _sm_with()  # no L2 adapters
        client = TestClient(_make_app(sm))
        resp = client.request(
            "DELETE",
            "/cache/objects",
            json={
                "tier": "l1",
                "keys": [{"chunk_hash_hex": _hex(1), "model_name": "m", "kv_rank": 0}],
            },
        )
        assert resp.status_code == 200, resp.text
        assert resp.json()["accepted"] == 1

    def test_503_when_no_adapters_configured(self):
        """A delete that touches L2 needs an adapter (default tier is l2)."""
        client = TestClient(_make_app(_sm_with()))
        resp = client.request("DELETE", "/cache/objects", json={"keys": []})
        assert resp.status_code == 503
        assert "no L2 adapters" in resp.json()["detail"]

    def test_503_when_not_initialized(self):
        client = TestClient(_make_app(None))
        assert (
            client.request("DELETE", "/cache/objects", json={"keys": []}).status_code
            == 503
        )

    @pytest.mark.parametrize(
        "body",
        [
            "not-json-text",
            {},
            {"keys": "not-a-list"},
            {"keys": [{"chunk_hash_hex": _hex(1), "kv_rank": 0}]},
            {"keys": [{"chunk_hash_hex": _hex(1), "model_name": "m", "kv_rank": "x"}]},
        ],
    )
    def test_422_on_validation_failure(self, body):
        sm = _sm_with(("s3", _FakeAdapter()))
        client = TestClient(_make_app(sm))
        if isinstance(body, str):
            resp = client.request(
                "DELETE",
                "/cache/objects",
                content=body,
                headers={"content-type": "application/json"},
            )
        else:
            resp = client.request("DELETE", "/cache/objects", json=body)
        assert resp.status_code == 422, resp.text
        assert sm.delete_calls == []

    @pytest.mark.parametrize(
        "body",
        [
            {"keys": [{"chunk_hash_hex": "zz", "model_name": "m", "kv_rank": 0}]},
            {
                "keys": [
                    {"chunk_hash_hex": _hex(1), "model_name": "bad@name", "kv_rank": 0}
                ]
            },
        ],
    )
    def test_400_on_object_key_invariant_violation(self, body):
        sm = _sm_with(("s3", _FakeAdapter()))
        client = TestClient(_make_app(sm))
        resp = client.request("DELETE", "/cache/objects", json=body)
        assert resp.status_code == 400, resp.text
        assert sm.delete_calls == []

    def test_400_when_batch_exceeds_cap(self):
        sm = _sm_with(("s3", _FakeAdapter()))
        client = TestClient(_make_app(sm))
        oversized = [
            {"chunk_hash_hex": _hex(i), "model_name": "m", "kv_rank": 0}
            for i in range(MAX_DELETE_BATCH + 1)
        ]
        resp = client.request("DELETE", "/cache/objects", json={"keys": oversized})
        assert resp.status_code == 400, resp.text
        assert "too many keys" in resp.json()["detail"]
        assert sm.delete_calls == []


# =============================================================================
# List objects
# =============================================================================


class TestListObjectsEndpoint:
    def test_happy_path_defaults_to_primary(self):
        k1 = ObjectKey(
            chunk_hash=b"\xde\xad\xbe\xef",
            model_name="llama",
            kv_rank=2,
            cache_salt="alice",
        )
        primary = _FakeAdapter(
            list_page=KeyListPage(
                entries=(KeyEntry(key=k1.to_encoded_object_key(), size_bytes=4096),),
                next_page_token="opaque-cursor",
            )
        )
        secondary = _FakeAdapter()
        sm = _sm_with(("s3", primary), ("fs", secondary))
        client = TestClient(_make_app(sm))

        resp = client.get(
            "/cache/objects", params={"model_name": "llama", "page_size": 100}
        )
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["adapter"] == "s3"
        assert body["entries"] == [
            {
                "key": {
                    "chunk_hash_hex": "deadbeef",
                    "model_name": "llama",
                    "kv_rank": 2,
                    "object_group_id": 0,
                    "cache_salt": "alice",
                    "tags": {},
                },
                "size_bytes": 4096,
            }
        ]
        assert body["next_page_token"] == "opaque-cursor"
        assert primary.last_list_kwargs == {
            "model_name": "llama",
            "page_size": 100,
            "cursor": None,
        }
        assert secondary.last_list_kwargs == {}

    def test_adapter_param_selects_non_primary(self):
        primary = _FakeAdapter()
        secondary = _FakeAdapter(
            list_page=KeyListPage(entries=(), next_page_token="from-fs")
        )
        sm = _sm_with(("s3", primary), ("fs", secondary))
        client = TestClient(_make_app(sm))
        resp = client.get("/cache/objects", params={"adapter": "fs"})
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["adapter"] == "fs"
        assert body["next_page_token"] == "from-fs"
        assert primary.last_list_kwargs == {}

    def test_404_when_adapter_no_match(self):
        client = TestClient(_make_app(_sm_with(("s3", _FakeAdapter()))))
        assert (
            client.get("/cache/objects", params={"adapter": "nope"}).status_code == 404
        )

    def test_page_token_threads_through_as_cursor(self):
        adapter = _FakeAdapter()
        client = TestClient(_make_app(_sm_with(("s3", adapter))))
        client.get("/cache/objects", params={"page_token": "abc"})
        assert adapter.last_list_kwargs["cursor"] == "abc"

    def test_400_on_unsupported_tier(self):
        client = TestClient(_make_app(_sm_with(("s3", _FakeAdapter()))))
        resp = client.get("/cache/objects", params={"tier": "l1"})
        assert resp.status_code == 400

    def test_503_when_no_adapters_configured(self):
        client = TestClient(_make_app(_sm_with()))
        assert client.get("/cache/objects").status_code == 503

    def test_503_when_listing_unsupported(self):
        adapter = _FakeAdapter(list_raises=NotImplementedError("no listing"))
        client = TestClient(_make_app(_sm_with(("fs", adapter))))
        resp = client.get("/cache/objects")
        assert resp.status_code == 503
        assert "does not support listing" in resp.json()["detail"]

    def test_400_on_malformed_page_token(self):
        adapter = _FakeAdapter(list_raises=ValueError("malformed cursor"))
        client = TestClient(_make_app(_sm_with(("s3", adapter))))
        assert (
            client.get("/cache/objects", params={"page_token": "garbage"}).status_code
            == 400
        )

    def test_503_when_not_initialized(self):
        assert TestClient(_make_app(None)).get("/cache/objects").status_code == 503


# =============================================================================
# Prefetch
# =============================================================================


class _PrefetchHandle:
    def __init__(self, total: int) -> None:
        self.total_requested_keys = total


@dataclass
class _PrefetchStorageManager:
    submit_calls: list[dict] = field(default_factory=list)

    def submit_prefetch_task(self, spec, **_) -> _PrefetchHandle:
        keys = [key for row in spec.key_groups for key in row.keys]
        self.submit_calls.append(
            {
                "keys": keys,
                "lock_mode": spec.lock_mode,
                "layouts": [row.layout_desc for row in spec.key_groups],
            }
        )
        return _PrefetchHandle(len(keys))

    def query_prefetch_status(self, handle) -> PrefetchResult:
        # Every requested key was loaded from L2: one all-set row.
        n = handle.total_requested_keys
        return PrefetchResult(
            hit_cells=[Bitmap(n, n)],
            l1_hit_cells=[Bitmap(n)],
            l2_hit_cells=[Bitmap(n, n)],
        )


@dataclass
class _FakeContext:
    layout_desc_registry: LayoutDescRegistry
    storage_manager: _PrefetchStorageManager


class _PrefetchEngine:
    def __init__(self, ctx: _FakeContext):
        self.context = ctx
        self.storage_manager = ctx.storage_manager


def _make_prefetch_app(ctx: Optional[_FakeContext]) -> FastAPI:
    app = FastAPI()
    app.include_router(cache_router)
    register_error_handlers(app)
    if ctx is not None:
        app.state.context = build_context(_PrefetchEngine(ctx))
    return app


def _ctx(layout: Optional[object]) -> _FakeContext:
    registry = LayoutDescRegistry()
    if layout is not None:
        registry.register("m", 2, MemoryLayoutDesc([], []), 4, "blake3")
    return _FakeContext(registry, _PrefetchStorageManager())


def encoded_key_json(key: ObjectKey) -> dict:
    """A key's JSON wire form."""
    encoded = key.to_encoded_object_key()
    return {
        "chunk_hash_hex": encoded.chunk_hash_hex,
        "model_name": encoded.model_name,
        "kv_rank": encoded.kv_rank,
        "object_group_id": encoded.object_group_id,
        "cache_salt": encoded.cache_salt,
        "tags": dict(encoded.tags),
    }


def _prefetch_body(
    token_ids: list[int],
    world_size: int = 2,
    salt: str = "",
    tags: dict[str, str] | None = None,
) -> dict:
    return {
        "model_name": "m",
        "world_size": world_size,
        "token_ids": token_ids,
        "cache_salt": salt,
        "tags": tags or {},
    }


class TestPrefetchEndpoint:
    @pytest.mark.parametrize("by_keys", [False, True], ids=["tokens", "keys"])
    def test_prefetch_uses_one_engine_snapshot(
        self, monkeypatch: pytest.MonkeyPatch, by_keys: bool
    ) -> None:
        ctx = _ctx(layout=object())
        registry = ctx.layout_desc_registry
        selected = MemoryLayoutDesc([torch.Size([8])], [torch.bfloat16])
        registry.register("m", 2, selected, 8, "blake3", engine_id="b")
        resolve = registry.get_registration

        def replace_after_resolve(
            model_name: str, world_size: int, engine_id: str | None = None
        ) -> LayoutDescEntry | None:
            snapshot = resolve(model_name, world_size, engine_id)
            registry.unregister("m", 2, "b")
            registry.register(
                "m", 2, MemoryLayoutDesc([], []), 4, "blake3", engine_id="b"
            )
            return snapshot

        monkeypatch.setattr(registry, "get_registration", replace_after_resolve)
        body = _prefetch_body(list(range(8)))
        if by_keys:
            key = ObjectKey(b"chunk", "m", ObjectKey.ComputeKVRank(2, 0, 2, 0))
            body = {"keys": [encoded_key_json(key)]}

        client = TestClient(_make_prefetch_app(ctx))
        resp = client.post("/cache/prefetches", json={**body, "engine_id": "b"})
        assert resp.status_code == 202, resp.text
        assert resp.json()["chunks"] == 1
        (call,) = ctx.storage_manager.submit_calls
        assert call["layouts"] == [selected, selected]

    def test_conflicting_layouts_require_engine_id(self) -> None:
        ctx = _ctx(layout=None)
        for engine_id, size in (("a", 4), ("b", 8)):
            ctx.layout_desc_registry.register(
                "m", 2, MemoryLayoutDesc([], []), size, "blake3", engine_id=engine_id
            )

        client = TestClient(_make_prefetch_app(ctx))
        resp = client.post("/cache/prefetches", json=_prefetch_body(list(range(8))))

        assert resp.status_code == 503
        assert "pass engine_id" in resp.json()["detail"]
        assert not ctx.storage_manager.submit_calls

    @pytest.mark.parametrize("engine_id", ["unknown", "wrong-size"])
    def test_invalid_engine_never_falls_back_to_legacy(self, engine_id: str) -> None:
        ctx = _ctx(layout=object())
        ctx.layout_desc_registry.register(
            "m", 1, MemoryLayoutDesc([], []), 4, "blake3", engine_id="wrong-size"
        )
        client = TestClient(_make_prefetch_app(ctx))
        body = {**_prefetch_body([1, 2, 3, 4]), "engine_id": engine_id}
        assert client.post("/cache/prefetches", json=body).status_code == 503
        assert not ctx.storage_manager.submit_calls

    def test_request_tags_are_an_immutable_canonical_snapshot(self):
        tags = {"version": "2", "adapter": "A"}
        request = PrefetchRequest("m", 1, [1, 2, 3, 4], tags=tags)

        tags["later"] = "change"
        assert list(request.tags) == ["adapter", "version"]
        assert "later" not in request.tags
        with pytest.raises(TypeError):
            cast(dict[str, str], request.tags)["adapter"] = "B"

    def test_submit_returns_request_id_and_resolves_layout(self):
        ctx = _ctx(layout=object())
        client = TestClient(_make_prefetch_app(ctx))
        tags = {"adapter": "A", "version": "2"}
        body = _prefetch_body([1, 2, 3, 4, 5, 6, 7, 8], world_size=2, tags=tags)
        resp = client.post(
            "/cache/prefetches",
            json=body,
        )
        assert resp.status_code == 202, resp.text
        body = resp.json()
        assert body["status"] == "submitted"
        assert body["chunks"] == 2
        assert body["request_id"]
        assert all(
            dict(key.identity.tags) == tags
            for key in ctx.storage_manager.submit_calls[0]["keys"]
        )

    @pytest.mark.parametrize("tags", [{"": "bad"}, {"adapter": 1}, {"adapter": None}])
    def test_rejects_invalid_matching_tags(self, tags: dict) -> None:
        client = TestClient(_make_prefetch_app(_ctx(layout=object())))
        response = client.post(
            "/cache/prefetches", json=_prefetch_body([1, 2, 3, 4], tags=tags)
        )
        assert response.status_code == 422, response.text

    def test_status_poll_completes_then_404(self):
        ctx = _ctx(layout=object())
        client = TestClient(_make_prefetch_app(ctx))
        rid = client.post(
            "/cache/prefetches",
            json=_prefetch_body([1, 2, 3, 4, 5, 6, 7, 8], world_size=2),
        ).json()["request_id"]

        resp = client.get(f"/cache/prefetches/{rid}")
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["status"] == "completed"
        assert body["found_keys"] == 4
        assert body["total_keys"] == 4
        assert client.get(f"/cache/prefetches/{rid}").status_code == 404

    def test_submit_by_keys_warms_the_named_chunk(self):
        ctx = _ctx(layout=object())
        client = TestClient(_make_prefetch_app(ctx))
        key = ObjectKey(
            chunk_hash=(1).to_bytes(4, "big"),
            model_name="m",
            kv_rank=ObjectKey.ComputeKVRank(2, 0, 2, 0),
            cache_salt="alice",
        )
        resp = client.post(
            "/cache/prefetches",
            json={"keys": [encoded_key_json(key)]},
        )
        assert resp.status_code == 202, resp.text
        assert resp.json()["chunks"] == 1
        assert {
            key.chunk_hash for key in ctx.storage_manager.submit_calls[0]["keys"]
        } == {(1).to_bytes(4, "big")}

    @pytest.mark.parametrize(
        "body",
        [
            pytest.param({"cache_salt": "alice"}, id="neither-form"),
            pytest.param(
                {"model_name": "m", "token_ids": [1, 2, 3, 4]},
                id="tokens-without-world-size",
            ),
            pytest.param("both-forms", id="both-forms"),
            pytest.param("too-many-keys", id="too-many-keys"),
        ],
    )
    def test_rejects_request_without_exactly_one_form(self, body):
        """Exactly one of keys / token_ids; the tokens form needs a world
        size, and the keys form is capped."""
        client = TestClient(_make_prefetch_app(_ctx(layout=object())))
        key = encoded_key_json(ObjectKey(chunk_hash=b"\x01", model_name="m", kv_rank=0))
        if body == "both-forms":
            body = {**_prefetch_body([1, 2, 3, 4]), "keys": [key]}
        elif body == "too-many-keys":
            body = {"keys": [key] * (MAX_KEYS_PER_REQUEST + 1)}
        assert client.post("/cache/prefetches", json=body).status_code == 422

    def test_status_unknown_request_id_404(self):
        client = TestClient(_make_prefetch_app(_ctx(layout=object())))
        assert client.get("/cache/prefetches/nope").status_code == 404

    @pytest.mark.parametrize("salt", ["", "bad@salt"])
    def test_short_sequence_is_noop(self, salt: str) -> None:
        client = TestClient(_make_prefetch_app(_ctx(layout=object())))
        resp = client.post("/cache/prefetches", json=_prefetch_body([1, 2], salt=salt))
        assert resp.status_code == 202, resp.text
        assert resp.json() == {"chunks": 0, "status": "noop"}

    def test_503_when_layout_not_registered(self):
        client = TestClient(_make_prefetch_app(_ctx(layout=None)))
        resp = client.post(
            "/cache/prefetches", json=_prefetch_body([1, 2, 3, 4], world_size=99)
        )
        assert resp.status_code == 503

    def test_400_on_invalid_cache_salt(self):
        client = TestClient(_make_prefetch_app(_ctx(layout=object())))
        resp = client.post(
            "/cache/prefetches", json=_prefetch_body([1, 2, 3, 4], salt="bad@salt")
        )
        assert resp.status_code == 400

    def test_400_on_unsupported_direction(self):
        client = TestClient(_make_prefetch_app(_ctx(layout=object())))
        body = _prefetch_body([1, 2, 3, 4])
        body["target_tier"] = "l2"
        resp = client.post("/cache/prefetches", json=body)
        assert resp.status_code == 400

    def test_503_when_not_initialized(self):
        client = TestClient(_make_prefetch_app(None))
        assert (
            client.post(
                "/cache/prefetches", json=_prefetch_body([1, 2, 3, 4])
            ).status_code
            == 503
        )


# =============================================================================
# Diagnostics (clear)
# =============================================================================


@dataclass
class _ClearEngine:
    clear_calls: int = 0
    cache_contexts: Optional[dict] = None
    force_values: list[bool] = field(default_factory=list)

    def clear(self, force: bool = False) -> None:
        self.clear_calls += 1
        self.force_values.append(force)


def _make_clear_app(engine: Optional[_ClearEngine]) -> FastAPI:
    app = FastAPI()
    app.include_router(cache_router)
    register_error_handlers(app)
    if engine is not None:
        app.state.context = build_context(engine)
    return app


class TestClearEndpoint:
    def test_clear_l1(self):
        engine = _ClearEngine()
        client = TestClient(_make_clear_app(engine))
        resp = client.post("/cache/clear", json={"tier": "l1"})
        assert resp.status_code == 200, resp.text
        assert resp.json() == {"status": "ok", "cleared": {"tier": "l1"}}
        assert engine.clear_calls == 1
        assert engine.force_values == [False]

    def test_clear_l1_force(self):
        engine = _ClearEngine()
        client = TestClient(_make_clear_app(engine))
        resp = client.post("/cache/clear", json={"tier": "l1", "force": True})
        assert resp.status_code == 200, resp.text
        assert resp.json() == {"status": "ok", "cleared": {"tier": "l1"}}
        assert engine.force_values == [True]

    def test_clear_no_body_defaults_to_l1(self):
        """The body is optional; an absent body defaults to tier l1."""
        engine = _ClearEngine()
        client = TestClient(_make_clear_app(engine))
        resp = client.post("/cache/clear")
        assert resp.status_code == 200, resp.text
        assert resp.json() == {"status": "ok", "cleared": {"tier": "l1"}}
        assert engine.clear_calls == 1
        assert engine.force_values == [False]

    def test_clear_unsupported_tier(self):
        client = TestClient(_make_clear_app(_ClearEngine()))
        resp = client.post("/cache/clear", json={"tier": "l2"})
        assert resp.status_code == 400

    def test_clear_503_when_not_initialized(self):
        assert (
            TestClient(_make_clear_app(None)).post("/cache/clear", json={}).status_code
            == 503
        )

    def test_checksums_503_when_not_initialized(self):
        resp = TestClient(_make_clear_app(None)).post(
            "/cache/checksums", json={"block_ids": [0], "chunk_size": 1}
        )
        assert resp.status_code == 503

    def test_checksums_501_when_engine_unsupported(self):
        # _ClearEngine has cache_contexts=None -> 501.
        client = TestClient(_make_clear_app(_ClearEngine()))
        resp = client.post("/cache/checksums", json={"block_ids": [0], "chunk_size": 1})
        assert resp.status_code == 501
