# SPDX-License-Identifier: Apache-2.0
"""HTTP-level tests for the MP server's ``/cache/*`` surface (``cache_api``).

Covers the object endpoints (``/cache/objects``), the
prefetch endpoints (``/cache/prefetches``), and the diagnostics endpoints
(``/cache/clear``, ``/cache/checksums``). Handlers are thin over the typed
services resolved from the app context, so these inject a fake engine via
``build_context`` and exercise the HTTP layer without a real cache engine.
"""

# Standard
from dataclasses import asdict, dataclass, field, replace
from typing import Optional, cast

# Third Party
from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

# First Party
from lmcache.lmcache_native import Bitmap
from lmcache.v1.common.attn_window import DEFAULT_ATTN_WINDOW_DESC, AttnWindowDesc
from lmcache.v1.distributed.api import (
    KeyEntry,
    KeyListPage,
    ObjectKey,
    PrefetchResult,
    ShardReplicationDesc,
)
from lmcache.v1.multiprocess.cache_control.key_resolver import MAX_KEYS_PER_REQUEST
from lmcache.v1.multiprocess.cache_control.object_service import MAX_DELETE_BATCH
from lmcache.v1.multiprocess.http_apis.cache_api import router as cache_router
from lmcache.v1.multiprocess.http_apis.dependencies import build_context
from lmcache.v1.multiprocess.http_apis.error_handlers import register_error_handlers
from lmcache.v1.multiprocess.http_apis.schemas import PrefetchRequest


@dataclass
class _FakeConfig:
    """Minimal adapter config — only ``shared`` is read (listing)."""

    shared: bool = False


@dataclass
class _FakeDescriptor:
    """Minimal descriptor — only ``type_name``, ``index`` and ``config.shared`` are
    read."""

    type_name: str = "s3"
    index: int = 0
    config: _FakeConfig = field(default_factory=_FakeConfig)


@dataclass
class _FakeAdapter:
    """Records calls and serves canned responses for adapter methods."""

    delete_calls: list[list[ObjectKey]] = field(default_factory=list)
    delete_raises: Optional[BaseException] = None

    list_page: Optional[KeyListPage] = None
    list_raises: Optional[BaseException] = None
    last_list_kwargs: dict[str, object] = field(default_factory=dict)

    def delete(self, keys: list[ObjectKey]) -> None:
        self.delete_calls.append(list(keys))
        if self.delete_raises is not None:
            raise self.delete_raises

    def cache_pinned_keys(self) -> set[ObjectKey]:
        return set()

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
    """Implements ``l2_adapters()`` and ``delete_l1_keys()``. An empty adapter
    list reproduces the "no L2 adapters configured" condition."""

    adapters: list[tuple[str, _FakeAdapter]] = field(default_factory=list)
    # Number of L1 keys the next delete_l1_keys call reports as locked/skipped.
    l1_skip: int = 0
    # Records (keys, force) for each delete_l1_keys call.
    l1_delete_calls: list[tuple[list, bool]] = field(default_factory=list)

    def l2_adapters(self) -> list[tuple[_FakeDescriptor, _FakeAdapter]]:
        return [
            (_FakeDescriptor(type_name=n, index=i), a)
            for i, (n, a) in enumerate(self.adapters)
        ]

    def delete_l1_keys(self, keys: list, force: bool = False) -> tuple[int, int]:
        self.l1_delete_calls.append((list(keys), force))
        deleted = max(0, len(keys) - self.l1_skip)
        return deleted, min(self.l1_skip, len(keys))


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
        secondary = _FakeAdapter()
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
        # Default tier is l2: 2 keys deleted from the primary adapter, no L1.
        assert resp.json() == {"deleted": 2, "skipped": 0, "ok": True}
        assert sm.l1_delete_calls == []
        assert len(primary.delete_calls) == 1
        assert secondary.delete_calls == []
        forwarded = primary.delete_calls[0]
        assert forwarded[0] == ObjectKey(
            chunk_hash=b"\x00\x00\x00\x01",
            model_name="llama",
            kv_rank=0,
            cache_salt="alice",
        )
        assert forwarded[1].cache_salt == ""

    def test_adapter_in_body_selects_non_primary(self):
        primary = _FakeAdapter()
        secondary = _FakeAdapter()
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
        assert resp.json()["deleted"] == 1
        assert primary.delete_calls == []
        assert len(secondary.delete_calls) == 1

    def test_404_when_adapter_no_match(self):
        client = TestClient(_make_app(_sm_with(("s3", _FakeAdapter()))))
        resp = client.request(
            "DELETE", "/cache/objects", json={"adapter": "nope", "keys": []}
        )
        assert resp.status_code == 404
        assert "nope" in resp.json()["detail"]

    def test_propagates_adapter_failure_in_body(self):
        adapter = _FakeAdapter(delete_raises=RuntimeError("s3 down"))
        client = TestClient(_make_app(_sm_with(("s3", adapter))))
        resp = client.request("DELETE", "/cache/objects", json={"keys": []})
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["ok"] is False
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
        assert resp.json() == {"deleted": 1, "skipped": 0, "ok": True}
        assert len(sm.l1_delete_calls) == 1
        assert adapter.delete_calls == []  # L2 untouched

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
        # 1 L1 key + 1 L2 key removed.
        assert resp.json() == {"deleted": 2, "skipped": 0, "ok": True}
        assert sm.l1_delete_calls[0][1] is True  # force forwarded
        assert len(adapter.delete_calls) == 1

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
        assert resp.json()["deleted"] == 1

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
        adapter = _FakeAdapter()
        client = TestClient(_make_app(_sm_with(("s3", adapter))))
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
        assert adapter.delete_calls == []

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
        adapter = _FakeAdapter()
        client = TestClient(_make_app(_sm_with(("s3", adapter))))
        resp = client.request("DELETE", "/cache/objects", json=body)
        assert resp.status_code == 400, resp.text
        assert adapter.delete_calls == []

    def test_400_when_batch_exceeds_cap(self):
        adapter = _FakeAdapter()
        client = TestClient(_make_app(_sm_with(("s3", adapter))))
        oversized = [
            {"chunk_hash_hex": _hex(i), "model_name": "m", "kv_rank": 0}
            for i in range(MAX_DELETE_BATCH + 1)
        ]
        resp = client.request("DELETE", "/cache/objects", json={"keys": oversized})
        assert resp.status_code == 400, resp.text
        assert "too many keys" in resp.json()["detail"]
        assert adapter.delete_calls == []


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


@dataclass
class _FakeLayoutRegistry:
    """One full-attention object group per pair, as ``LayoutDescRegistry``
    registers a model that does not separate its object groups."""

    layout: Optional[object] = None
    lookup_calls: list[tuple[str, int]] = field(default_factory=list)

    def find_group_layout_descs(
        self, model_name: str, world_size: int
    ) -> Optional[dict[int, object]]:
        self.lookup_calls.append((model_name, world_size))
        return None if self.layout is None else {0: self.layout}

    def find_attn_desc(self, model_name: str, world_size: int) -> AttnWindowDesc:
        if self.layout is None:
            raise ValueError(f"no attention-window descriptor for {model_name!r}")
        return replace(DEFAULT_ATTN_WINDOW_DESC, world_size=world_size)

    def find_shard_replication_desc(
        self, model_name: str, world_size: int
    ) -> ShardReplicationDesc:
        if self.layout is None:
            raise ValueError(f"no shard replication descriptor for {model_name!r}")
        return ShardReplicationDesc()

    def get_token_hasher(self, model_name: str, world_size: int) -> "_FakeTokenHasher":
        return _FakeTokenHasher()


class _PrefetchHandle:
    def __init__(self, total: int) -> None:
        self.total_requested_keys = total


@dataclass
class _PrefetchStorageManager:
    submit_calls: list[dict] = field(default_factory=list)

    def submit_prefetch_task(self, spec, **_) -> _PrefetchHandle:
        keys = [key for row in spec.key_groups for key in row.keys]
        self.submit_calls.append({"keys": keys, "lock_mode": spec.lock_mode})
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
class _FakeTokenHasher:
    chunk_size: int = 4

    def compute_chunk_hashes(self, token_ids: list[int]) -> list[bytes]:
        n = len(token_ids) // self.chunk_size
        return [i.to_bytes(4, "big") for i in range(n)]


@dataclass
class _FakeContext:
    layout_desc_registry: _FakeLayoutRegistry
    storage_manager: _PrefetchStorageManager
    token_hasher: _FakeTokenHasher = field(default_factory=_FakeTokenHasher)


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
    return _FakeContext(
        layout_desc_registry=_FakeLayoutRegistry(layout=layout),
        storage_manager=_PrefetchStorageManager(),
    )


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
        assert ("m", 2) in ctx.layout_desc_registry.lookup_calls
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
        assert ("m", 2) in ctx.layout_desc_registry.lookup_calls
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

    def test_short_sequence_is_noop(self):
        client = TestClient(_make_prefetch_app(_ctx(layout=object())))
        resp = client.post("/cache/prefetches", json=_prefetch_body([1, 2]))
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


# =============================================================================
# Cache actions
# =============================================================================


_ACTION_KEY = ObjectKey(chunk_hash=b"\x01" * 4, model_name="m", kv_rank=0)
_ACTION_KEYS = [asdict(_ACTION_KEY.to_encoded_object_key())]
_DELETE = {
    "kind": "delete",
    "keys": _ACTION_KEYS,
    "location": {"tier": "l2", "index": 0, "instance": "mp"},
}
# Adapter 5 does not exist, so a valid pin there is skipped.
_PIN = {
    "kind": "pin",
    "keys": _ACTION_KEYS,
    "location": {"tier": "l2", "index": 5, "instance": "mp"},
    "pinned": True,
    "ttl_s": 30.0,
}


def _actions_client(adapter: _FakeAdapter) -> TestClient:
    app = FastAPI()
    app.include_router(cache_router)
    register_error_handlers(app)
    app.state.context = build_context(_FakeEngine(_sm_with(("s3", adapter))))
    return TestClient(app)


def test_a_delete_action_runs_before_the_response():
    adapter = _FakeAdapter()

    response = _actions_client(adapter).post(
        "/cache/actions", json={"actions": [_DELETE]}
    )

    assert (response.status_code, response.json()) == (202, {"actions": 1})
    assert adapter.delete_calls == [[_ACTION_KEY]]


@pytest.mark.parametrize(
    ("action", "status"),
    [
        (_PIN, 202),
        ({**_PIN, "location": {"tier": "l0", "index": 0, "instance": "mp"}}, 422),
        ({**_PIN, "location": {"tier": "all", "index": 0, "instance": "mp"}}, 422),
        ({**_PIN, "ttl_s": -1.0}, 422),
        ({**_PIN, "pinned": False}, 422),
        ({**_PIN, "keys": []}, 422),
        ({**_PIN, "kind": "copy"}, 422),
        (
            {
                "kind": "move",
                "keys": _ACTION_KEYS,
                "src": {"tier": "l1", "index": 0, "instance": "mp"},
                "dst": None,
                "keep_src": True,
            },
            422,
        ),
    ],
)
def test_an_invalid_action_rejects_the_whole_batch(action, status):
    adapter = _FakeAdapter()

    response = _actions_client(adapter).post(
        "/cache/actions", json={"actions": [_DELETE, action]}
    )

    assert response.status_code == status
    assert adapter.delete_calls == ([[_ACTION_KEY]] if status == 202 else [])
