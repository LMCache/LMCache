# SPDX-License-Identifier: Apache-2.0
"""Tests for the coordinator ``/cache/*`` REST API (warm-prefetch dispatch).

Quota writes, usage events, and status reads moved to the ``/quota`` group --
see ``test_quota_api.py``.
"""

# Standard
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import replace
import json

# Third Party
from fastapi.testclient import TestClient
import httpx
import pytest

# First Party
from lmcache.v1.distributed.api import ObjectKey, Tier
from lmcache.v1.mp_coordinator.api import (
    CacheEventBatch,
    CacheEventEntry,
    CacheEventType,
)
from lmcache.v1.mp_coordinator.app import create_app
from lmcache.v1.mp_coordinator.config import MPCoordinatorConfig
from lmcache.v1.mp_coordinator.controllers import eviction_http_api
from lmcache.v1.mp_coordinator.controllers.eviction_controller import (
    FleetEvictionController,
)
from lmcache.v1.mp_coordinator.controllers.prefetch_manager import PrefetchManager
from lmcache.v1.multiprocess.cache_control.key_resolver import (
    MAX_KEYS_PER_REQUEST,
    hash_token_ids,
    resolve_chunk_object_keys,
)


def _client() -> TestClient:
    config = MPCoordinatorConfig(health_check_interval=0.0, eviction_check_interval=0.0)
    return TestClient(create_app(config))


# -- Prefetch dispatch -------------------------------------------------------


def _prefetch_body(
    instance_id: str, salt: str = "alice", tags: dict[str, str] | None = None
) -> dict:
    return {
        "instance_id": instance_id,
        "model_name": "m",
        "world_size": 1,
        "token_ids": [1, 2, 3, 4],
        "cache_salt": salt,
        "tags": tags or {},
    }


def _mock_mp_server(expected_tags: dict[str, str] | None = None) -> httpx.AsyncClient:
    """An outbound client that emulates the target MP server's prefetch API."""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/cache/prefetches":
            if expected_tags is not None:
                assert json.loads(request.content)["tags"] == expected_tags
            return httpx.Response(
                202, json={"request_id": "abc", "chunks": 2, "status": "submitted"}
            )
        if request.method == "GET" and request.url.path == "/cache/prefetches/abc":
            return httpx.Response(
                200, json={"status": "completed", "found_keys": 2, "total_keys": 2}
            )
        return httpx.Response(404, json={"detail": "not found"})

    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def test_prefetch_unknown_instance_returns_404():
    """Targeting an unregistered instance must 404 (before any dispatch)."""
    with _client() as client:
        resp = client.post("/cache/prefetches", json=_prefetch_body("does-not-exist"))
        assert resp.status_code == 404
        prefetch = client.app.state.ctx.controllers.get(PrefetchManager)
        assert prefetch.stats().requests_submitted["unknown_server"] == 1


def test_prefetch_submit_then_status_proxy():
    """A registered target: submit relays the server's request_id, and the
    status GET proxies the server's completion body."""
    with _client() as client:
        client.post(
            "/instances",
            json={"instance_id": "mp-1", "ip": "127.0.0.1", "http_port": 8080},
        )
        # Replace the lifespan's real outbound client with a mock MP server.
        tags = {"adapter": "A"}
        client.app.state.outbound_client = _mock_mp_server(tags)

        resp = client.post("/cache/prefetches", json=_prefetch_body("mp-1", tags=tags))
        assert resp.status_code == 200, resp.text
        assert resp.json() == {
            "instance_id": "mp-1",
            "request_id": "abc",
            "chunks": 2,
            "status": "submitted",
        }

        status = client.get("/cache/prefetches/mp-1/abc")
        assert status.status_code == 200, status.text
        assert status.json() == {
            "status": "completed",
            "found_keys": 2,
            "total_keys": 2,
        }


def test_prefetch_by_keys_forwards_only_the_keys():
    """The keys form reaches the server as keys alone: forwarding the empty
    token fields too would let a server without the keys form read the
    request as a sub-chunk sequence and answer noop."""
    forwarded: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        forwarded.append(json.loads(request.content))
        return httpx.Response(
            202, json={"request_id": "abc", "chunks": 1, "status": "submitted"}
        )

    with _pin_client() as client:
        client.post(
            "/instances",
            json={"instance_id": "mp-1", "ip": "127.0.0.1", "http_port": 8080},
        )
        client.app.state.outbound_client = httpx.AsyncClient(
            transport=httpx.MockTransport(handler)
        )
        key = _wire_key(_resolve(client.app.state.ctx)[1])

        resp = client.post(
            "/cache/prefetches", json={"instance_id": "mp-1", "keys": [key]}
        )

        assert resp.status_code == 200, resp.text
        assert resp.json() == {
            "instance_id": "mp-1",
            "request_id": "abc",
            "chunks": 1,
            "status": "submitted",
        }
        assert forwarded == [{"keys": [key]}]


@pytest.mark.parametrize(
    "second_key",
    [
        pytest.param("other-world-size", id="keys-of-two-setups"),
        pytest.param("no-world-size", id="kv-rank-without-world-size"),
    ],
)
def test_prefetch_by_keys_rejects_keys_no_single_setup_holds(second_key: str):
    """One prefetch warms one model's layout, so its keys must share model,
    world size, salt and tags, and their kv_rank must pack a world size.
    That is the caller's error, a 422 here, not a 502 relayed from the node."""
    with _pin_client() as client:
        ctx = client.app.state.ctx
        first = _resolve(ctx)[0]
        if second_key == "other-world-size":
            second = resolve_chunk_object_keys(
                hash_token_ids(ctx.token_hasher, TOKENS), "m", 2, "alice"
            )[0][0]
        else:
            second = replace(first, identity=replace(first.identity, kv_rank=0))

        resp = client.post(
            "/cache/prefetches",
            json={
                "instance_id": "mp-1",
                "keys": [_wire_key(first), _wire_key(second)],
            },
        )

        assert resp.status_code == 422, resp.text


def test_prefetch_status_unknown_instance_returns_404():
    """Status for an unregistered instance must 404."""
    with _client() as client:
        resp = client.get("/cache/prefetches/does-not-exist/abc")
        assert resp.status_code == 404


# -- Pin / unpin (coordinator-side L2 pin) -----------------------------------


def _pin_client() -> TestClient:
    """A coordinator with a small chunk_size so short token sequences resolve."""
    config = MPCoordinatorConfig(
        health_check_interval=0.0, eviction_check_interval=0.0, chunk_size=4
    )
    return TestClient(create_app(config))


def _pin_body(salt: str = "alice", tags: dict[str, str] | None = None) -> dict:
    return {
        "model_name": "m",
        "world_size": 1,
        "token_ids": [1, 2, 3, 4, 5, 6, 7, 8],
        "cache_salt": salt,
        "tags": tags or {},
    }


def _resolve(
    ctx, salt: str = "alice", tags: dict[str, str] | None = None
) -> list[ObjectKey]:
    """Resolve the pin body's keys the same way the handler will."""
    keys, _ = resolve_chunk_object_keys(
        hash_token_ids(ctx.token_hasher, [1, 2, 3, 4, 5, 6, 7, 8]),
        "m",
        1,
        salt,
        tags=tags,
    )
    return keys


def _wire_key(key: ObjectKey) -> dict:
    """A key's JSON wire form, as the pin listing returns it."""
    encoded = key.to_encoded_object_key()
    return {
        "chunk_hash_hex": encoded.chunk_hash_hex,
        "model_name": encoded.model_name,
        "kv_rank": encoded.kv_rank,
        "object_group_id": encoded.object_group_id,
        "cache_salt": encoded.cache_salt,
        "tags": dict(encoded.tags),
    }


def test_pin_then_unpin_tracks_l2_eviction():
    """Pin excludes the resolved keys from L2 eviction; unpin restores them."""
    with _pin_client() as client:
        ctx = client.app.state.ctx
        eviction = ctx.controllers.get(FleetEvictionController)
        keys = _resolve(ctx)
        assert keys  # 2 chunks x world_size 1

        # Arm allowlist enforcement (unquota'd salts are exempt until the
        # default limit is set), then track the keys in the L2 eviction LRU
        # with no quota (evict-all), so the plan would evict them unless
        # pinned.
        assert (
            client.put("/quota/config", json={"default_limit_gb": 0}).status_code == 200
        )
        for seq, k in enumerate(keys, start=1):
            ctx.event_gate.ingest(
                CacheEventBatch(
                    instance_id="mp-1",
                    incarnation=1,
                    seq=seq,
                    event_type=CacheEventType.STORE,
                    tier=Tier.L2,
                    backend="fs",
                    entries=[
                        CacheEventEntry(key=k.to_encoded_object_key(), size_bytes=1000)
                    ],
                )
            )
        assert eviction.compute_eviction_plan()["alice"]

        resp = client.post("/cache/pins", json=_pin_body())
        assert resp.status_code == 200, resp.text
        assert resp.json() == {
            "requested": 2,
            "affected": len(keys),
            "status": "pinned",
        }
        # Pinned: the keys drop out of the eviction plan.
        assert eviction.compute_eviction_plan() == {}

        resp = client.request("DELETE", "/cache/pins", json=_pin_body())
        assert resp.status_code == 200, resp.text
        assert resp.json() == {
            "requested": 2,
            "affected": len(keys),
            "status": "unpinned",
        }
        # Unpinned: the keys are eligible for eviction again.
        assert eviction.compute_eviction_plan()["alice"]


def test_pin_short_sequence_is_noop():
    """A sub-chunk sequence resolves to no keys (affected 0)."""
    with _pin_client() as client:
        body = {
            "model_name": "m",
            "world_size": 1,
            "token_ids": [1, 2],
            "cache_salt": "",
        }
        resp = client.post("/cache/pins", json=body)
        assert resp.status_code == 200, resp.text
        assert resp.json() == {"requested": 0, "affected": 0, "status": "pinned"}


def test_pin_invalid_cache_salt_returns_400():
    """An invalid cache_salt (forbidden char) is a 400."""
    with _pin_client() as client:
        resp = client.post("/cache/pins", json=_pin_body(salt="bad@salt"))
        assert resp.status_code == 400


def test_pin_and_unpin_select_only_the_requested_tags():
    tags_a = {"adapter": "A"}
    tags_b = {"adapter": "B"}
    with _pin_client() as client:
        assert (
            client.post("/cache/pins", json=_pin_body(tags=tags_a)).status_code == 200
        )
        pins = client.get("/cache/pins").json()["pins"]
        assert len(pins) == 2
        listed_tags = {tuple(sorted(pin["key"]["tags"].items())) for pin in pins}
        assert listed_tags == {tuple(sorted(tags_a.items()))}

        response = client.request("DELETE", "/cache/pins", json=_pin_body(tags=tags_b))
        assert response.json()["affected"] == 2
        assert client.get("/cache/pins").json()["total"] == 2

        response = client.request("DELETE", "/cache/pins", json=_pin_body(tags=tags_a))
        assert response.json()["affected"] == 2
        assert client.get("/cache/pins").json()["total"] == 0


def test_pin_by_keys_pins_only_the_named_mid_prompt_chunk():
    """The keys form pins exactly the keys given -- here the second chunk of
    a prompt without its prefix chunk -- and unpin by keys releases them."""
    with _pin_client() as client:
        ctx = client.app.state.ctx
        second_chunk = _resolve(ctx)[1]
        body = {"keys": [_wire_key(second_chunk)]}

        resp = client.post("/cache/pins", json=body)
        assert resp.status_code == 200, resp.text
        assert resp.json() == {"requested": 1, "affected": 1, "status": "pinned"}
        pins = client.get("/cache/pins").json()["pins"]
        assert [p["key"]["chunk_hash_hex"] for p in pins] == [
            second_chunk.chunk_hash.hex()
        ]

        resp = client.request("DELETE", "/cache/pins", json=body)
        assert resp.status_code == 200, resp.text
        assert resp.json() == {"requested": 1, "affected": 1, "status": "unpinned"}
        assert client.get("/cache/pins").json() == {"total": 0, "pins": []}


@pytest.mark.parametrize(
    "body",
    [
        pytest.param({"model_name": "m", "world_size": 1}, id="neither-form"),
        pytest.param({"token_ids": [1, 2, 3, 4]}, id="tokens-without-model"),
        pytest.param(
            {"model_name": "m", "token_ids": [1, 2, 3, 4]},
            id="tokens-without-world-size",
        ),
        pytest.param("both-forms", id="both-forms"),
        pytest.param("too-many-keys", id="too-many-keys"),
        pytest.param(
            {"chunk_hashes": ["aa"], "world_size": 1}, id="chunk-hashes-without-model"
        ),
        pytest.param(
            {"chunk_hashes": ["aa"], "model_name": "m", "world_size": 0},
            id="chunk-hashes-with-zero-world-size",
        ),
        pytest.param(
            {"chunk_hashes": ["zz"], "model_name": "m", "world_size": 1},
            id="chunk-hash-not-hex",
        ),
        pytest.param(
            {"chunk_hashes": [""], "model_name": "m", "world_size": 1},
            id="empty-chunk-hash",
        ),
        pytest.param("keys-and-chunk-hashes", id="keys-and-chunk-hashes"),
        pytest.param("key-without-world-size", id="key-without-world-size"),
        pytest.param("too-many-chunk-hashes", id="too-many-chunk-hashes"),
    ],
)
@pytest.mark.parametrize(
    "method, path",
    [
        ("POST", "/cache/pins"),
        ("DELETE", "/cache/pins"),
        ("POST", "/cache/delete"),
        ("POST", "/cache/prefetches"),
    ],
)
def test_key_controls_reject_request_without_exactly_one_form(
    method: str, path: str, body: dict | str
):
    """Pin, delete and prefetch bodies carry exactly one of keys / token_ids /
    chunk_hashes; the tokens and chunk-hash forms need model_name, the tokens
    form a world_size -- a defaulted one would resolve another parallel
    setup's keys and report success -- and a world_size given is at least 1;
    each hash is non-empty hex, each key's kv_rank packs a world size, and the
    keys and chunk-hash forms are capped at MAX_KEYS_PER_REQUEST. Anything
    else is a 422."""
    with _pin_client() as client:
        key = _wire_key(_resolve(client.app.state.ctx)[0])
        if body == "both-forms":
            body = {**_pin_body(), "keys": [key]}
        elif body == "too-many-keys":
            body = {"keys": [key] * (MAX_KEYS_PER_REQUEST + 1)}
        elif body == "key-without-world-size":
            body = {"keys": [{**key, "kv_rank": 0}]}
        elif body == "keys-and-chunk-hashes":
            body = {
                "keys": [key],
                "chunk_hashes": ["aa"],
                "model_name": "m",
                "world_size": 1,
            }
        elif body == "too-many-chunk-hashes":
            body = {
                "chunk_hashes": ["aa"] * (MAX_KEYS_PER_REQUEST + 1),
                "model_name": "m",
                "world_size": 1,
            }
        assert isinstance(body, dict)
        request_body = {**body, "instance_id": "mp-1"}
        assert client.request(method, path, json=request_body).status_code == 422


def test_list_pins_empty_table():
    """No pins yet: an empty page with total 0, not a 404."""
    with _pin_client() as client:
        resp = client.get("/cache/pins")
        assert resp.status_code == 200, resp.text
        assert resp.json() == {"total": 0, "pins": []}


def test_list_pins_shows_pinned_keys_with_counts():
    """GET lists every key the POSTs resolved to, with the wire form of the
    key and a pin count that tracks repeated POSTs and DELETEs."""
    with _pin_client() as client:
        ctx = client.app.state.ctx
        keys = _resolve(ctx)
        assert client.post("/cache/pins", json=_pin_body()).status_code == 200
        assert client.post("/cache/pins", json=_pin_body()).status_code == 200

        resp = client.get("/cache/pins")
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["total"] == len(keys)
        assert body["pins"] == [
            {
                "key": {
                    "chunk_hash_hex": k.chunk_hash.hex(),
                    "model_name": "m",
                    "kv_rank": k.kv_rank,
                    "object_group_id": 0,
                    "cache_salt": "alice",
                    "tags": {},
                },
                "pin_count": 2,
            }
            for k in keys
        ]

        client.request("DELETE", "/cache/pins", json=_pin_body())
        counts = {p["pin_count"] for p in client.get("/cache/pins").json()["pins"]}
        assert counts == {1}

        client.request("DELETE", "/cache/pins", json=_pin_body())
        assert client.get("/cache/pins").json() == {"total": 0, "pins": []}


def test_list_pins_filters_by_cache_salt_and_model():
    """cache_salt and model_name narrow the listing; total follows the filter."""
    with _pin_client() as client:
        ctx = client.app.state.ctx
        alice = _resolve(ctx, "alice")
        bob = _resolve(ctx, "bob")
        client.post("/cache/pins", json=_pin_body("alice"))
        client.post("/cache/pins", json=_pin_body("bob"))

        body = client.get("/cache/pins", params={"cache_salt": "bob"}).json()
        assert body["total"] == len(bob)
        assert {p["key"]["cache_salt"] for p in body["pins"]} == {"bob"}

        body = client.get("/cache/pins", params={"model_name": "m"}).json()
        assert body["total"] == len(alice) + len(bob)

        body = client.get("/cache/pins", params={"model_name": "other"}).json()
        assert body == {"total": 0, "pins": []}


def test_list_pins_pages_and_validates_bounds():
    """offset/limit page the filtered set; out-of-range values are a 422."""
    with _pin_client() as client:
        ctx = client.app.state.ctx
        alice = _resolve(ctx, "alice")
        bob = _resolve(ctx, "bob")
        client.post("/cache/pins", json=_pin_body("alice"))
        client.post("/cache/pins", json=_pin_body("bob"))
        expected = [k.chunk_hash.hex() for k in alice + bob]

        first = client.get("/cache/pins", params={"offset": 0, "limit": 1}).json()
        second = client.get("/cache/pins", params={"offset": 1, "limit": 10}).json()
        assert first["total"] == second["total"] == len(expected)
        listed = [p["key"]["chunk_hash_hex"] for p in first["pins"] + second["pins"]]
        assert listed == expected

        assert client.get("/cache/pins", params={"offset": -1}).status_code == 422
        assert client.get("/cache/pins", params={"limit": 0}).status_code == 422
        assert client.get("/cache/pins", params={"limit": 10001}).status_code == 422


# -- Delete dispatch (coordinator resolves; key-addressed L1 + L2 to the node) --


def _delete_client(extra_config: Mapping[str, object] | None = None) -> TestClient:
    """A coordinator with a small chunk_size so short token sequences resolve."""
    config = MPCoordinatorConfig(
        health_check_interval=0.0,
        eviction_check_interval=0.0,
        chunk_size=4,
        extra_config=extra_config or {},
    )
    return TestClient(create_app(config))


def _delete_body(
    instance_id: str,
    salt: str = "alice",
    tier: str = "all",
    force: bool = False,
    tags: dict[str, str] | None = None,
) -> dict:
    return {
        "instance_id": instance_id,
        "model_name": "m",
        "world_size": 1,
        "token_ids": [1, 2, 3, 4, 5, 6, 7, 8],
        "cache_salt": salt,
        "tags": tags or {},
        "tier": tier,
        "force": force,
    }


def _resolve_delete(
    ctx, salt: str = "alice", tags: dict[str, str] | None = None
) -> list[ObjectKey]:
    """Resolve the delete body's keys the same way the handler will."""
    keys, _ = resolve_chunk_object_keys(
        hash_token_ids(ctx.token_hasher, [1, 2, 3, 4, 5, 6, 7, 8]),
        "m",
        1,
        salt,
        tags=tags,
    )
    return keys


def _mock_delete_server(deletes: list) -> httpx.AsyncClient:
    """Emulate the node's unified key-addressed delete (``DELETE /cache/objects``).

    Records each request body ``{keys, tier, force}`` so tests can assert the
    coordinator's single-call dispatch and pin filtering, and reports the keys
    deleted: both tiers for ``all`` (n L1 + n L2), one tier otherwise.
    """
    # Standard
    import json as _json

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/cache/objects" and request.method == "DELETE":
            body = _json.loads(request.content.decode())
            deletes.append(body)
            n = len(body["keys"])
            deleted = n * (2 if body.get("tier") == "all" else 1)
            return httpx.Response(
                200, json={"deleted": deleted, "skipped": 0, "ok": True}
            )
        return httpx.Response(404, json={"detail": "not found"})

    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def test_delete_unknown_instance_returns_404():
    """Targeting an unregistered instance must 404 (before any dispatch)."""
    with _delete_client() as client:
        resp = client.post("/cache/delete", json=_delete_body("does-not-exist"))
        assert resp.status_code == 404


def test_delete_short_sequence_is_noop():
    """A sub-chunk sequence resolves to nothing and dispatches no delete."""
    deletes: list = []
    with _delete_client() as client:
        client.post(
            "/instances",
            json={"instance_id": "mp-1", "ip": "127.0.0.1", "http_port": 8080},
        )
        client.app.state.outbound_client = _mock_delete_server(deletes)

        body = _delete_body("mp-1")
        body["token_ids"] = [1, 2]  # shorter than one chunk (chunk_size=4)
        resp = client.post("/cache/delete", json=body)
        assert resp.status_code == 200, resp.text
        assert resp.json() == {
            "instance_id": "mp-1",
            "requested": 0,
            "affected": 0,
            "skipped": 0,
            "status": "noop",
        }
        assert deletes == []


def test_delete_invalid_cache_salt_returns_400():
    """A bad cache_salt fails resolution on the coordinator with a 400."""
    with _delete_client() as client:
        client.post(
            "/instances",
            json={"instance_id": "mp-1", "ip": "127.0.0.1", "http_port": 8080},
        )
        resp = client.post("/cache/delete", json=_delete_body("mp-1", salt="bad@salt"))
        assert resp.status_code == 400


def test_delete_all_tier_single_call_both_tiers():
    """tier=all issues one DELETE /cache/objects that removes L1 and L2."""
    deletes: list = []
    with _delete_client() as client:
        client.post(
            "/instances",
            json={"instance_id": "mp-1", "ip": "127.0.0.1", "http_port": 8080},
        )
        ctx = client.app.state.ctx
        client.app.state.outbound_client = _mock_delete_server(deletes)
        n = len(_resolve_delete(ctx))
        assert n >= 1

        resp = client.post("/cache/delete", json=_delete_body("mp-1"))
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["requested"] == 2  # 2 chunks (chunk_size=4, 8 tokens)
        assert body["affected"] == 2 * n  # n L1 + n L2
        assert body["skipped"] == 0
        # Exactly one node call, carrying tier=all and every resolved key.
        assert len(deletes) == 1
        assert deletes[0]["tier"] == "all"
        assert deletes[0]["force"] is False
        assert len(deletes[0]["keys"]) == n


def test_delete_dispatch_preserves_matching_tags():
    deletes: list = []
    tags = {"adapter": "A"}
    with _registered_delete_client(
        deletes, {"token_delete_optional_tags": ["adapter"]}
    ) as client:
        ctx = client.app.state.ctx
        _store(ctx, _resolve_delete(ctx, tags={"adapter": "B"}))

        response = client.post(
            "/cache/delete", json=_delete_body("mp-1", tier="l2", tags=tags)
        )

        assert response.status_code == 200, response.text
        assert {tuple(sorted(key["tags"].items())) for key in deletes[0]["keys"]} == {
            tuple(sorted(tags.items()))
        }


@pytest.mark.parametrize("tags", [{"": "bad"}, {"adapter": 1}, {"adapter": None}])
@pytest.mark.parametrize(
    "path", ["/directory/lookup", "/cache/pins", "/cache/delete", "/cache/prefetches"]
)
def test_token_controls_reject_invalid_matching_tags(path: str, tags: dict) -> None:
    body = {
        **_pin_body(),
        "instance_id": "mp-1",
        "tags": tags,
    }
    with _pin_client() as client:
        response = client.post(path, json=body)
        assert response.status_code == 422, response.text


def test_delete_non_force_holds_back_l2_pinned_key():
    """Non-force delete drops an L2-pinned key from the (single) delete set."""
    deletes: list = []
    with _delete_client() as client:
        client.post(
            "/instances",
            json={"instance_id": "mp-1", "ip": "127.0.0.1", "http_port": 8080},
        )
        ctx = client.app.state.ctx
        eviction = ctx.controllers.get(FleetEvictionController)
        client.app.state.outbound_client = _mock_delete_server(deletes)
        keys = _resolve_delete(ctx)
        eviction.pin([keys[0]])  # protect one key at L2

        resp = client.post("/cache/delete", json=_delete_body("mp-1"))
        assert resp.status_code == 200, resp.text
        # The pinned key is reported skipped and never dispatched (retained).
        assert resp.json()["skipped"] == 1
        assert len(deletes) == 1
        assert len(deletes[0]["keys"]) == len(keys) - 1
        # The pin survives (non-force does not drop it).
        assert eviction.filter_unpinned([keys[0]]) == []


def test_delete_force_removes_and_drops_l2_pin():
    """Force delete removes even an L2-pinned key and purges the pin."""
    deletes: list = []
    with _delete_client() as client:
        client.post(
            "/instances",
            json={"instance_id": "mp-1", "ip": "127.0.0.1", "http_port": 8080},
        )
        ctx = client.app.state.ctx
        eviction = ctx.controllers.get(FleetEvictionController)
        client.app.state.outbound_client = _mock_delete_server(deletes)
        keys = _resolve_delete(ctx)
        eviction.pin([keys[0]])

        resp = client.post("/cache/delete", json=_delete_body("mp-1", force=True))
        assert resp.status_code == 200, resp.text
        # Force dispatched every key despite the pin...
        assert len(deletes) == 1
        assert deletes[0]["force"] is True
        assert len(deletes[0]["keys"]) == len(keys)
        assert resp.json()["skipped"] == 0
        # ...and the coordinator dropped the L2 pin.
        assert eviction.filter_unpinned([keys[0]]) == [keys[0]]


def test_delete_force_keeps_the_pin_when_its_removal_cannot_be_saved(tmp_path):
    """The server's delete cannot be undone, so a forced delete whose pin
    removal fails to save keeps the pin, and says both things in its 503."""
    deletes: list = []
    (tmp_path / "blocker").write_text("")  # metadata cannot be written under it
    config = MPCoordinatorConfig(
        health_check_interval=0.0,
        eviction_check_interval=0.0,
        chunk_size=4,
        metadata_path=str(tmp_path / "blocker" / "metadata.json"),
    )
    with TestClient(create_app(config)) as client:
        client.post(
            "/instances",
            json={"instance_id": "mp-1", "ip": "127.0.0.1", "http_port": 8080},
        )
        ctx = client.app.state.ctx
        eviction = ctx.controllers.get(FleetEvictionController)
        client.app.state.outbound_client = _mock_delete_server(deletes)
        keys = _resolve_delete(ctx)
        eviction.pin([keys[0]])

        resp = client.post("/cache/delete", json=_delete_body("mp-1", force=True))

        assert resp.status_code == 503
        assert "deleted on 'mp-1'" in resp.json()["detail"]
        # The delete itself went out...
        assert len(deletes) == 1
        # ...but the pin stays, matching the document on disk.
        assert eviction.filter_unpinned([keys[0]]) == []


def test_delete_l1_tier_ignores_l2_pins():
    """tier=l1 dispatches with tier=l1 and does not filter or drop L2 pins."""
    deletes: list = []
    with _delete_client() as client:
        client.post(
            "/instances",
            json={"instance_id": "mp-1", "ip": "127.0.0.1", "http_port": 8080},
        )
        ctx = client.app.state.ctx
        eviction = ctx.controllers.get(FleetEvictionController)
        client.app.state.outbound_client = _mock_delete_server(deletes)
        keys = _resolve_delete(ctx)
        eviction.pin([keys[0]])

        resp = client.post("/cache/delete", json=_delete_body("mp-1", tier="l1"))
        assert resp.status_code == 200, resp.text
        # tier=l1 does not consult L2 pins: every key is dispatched.
        assert len(deletes) == 1
        assert deletes[0]["tier"] == "l1"
        assert len(deletes[0]["keys"]) == len(keys)
        assert resp.json()["affected"] == len(keys)  # L1 only
        assert eviction.filter_unpinned([keys[0]]) == []  # pin untouched


def test_delete_server_unreachable_returns_502():
    """A transport error talking to the MP server surfaces as 502."""

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("boom")

    with _delete_client() as client:
        client.post(
            "/instances",
            json={"instance_id": "mp-1", "ip": "127.0.0.1", "http_port": 8080},
        )
        client.app.state.outbound_client = httpx.AsyncClient(
            transport=httpx.MockTransport(handler)
        )
        resp = client.post("/cache/delete", json=_delete_body("mp-1"))
        assert resp.status_code == 502


# -- Separate object groups --------------------------------------------------
#
# Under --separate-object-groups a chunk is stored once per object group.
# Token-addressed operations resolve group 0; pins reach the other groups by
# matching regardless of group, and deletes by expanding through what the
# directory holds.

GROUPS = (0, 1, 2)
TOKENS = [1, 2, 3, 4, 5, 6, 7, 8]
OTHER = [11, 12, 13, 14, 15, 16, 17, 18]


def _keys_in_groups(ctx, tokens=TOKENS, salt="alice", groups=GROUPS):
    """The keys a fleet with separate object groups stores for ``tokens``."""
    keys, _ = resolve_chunk_object_keys(
        hash_token_ids(ctx.token_hasher, tokens), "m", 1, salt
    )
    return [replace(key, object_group_id=g) for g in groups for key in keys]


def _store(ctx, keys, tier=Tier.L2, first_seq=1, instance_id="mp-1"):
    for seq, key in enumerate(keys, start=first_seq):
        ctx.event_gate.ingest(
            CacheEventBatch(
                instance_id=instance_id,
                incarnation=1,
                seq=seq,
                event_type=CacheEventType.STORE,
                tier=tier,
                backend="fs" if tier == Tier.L2 else "dram",
                entries=[
                    CacheEventEntry(key=key.to_encoded_object_key(), size_bytes=1000)
                ],
            )
        )
    return first_seq + len(keys)


def test_a_pin_protects_every_object_group_of_its_content():
    with _pin_client() as client:
        ctx = client.app.state.ctx
        eviction = ctx.controllers.get(FleetEvictionController)
        keys = _keys_in_groups(ctx)
        client.put("/quota/config", json={"default_limit_gb": 0})
        _store(ctx, keys)
        assert set(eviction.compute_eviction_plan()["alice"]) == set(keys)

        client.post("/cache/pins", json=_pin_body())

        assert eviction.compute_eviction_plan() == {}


def test_a_pin_taken_before_any_content_is_stored_covers_every_group():
    """Nothing about the model is known when the pin is taken; matching
    regardless of group still covers whatever groups the content lands in.
    Unpinned content alongside shows the pressure is real."""
    with _pin_client() as client:
        ctx = client.app.state.ctx
        eviction = ctx.controllers.get(FleetEvictionController)
        client.put("/quota/config", json={"default_limit_gb": 0})

        client.post("/cache/pins", json=_pin_body())
        pinned = _keys_in_groups(ctx)
        loose = _keys_in_groups(ctx, tokens=OTHER)
        _store(ctx, pinned + loose)

        assert set(eviction.compute_eviction_plan()["alice"]) == set(loose)


def test_unpinning_releases_every_object_group():
    with _pin_client() as client:
        ctx = client.app.state.ctx
        eviction = ctx.controllers.get(FleetEvictionController)
        keys = _keys_in_groups(ctx)
        client.put("/quota/config", json={"default_limit_gb": 0})
        _store(ctx, keys)
        client.post("/cache/pins", json=_pin_body())
        assert eviction.compute_eviction_plan() == {}  # every group was held

        client.request("DELETE", "/cache/pins", json=_pin_body())

        assert set(eviction.compute_eviction_plan()["alice"]) == set(keys)


def test_a_pin_is_listed_once_per_chunk_not_once_per_group():
    """A pin is on content, so the table holds one entry per (chunk, rank)
    however many groups that content is stored in."""
    with _pin_client() as client:
        ctx = client.app.state.ctx
        _store(ctx, _keys_in_groups(ctx))

        pinned = client.post("/cache/pins", json=_pin_body()).json()
        listed = client.get("/cache/pins").json()

        assert pinned["affected"] == len(_resolve(ctx))
        assert listed["total"] == len(_resolve(ctx))
        assert {p["key"]["object_group_id"] for p in listed["pins"]} == {0}


def test_a_model_without_separate_groups_pins_exactly_as_before():
    with _pin_client() as client:
        ctx = client.app.state.ctx
        resp = client.post("/cache/pins", json=_pin_body())
        assert resp.json()["affected"] == len(_resolve(ctx))


@contextmanager
def _registered_delete_client(
    deletes: list, extra_config: Mapping[str, object] | None = None
) -> Iterator[TestClient]:
    with _delete_client(extra_config) as client:
        client.post(
            "/instances",
            json={"instance_id": "mp-1", "ip": "127.0.0.1", "http_port": 8080},
        )
        client.app.state.outbound_client = _mock_delete_server(deletes)
        yield client


@pytest.mark.parametrize(
    ("override", "expected"),
    [(None, {"base", "variant"}), ([], {"base"}), (["encoding"], {"base", "encoded"})],
)
def test_token_delete_optional_tag_overrides(
    override: list[str] | None, expected: set[str]
) -> None:
    deletes: list[dict[str, object]] = []
    with _registered_delete_client(
        deletes, {"token_delete_optional_tags": ["variant"]}
    ) as client:
        ctx = client.app.state.ctx
        tags = {"revision": "r1"}
        variants = {
            "base": _resolve_delete(ctx, tags=tags)[0],
            "variant": _resolve_delete(ctx, tags={**tags, "variant": "a"})[0],
            "encoded": _resolve_delete(ctx, tags={**tags, "encoding": "packed"})[0],
        }
        other_salt = _resolve_delete(ctx, salt="bob", tags={**tags, "variant": "a"})[0]
        _store(ctx, [*variants.values(), other_salt])
        body = _delete_body("mp-1", tier="l2", tags=tags)
        body["token_ids"] = TOKENS[:4]
        if override is not None:
            body["optional_tags"] = override

        response = client.post("/cache/delete", json=body)

    assert response.status_code == 200, response.text
    [call] = deletes
    assert call["keys"] == [_wire_key(variants[name]) for name in sorted(expected)]


@pytest.mark.parametrize("form", ["tokens", "keys", "chunk_hashes"])
def test_delete_rejects_invalid_optional_tags(form: str) -> None:
    """Optional tags name tags a token-form delete may omit; the keys and
    chunk-hash forms name their tags exactly, so the field is refused there
    rather than ignored."""
    deletes: list[dict[str, object]] = []
    with _registered_delete_client(deletes) as client:
        key = _resolve_delete(client.app.state.ctx)[0]
        body: dict[str, object]
        if form == "keys":
            body = {
                "instance_id": "mp-1",
                "keys": [_wire_key(key)],
                "optional_tags": [],
            }
        elif form == "chunk_hashes":
            body = {
                "instance_id": "mp-1",
                "chunk_hashes": [key.chunk_hash.hex()],
                "model_name": "m",
                "world_size": 1,
                "optional_tags": [],
            }
        else:
            body = {**_delete_body("mp-1"), "optional_tags": [""]}
        response = client.post("/cache/delete", json=body)
    assert response.status_code == 422
    assert "optional_tags" in response.text
    assert not deletes


def test_invalid_token_delete_default() -> None:
    with pytest.raises(ValueError, match="token_delete_optional_tags"):
        _delete_client({"token_delete_optional_tags": "variant"})


def test_a_delete_reaches_every_object_group():
    deletes: list = []
    with _registered_delete_client(deletes) as client:
        ctx = client.app.state.ctx
        keys = _keys_in_groups(ctx)
        _store(ctx, keys)

        resp = client.post("/cache/delete", json=_delete_body("mp-1", tier="l2"))

        assert resp.status_code == 200, resp.text
        [call] = deletes
        assert {k["object_group_id"] for k in call["keys"]} == set(GROUPS)
        assert len(call["keys"]) == len(keys)


def test_a_delete_by_key_removes_only_that_chunk_in_every_group():
    """The keys form names one mid-prompt chunk; the delete reaches it in
    every object group it is stored in, once per key even when the caller
    passes the chunk's key in several groups (as the directory lists it),
    and leaves the prefix chunk alone."""
    deletes: list = []
    with _registered_delete_client(
        deletes, {"token_delete_optional_tags": ["variant"]}
    ) as client:
        ctx = client.app.state.ctx
        second_chunk = _resolve(ctx)[1]
        tagged = ObjectKey(
            identity=replace(second_chunk.identity, tags={"variant": "a"})
        )
        _store(ctx, [*_keys_in_groups(ctx), tagged])
        keys_in_two_groups = [replace(second_chunk, object_group_id=g) for g in (0, 1)]

        resp = client.post(
            "/cache/delete",
            json={
                "instance_id": "mp-1",
                "keys": [_wire_key(k) for k in keys_in_two_groups],
            },
        )

        assert resp.status_code == 200, resp.text
        assert resp.json()["requested"] == 1  # one chunk, named twice
        [call] = deletes
        assert {k["chunk_hash_hex"] for k in call["keys"]} == {
            second_chunk.chunk_hash.hex()
        }
        assert sorted(k["object_group_id"] for k in call["keys"]) == list(GROUPS)
        assert all(not key["tags"] for key in call["keys"])


def test_a_delete_by_key_reaches_every_rank_of_the_chunk():
    """With TP=2 the directory lists one key per rank; deleting the one a
    lookup returned must remove the chunk on both ranks, or it stays
    half-present and unusable. Another parallel setup's copy is left."""
    deletes: list = []
    with _registered_delete_client(deletes) as client:
        ctx = client.app.state.ctx
        tp2, _ = resolve_chunk_object_keys(
            hash_token_ids(ctx.token_hasher, TOKENS), "m", 2, "alice"
        )
        tp1 = _resolve(ctx)
        _store(ctx, tp2 + tp1)
        second_chunk_rank0 = tp2[2]

        resp = client.post(
            "/cache/delete",
            json={"instance_id": "mp-1", "keys": [_wire_key(second_chunk_rank0)]},
        )

        assert resp.status_code == 200, resp.text
        [call] = deletes
        assert sorted(k["kv_rank"] for k in call["keys"]) == sorted(
            key.kv_rank for key in tp2[2:]
        )
        assert {k["chunk_hash_hex"] for k in call["keys"]} == {
            second_chunk_rank0.chunk_hash.hex()
        }


def test_a_pin_by_key_holds_back_every_rank_from_a_delete_by_key():
    """At TP=2, pinning a chunk's rank-0 key covers both ranks, so a non-force
    delete by the same key sends nothing rather than deleting rank 1 and
    leaving a pinned, unusable chunk. Unpinning by the other rank's key
    releases it."""
    deletes: list = []
    with _registered_delete_client(deletes) as client:
        ctx = client.app.state.ctx
        tp2, _ = resolve_chunk_object_keys(
            hash_token_ids(ctx.token_hasher, TOKENS), "m", 2, "alice"
        )
        _store(ctx, tp2)
        rank0, rank1 = _wire_key(tp2[2]), _wire_key(tp2[3])
        delete_body = {"instance_id": "mp-1", "keys": [rank0]}
        assert client.post("/cache/pins", json={"keys": [rank0]}).status_code == 200

        resp = client.post("/cache/delete", json=delete_body)

        assert resp.status_code == 200, resp.text
        assert resp.json() == {
            "instance_id": "mp-1",
            "requested": 1,
            "affected": 0,
            "skipped": 2,
            "status": "deleted",
        }
        assert deletes == []

        unpin = client.request("DELETE", "/cache/pins", json={"keys": [rank1]})
        assert unpin.status_code == 200, unpin.text
        assert client.post("/cache/delete", json=delete_body).status_code == 200
        [call] = deletes
        assert sorted(k["kv_rank"] for k in call["keys"]) == sorted(
            key.kv_rank for key in tp2[2:]
        )


def _chunk_body(chunk_hashes: list[bytes], world_size: int = 2, **extra) -> dict:
    """A chunk-hash form body for the TP=2 setup these tests store."""
    return {
        "chunk_hashes": [h.hex() for h in chunk_hashes],
        "model_name": "m",
        "world_size": world_size,
        "cache_salt": "alice",
        **extra,
    }


def test_a_chunk_hash_pins_its_mid_prompt_chunk_on_every_rank():
    """At TP=2 a hash names the second chunk without its prefix: the pin covers
    both ranks, so a non-force delete by hash holds both back, and naming the
    hash twice counts one chunk. Unpinning by hash releases it."""
    deletes: list = []
    with _registered_delete_client(deletes) as client:
        ctx = client.app.state.ctx
        tp2, _ = resolve_chunk_object_keys(
            hash_token_ids(ctx.token_hasher, TOKENS), "m", 2, "alice"
        )
        _store(ctx, tp2)
        second = tp2[2].chunk_hash
        pin_body = _chunk_body([second, second])

        pinned = client.post("/cache/pins", json=pin_body)

        assert pinned.status_code == 200, pinned.text
        assert pinned.json() == {"requested": 1, "affected": 2, "status": "pinned"}
        listed = client.get("/cache/pins").json()["pins"]
        assert [p["key"]["chunk_hash_hex"] for p in listed] == [second.hex()]
        held = client.post(
            "/cache/delete", json=_chunk_body([second], instance_id="mp-1")
        )
        assert held.json()["skipped"] == 2
        assert deletes == []

        unpinned = client.request("DELETE", "/cache/pins", json=pin_body)

        assert unpinned.json() == {"requested": 1, "affected": 2, "status": "unpinned"}
        assert client.get("/cache/pins").json() == {"total": 0, "pins": []}


def test_a_delete_by_chunk_hash_reaches_only_that_chunk_of_the_named_setup():
    """The delete reaches every rank and object group the named chunk is
    stored in, and leaves the prefix chunk and another world size's copy."""
    deletes: list = []
    with _registered_delete_client(deletes) as client:
        ctx = client.app.state.ctx
        tp2, _ = resolve_chunk_object_keys(
            hash_token_ids(ctx.token_hasher, TOKENS), "m", 2, "alice"
        )
        tp2_in_groups = [replace(k, object_group_id=g) for g in (0, 1) for k in tp2]
        _store(ctx, tp2_in_groups + _resolve(ctx))
        second = tp2[2].chunk_hash

        resp = client.post(
            "/cache/delete",
            json=_chunk_body([second], instance_id="mp-1", tier="l2"),
        )

        assert resp.status_code == 200, resp.text
        assert resp.json()["requested"] == 1
        [call] = deletes
        sent = {
            (k["chunk_hash_hex"], k["kv_rank"], k["object_group_id"])
            for k in call["keys"]
        }
        assert sent == {
            (k.chunk_hash.hex(), k.kv_rank, k.object_group_id)
            for k in tp2_in_groups
            if k.chunk_hash == second
        }


def _stored_in_two_setups(ctx) -> tuple[list[ObjectKey], list[ObjectKey]]:
    """Store TOKENS at TP=1 and TP=2 (two object groups each) on mp-1; return
    the stored keys and the copies of the second chunk among them."""
    tp1, _ = resolve_chunk_object_keys(
        hash_token_ids(ctx.token_hasher, TOKENS), "m", 1, "alice"
    )
    tp2, _ = resolve_chunk_object_keys(
        hash_token_ids(ctx.token_hasher, TOKENS), "m", 2, "alice"
    )
    stored = [
        replace(k, identity=replace(k.identity, object_group_id=g))
        for g in (0, 1)
        for k in tp1 + tp2
    ]
    _store(ctx, stored)
    second = tp1[1].chunk_hash
    return stored, [k for k in stored if k.chunk_hash == second]


def _no_world_size_body(chunk_hash: bytes, **extra) -> dict:
    """A chunk-hash body that names no world size."""
    return {
        "chunk_hashes": [chunk_hash.hex()],
        "model_name": "m",
        "cache_salt": "alice",
        **extra,
    }


def test_a_chunk_hash_pin_without_a_world_size_pins_each_stored_world_size():
    """Without a world size the hash is pinned in each world size its chunk
    is stored at, as one pin per world size would be: eviction and a
    non-force delete keep every copy, and an unpin the same way releases
    them."""
    deletes: list = []
    with _registered_delete_client(deletes) as client:
        ctx = client.app.state.ctx
        eviction = ctx.controllers.get(FleetEvictionController)
        client.put("/quota/config", json={"default_limit_gb": 0})
        stored, second_chunk = _stored_in_two_setups(ctx)
        body = _no_world_size_body(second_chunk[0].chunk_hash)

        pinned = client.post("/cache/pins", json=body)

        assert pinned.status_code == 200, pinned.text
        assert pinned.json() == {"requested": 1, "affected": 3, "status": "pinned"}
        assert set(eviction.compute_eviction_plan()["alice"]) == set(stored) - set(
            second_chunk
        )
        held = client.post(
            "/cache/delete", json={**body, "instance_id": "mp-1", "tier": "l2"}
        )
        assert held.json()["skipped"] == len(second_chunk)
        assert deletes == []

        unpinned = client.request("DELETE", "/cache/pins", json=body)

        assert unpinned.json() == {"requested": 1, "affected": 3, "status": "unpinned"}
        assert set(eviction.compute_eviction_plan()["alice"]) == set(stored)


def test_a_chunk_hash_pin_without_a_world_size_of_a_chunk_stored_nowhere_pins_nothing():
    """With no stored copy there is no world size to pin in."""
    with _pin_client() as client:
        resp = client.post("/cache/pins", json=_no_world_size_body(b"\x01" * 8))

        assert resp.json() == {"requested": 1, "affected": 0, "status": "pinned"}
        assert client.get("/cache/pins").json() == {"total": 0, "pins": []}


def test_a_delete_by_chunk_hash_without_a_world_size_reaches_each_stored_world_size():
    deletes: list = []
    with _registered_delete_client(deletes) as client:
        ctx = client.app.state.ctx
        _, second_chunk = _stored_in_two_setups(ctx)
        body = _no_world_size_body(
            second_chunk[0].chunk_hash, instance_id="mp-1", tier="l2"
        )

        resp = client.post("/cache/delete", json=body)

        assert resp.status_code == 200, resp.text
        assert resp.json()["requested"] == 1
        [call] = deletes
        assert sorted(
            (k["kv_rank"], k["object_group_id"]) for k in call["keys"]
        ) == sorted((k.kv_rank, k.object_group_id) for k in second_chunk)


def _prefetch_without_world_size(
    world_sizes_on_target: tuple[int, ...], other_instance: bool = False
) -> tuple[httpx.Response, list[dict]]:
    """Store TOKENS on the prefetch target mp-1 at each of
    ``world_sizes_on_target`` (or on mp-2 alone when ``other_instance``), then
    prefetch the second chunk on mp-1 by hash with no world size."""
    forwarded: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        forwarded.append(json.loads(request.content))
        return httpx.Response(
            202, json={"request_id": "abc", "chunks": 1, "status": "submitted"}
        )

    with _pin_client() as client:
        ctx = client.app.state.ctx
        client.post(
            "/instances",
            json={"instance_id": "mp-1", "ip": "127.0.0.1", "http_port": 8080},
        )
        client.app.state.outbound_client = httpx.AsyncClient(
            transport=httpx.MockTransport(handler)
        )
        seq = 1
        for world_size in world_sizes_on_target:
            keys, _ = resolve_chunk_object_keys(
                hash_token_ids(ctx.token_hasher, TOKENS), "m", world_size, "alice"
            )
            seq = _store(
                ctx,
                keys,
                first_seq=seq,
                instance_id="mp-2" if other_instance else "mp-1",
            )
        second = keys[-1].chunk_hash
        resp = client.post(
            "/cache/prefetches",
            json=_no_world_size_body(second, instance_id="mp-1"),
        )
    return resp, forwarded


def test_a_prefetch_by_chunk_hash_without_a_world_size_uses_the_targets_one():
    """The target stored the chunk at one world size, so it has that layout:
    the prefetch goes out as that world size's rank-0 key."""
    resp, forwarded = _prefetch_without_world_size((2,))

    assert resp.status_code == 200, resp.text
    [sent] = forwarded
    assert [k["kv_rank"] for k in sent["keys"]] == [ObjectKey.ComputeKVRank(2, 0, 2, 0)]


@pytest.mark.parametrize(
    "world_sizes, other_instance",
    [
        pytest.param((1, 2), False, id="target-holds-two-world-sizes"),
        pytest.param((2,), True, id="only-another-instance-holds-it"),
    ],
)
def test_a_prefetch_by_chunk_hash_without_a_world_size_needs_exactly_one(
    world_sizes, other_instance
):
    """A prefetch warms one layout; without exactly one world size the
    target stored the chunks at, the caller must name it."""
    resp, forwarded = _prefetch_without_world_size(world_sizes, other_instance)

    assert resp.status_code == 422, resp.text
    assert "world_size" in resp.json()["detail"]
    assert forwarded == []


def test_prefetch_by_chunk_hash_forwards_each_chunk_once_as_a_key():
    """The target warms a chunk by key, so the coordinator forwards each
    distinct hash once, in order, as a key of the named setup."""
    forwarded: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        forwarded.append(json.loads(request.content))
        return httpx.Response(
            202, json={"request_id": "abc", "chunks": 2, "status": "submitted"}
        )

    with _pin_client() as client:
        client.post(
            "/instances",
            json={"instance_id": "mp-1", "ip": "127.0.0.1", "http_port": 8080},
        )
        client.app.state.outbound_client = httpx.AsyncClient(
            transport=httpx.MockTransport(handler)
        )
        first, second = b"\x01" * 8, b"\x02" * 8
        body = _chunk_body(
            [second, first, second], instance_id="mp-1", tags={"adapter": "A"}
        )

        resp = client.post("/cache/prefetches", json=body)

        assert resp.status_code == 200, resp.text
        assert resp.json()["chunks"] == 2
        [sent] = forwarded
        assert list(sent) == ["keys"]
        assert [k["chunk_hash_hex"] for k in sent["keys"]] == [
            second.hex(),
            first.hex(),
        ]
        for key in sent["keys"]:
            assert key["model_name"] == "m"
            assert key["cache_salt"] == "alice"
            assert key["tags"] == {"adapter": "A"}
            assert ObjectKey.WorldSizeFromKVRank(key["kv_rank"]) == 2


@pytest.mark.parametrize(
    "method, path",
    [
        ("POST", "/cache/pins"),
        ("DELETE", "/cache/pins"),
        ("POST", "/cache/delete"),
        ("POST", "/cache/prefetches"),
        ("POST", "/directory/lookup"),
    ],
)
def test_a_chunk_hash_form_with_an_invalid_cache_salt_is_a_400(method, path):
    with _registered_delete_client([]) as client:
        body = {**_chunk_body([b"\x01"]), "cache_salt": "bad@salt"}
        resp = client.request(method, path, json={**body, "instance_id": "mp-1"})
        assert resp.status_code == 400, resp.text


def test_an_expanded_delete_is_sent_in_node_sized_batches(monkeypatch):
    """Expansion across groups and ranks can outgrow the node's per-request
    limit, so the delete goes out in batches of at most MAX_DELETE_BATCH keys
    and the reply adds the batches up."""
    monkeypatch.setattr(eviction_http_api, "MAX_DELETE_BATCH", 4)
    deletes: list = []
    with _registered_delete_client(deletes) as client:
        ctx = client.app.state.ctx
        keys = _keys_in_groups(ctx)
        _store(ctx, keys)

        resp = client.post("/cache/delete", json=_delete_body("mp-1", tier="l2"))

        assert resp.status_code == 200, resp.text
        assert [len(call["keys"]) for call in deletes] == [4, 2]
        assert resp.json()["affected"] == len(keys)


def test_a_failed_batch_reports_what_earlier_batches_deleted(monkeypatch):
    """Earlier batches cannot be undone, so a node failure on a later one is
    a 502 that says how many keys were already removed."""
    monkeypatch.setattr(eviction_http_api, "MAX_DELETE_BATCH", 4)
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        keys = json.loads(request.content)["keys"]
        calls.append(len(keys))
        if len(calls) > 1:
            return httpx.Response(500, json={"detail": "boom"})
        return httpx.Response(200, json={"deleted": len(keys), "skipped": 0})

    with _delete_client() as client:
        client.post(
            "/instances",
            json={"instance_id": "mp-1", "ip": "127.0.0.1", "http_port": 8080},
        )
        client.app.state.outbound_client = httpx.AsyncClient(
            transport=httpx.MockTransport(handler)
        )
        _store(client.app.state.ctx, _keys_in_groups(client.app.state.ctx))

        resp = client.post("/cache/delete", json=_delete_body("mp-1", tier="l2"))

        assert resp.status_code == 502
        assert "after 4 keys were deleted" in resp.json()["detail"]
        assert calls == [4, 2]


def test_a_delete_sends_only_the_groups_the_chunk_is_stored_in():
    """Expanded from what the directory holds, so a chunk in two groups is
    deleted in two groups -- nothing is sent for a group it is not in."""
    deletes: list = []
    with _registered_delete_client(deletes) as client:
        ctx = client.app.state.ctx
        _store(ctx, _keys_in_groups(ctx, groups=(0, 1)))

        client.post("/cache/delete", json=_delete_body("mp-1", tier="l2"))

        [call] = deletes
        assert {k["object_group_id"] for k in call["keys"]} == {0, 1}
        assert len(call["keys"]) == 2 * len(_resolve(ctx))


def test_a_non_force_delete_holds_back_every_group_of_pinned_content():
    deletes: list = []
    with _registered_delete_client(deletes) as client:
        ctx = client.app.state.ctx
        keys = _keys_in_groups(ctx)
        _store(ctx, keys)
        client.post("/cache/pins", json=_pin_body())

        resp = client.post("/cache/delete", json=_delete_body("mp-1", tier="l2"))

        assert deletes == []  # every group was pinned, so nothing was sent
        assert resp.json()["skipped"] == len(keys)
