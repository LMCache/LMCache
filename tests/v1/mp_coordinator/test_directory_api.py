# SPDX-License-Identifier: Apache-2.0
"""Tests for the coordinator ``/directory`` REST API (cache-event
ingestion, placement lookup, and stats)."""

# Third Party
from fastapi.testclient import TestClient
import pytest

# First Party
from lmcache.v1.distributed.api import ObjectKey
from lmcache.v1.mp_coordinator.app import create_app
from lmcache.v1.mp_coordinator.config import MPCoordinatorConfig
from lmcache.v1.mp_coordinator.schemas import encode_tokens
from lmcache.v1.mp_coordinator.views.key_directory import KeyDirectory


def _client() -> TestClient:
    config = MPCoordinatorConfig(health_check_interval=0.0, eviction_check_interval=0.0)
    return TestClient(create_app(config))


def _blend_client() -> TestClient:
    """A coordinator with fragment (blend) lookup turned on."""
    config = MPCoordinatorConfig(
        health_check_interval=0.0,
        eviction_check_interval=0.0,
        enable_blend_lookup=True,
    )
    return TestClient(create_app(config))


MODEL = "m"
WORLD_SIZE = 1


def _key(
    h: str = "aa",
    model: str = MODEL,
    rank: int = 0,
    salt: str = "",
    world_size: int = WORLD_SIZE,
    tags: dict[str, str] | None = None,
) -> dict:
    """A key shaped the way a server emits one: ``kv_rank`` packs the
    parallel setup the blend namespace is derived from."""
    return {
        "chunk_hash_hex": h,
        "model_name": model,
        "kv_rank": ObjectKey.ComputeKVRank(
            world_size=world_size,
            global_rank=rank,
            local_world_size=world_size,
            local_rank=rank,
        ),
        "cache_salt": salt,
        "tags": tags or {},
    }


def _batch(
    instance_id: str = "node-a",
    incarnation: int = 1,
    seq: int = 1,
    event_type: str = "store",
    tier: str = "l1",
    backend: str = "dram",
    entries: list[dict] | None = None,
) -> dict:
    if entries is None:
        entries = [{"key": _key(), "size_bytes": 1024}]
    return {
        "instance_id": instance_id,
        "incarnation": incarnation,
        "seq": seq,
        "event_type": event_type,
        "tier": tier,
        "backend": backend,
        "entries": entries,
    }


def _post_events(client: TestClient, batches: list[dict]) -> dict:
    resp = client.post("/events", json={"batches": batches})
    assert resp.status_code == 200
    return resp.json()


def _lookup(client: TestClient, keys: list[dict]) -> dict:
    resp = client.post("/directory/lookup", json={"keys": keys})
    assert resp.status_code == 200
    return resp.json()


# -- Events + lookup ---------------------------------------------------------


def test_store_events_then_lookup():
    with _client() as client:
        data = _post_events(client, [_batch()])
        assert data == {"applied": 1, "duplicates": 0, "stale": 0}

        result = _lookup(client, [_key()])["results"]
        assert len(result) == 1
        assert result[0]["key"]["chunk_hash_hex"] == "aa"
        [placement] = result[0]["placements"]
        assert placement["instance_id"] == "node-a"
        assert placement["incarnation"] == 1
        assert placement["tier"] == "l1"
        assert placement["backend"] == "dram"
        assert placement["size_bytes"] == 1024


def test_lookup_unknown_key_returns_empty_placements():
    with _client() as client:
        result = _lookup(client, [_key(h="ff")])["results"]
        assert result[0]["key"]["chunk_hash_hex"] == "ff"
        assert result[0]["placements"] == []


def test_delete_event_removes_placement():
    with _client() as client:
        _post_events(client, [_batch(seq=1)])
        _post_events(
            client,
            [_batch(seq=2, event_type="delete", entries=[{"key": _key()}])],
        )
        result = _lookup(client, [_key()])["results"]
        assert result[0]["placements"] == []


def test_a_batch_without_dropped_events_reads_as_zero():
    """Emitters that predate the field omit it."""
    batch = _batch()
    assert "dropped_events" not in batch
    with _client() as client:
        assert _post_events(client, [batch])["applied"] == 1


def test_a_negative_dropped_events_is_rejected():
    with _client() as client:
        resp = client.post(
            "/events", json={"batches": [{**_batch(), "dropped_events": -1}]}
        )
    assert resp.status_code == 422


def test_duplicate_and_stale_batches_are_counted():
    with _client() as client:
        _post_events(client, [_batch(incarnation=2, seq=1)])
        data = _post_events(
            client,
            [
                _batch(incarnation=2, seq=1),  # replay -> duplicate
                _batch(incarnation=1, seq=9),  # pre-restart -> stale
                _batch(incarnation=2, seq=2),  # fresh -> applied
            ],
        )
        assert data == {"applied": 1, "duplicates": 1, "stale": 1}


# -- Token -> placement lookup -------------------------------------------------


def _lookup_tokens_body(
    n_tokens: int, model: str = "m", tags: dict[str, str] | None = None
) -> dict:
    return {
        "model_name": model,
        "world_size": 1,
        "token_ids": list(range(n_tokens)),
        "cache_salt": "",
        "tags": tags or {},
    }


def test_lookup_tokens_short_sequence_resolves_no_chunks():
    with _client() as client:
        resp = client.post("/directory/lookup", json=_lookup_tokens_body(10))
        assert resp.status_code == 200
        assert resp.json() == {"chunks": 0, "results": []}


def test_lookup_tokens_roundtrip():
    with _client() as client:
        # Resolve one full chunk; nothing stored yet -> empty placements.
        first = client.post("/directory/lookup", json=_lookup_tokens_body(256)).json()
        assert first["chunks"] == 1
        assert len(first["results"]) == 1
        assert first["results"][0]["placements"] == []

        # Store the exact key the resolution produced, then look up again.
        key = first["results"][0]["key"]
        _post_events(client, [_batch(entries=[{"key": key, "size_bytes": 64}])])

        second = client.post("/directory/lookup", json=_lookup_tokens_body(256)).json()
        [placement] = second["results"][0]["placements"]
        assert placement["instance_id"] == "node-a"
        assert placement["size_bytes"] == 64


def test_lookup_tokens_selects_only_the_requested_tags():
    tags = {"adapter": "A"}
    with _client() as client:
        tagged = client.post(
            "/directory/lookup", json=_lookup_tokens_body(256, tags=tags)
        ).json()
        key = tagged["results"][0]["key"]
        _post_events(client, [_batch(entries=[{"key": key, "size_bytes": 64}])])

        [tagged_result] = client.post(
            "/directory/lookup", json=_lookup_tokens_body(256, tags=tags)
        ).json()["results"]
        assert tagged_result["key"]["tags"] == tags
        assert len(tagged_result["placements"]) == 1

        [untagged_result] = client.post(
            "/directory/lookup", json=_lookup_tokens_body(256)
        ).json()["results"]
        assert untagged_result["placements"] == []


def test_lookup_tokens_invalid_model_name_is_400():
    with _client() as client:
        resp = client.post(
            "/directory/lookup", json=_lookup_tokens_body(256, model="a@b")
        )
        assert resp.status_code == 400


# -- Stats -------------------------------------------------------------------


def test_stats_reports_counts_and_per_instance_l1_keys():
    """Directory contents only — per-emitter stream state (incarnation,
    seq, gap flag) lives on the ingest gate and is not exposed here."""
    with _client() as client:
        _post_events(client, [_batch(seq=1)])
        _post_events(client, [_batch(seq=5, entries=[{"key": _key(h="bb")}])])
        _post_events(
            client,
            [_batch(seq=6, tier="l2", backend="fs", entries=[{"key": _key(h="bb")}])],
        )

        data = client.get("/directory/stats").json()
        assert data["num_keys"] == 2
        assert data["num_placements"] == 3
        # Both keys got an L1 placement from node-a; the third batch added
        # an L2 placement, which the L1 index does not count.
        assert data["l1_keys_by_instance"]["node-a"] == 2
        assert "instances" not in data


# -- Token bindings ----------------------------------------------------------


def test_store_entry_with_tokens_populates_bindings():
    with _client() as client:
        entry = {
            "key": _key(),
            "size_bytes": 1024,
            "token_ids": [1, 2, 3],
            "token_offset": 256,
        }
        data = _post_events(client, [_batch(entries=[entry])])
        assert data == {"applied": 1, "duplicates": 0, "stale": 0}

        key_directory = client.app.state.ctx.views.get(KeyDirectory)
        assert key_directory.get_token_ids([bytes.fromhex("aa")]) == [(1, 2, 3)]


def test_lookup_returns_the_chunks_token_ids():
    """The normal lookup reports content only — positions are the blend
    lookup's concern."""
    with _client() as client:
        entry = {"key": _key(), "size_bytes": 1024, "token_ids": [1, 2, 3]}
        _post_events(client, [_batch(entries=[entry])])

        resp = client.post("/directory/lookup", json={"keys": [_key()]})
        assert resp.status_code == 200
        [result] = resp.json()["results"]
        assert result["token_ids"] == [1, 2, 3]
        assert "token_offset" not in result


# -- Blend (fragment) lookup ---------------------------------------------------


def _chunk_tokens(first: int, count: int) -> list[int]:
    return list(range(first, first + count))


def _blend_lookup(
    client: TestClient,
    tokens: list[int],
    model: str = MODEL,
    salt: str = "",
    world_size: int = WORLD_SIZE,
) -> dict:
    resp = client.post(
        "/directory/blend-lookup",
        json={
            "tokens_b64": encode_tokens(tokens),
            "model_name": model,
            "cache_salt": salt,
            "world_size": world_size,
        },
    )
    assert resp.status_code == 200
    return resp.json()


def test_blend_lookup_finds_a_stored_chunk_mid_query():
    """The fragment form does not require a prefix: content is found at
    whatever offset it sits at in the query."""
    chunk_size = MPCoordinatorConfig().chunk_size
    content = _chunk_tokens(1000, chunk_size)
    with _blend_client() as client:
        entry = {
            "key": _key(),
            "size_bytes": 1024,
            "token_ids": content,
            "token_offset": 512,
        }
        _post_events(client, [_batch(entries=[entry])])

        data = _blend_lookup(client, [7, 8, 9] + content + [11, 12])

        assert data["matches"] == [{"chunk_hash": "aa", "old_st": 512, "cur_st": 3}]


def test_blend_lookup_without_a_match_is_empty():
    chunk_size = MPCoordinatorConfig().chunk_size
    with _blend_client() as client:
        data = _blend_lookup(client, _chunk_tokens(1, chunk_size + 5))
        assert data["matches"] == []


def test_blend_lookup_rejects_a_malformed_token_buffer():
    with _blend_client() as client:
        resp = client.post(
            "/directory/blend-lookup",
            json={"tokens_b64": "not!b64", "model_name": MODEL},
        )
        assert resp.status_code == 422


def test_blend_lookup_rejects_a_query_missing_its_namespace():
    """Without a model there is no namespace to scope matches to."""
    with _blend_client() as client:
        resp = client.post(
            "/directory/blend-lookup",
            json={"tokens_b64": encode_tokens([1, 2, 3])},
        )
        assert resp.status_code == 422


def test_blend_lookup_does_not_match_across_namespaces():
    """The chunk was stored by another model, so its hash expands into keys
    this caller has nothing under."""
    chunk_size = MPCoordinatorConfig().chunk_size
    content = _chunk_tokens(1000, chunk_size)
    with _blend_client() as client:
        entry = {
            "key": _key(model="other"),
            "size_bytes": 1024,
            "token_ids": content,
            "token_offset": 0,
        }
        _post_events(client, [_batch(entries=[entry])])

        assert _blend_lookup(client, content)["matches"] == []
        assert _blend_lookup(client, content, model="other")["matches"]


def test_blend_lookup_stops_matching_a_deleted_chunk():
    chunk_size = MPCoordinatorConfig().chunk_size
    content = _chunk_tokens(1000, chunk_size)
    with _blend_client() as client:
        entry = {
            "key": _key(),
            "size_bytes": 1024,
            "token_ids": content,
            "token_offset": 0,
        }
        _post_events(client, [_batch(seq=1, entries=[entry])])
        assert _blend_lookup(client, content)["matches"]

        _post_events(
            client,
            [_batch(seq=2, event_type="delete", entries=[{"key": _key()}])],
        )
        assert _blend_lookup(client, content)["matches"] == []


# -- Listing + token ids -------------------------------------------------------


def test_list_keys_endpoint_filters_and_paginates():
    with _client() as client:
        _post_events(
            client,
            [
                _batch(
                    seq=1,
                    entries=[
                        {"key": _key(h="aa"), "size_bytes": 1, "token_ids": [1, 2]},
                        {"key": _key(h="bb"), "size_bytes": 2},
                    ],
                ),
                _batch(seq=2, tier="l2", backend="fs", entries=[{"key": _key(h="aa")}]),
            ],
        )

        data = client.get("/directory/keys").json()
        assert data["total"] == 2
        by_hash = {row["key"]["chunk_hash_hex"]: row for row in data["keys"]}
        assert by_hash["aa"]["num_tokens"] == 2
        assert len(by_hash["aa"]["placements"]) == 2
        assert by_hash["bb"]["num_tokens"] == 0

        l2 = client.get("/directory/keys", params={"tier": "l2"}).json()
        assert l2["total"] == 1
        assert [p["backend"] for p in l2["keys"][0]["placements"]] == ["fs"]

        page = client.get("/directory/keys", params={"offset": 1, "limit": 1}).json()
        assert page["total"] == 2
        assert len(page["keys"]) == 1

        assert client.get("/directory/keys", params={"offset": -1}).status_code == 422


def test_list_keys_by_chunk_hash_gives_each_key_of_that_hash_with_its_placements():
    """``chunk_hash`` keeps the keys of one hash -- every rank, object group,
    world size and tenant -- each with its own placements, so a caller sees
    which key of a chunk is held where; the other filters still apply."""
    with _client() as client:
        _post_events(client, _stored_at_two_world_sizes())

        data = client.get("/directory/keys", params={"chunk_hash": "aa"}).json()

        assert data["total"] == 6
        held_at = {
            (
                ObjectKey.WorldSizeFromKVRank(row["key"]["kv_rank"]),
                row["key"]["object_group_id"],
                row["key"]["kv_rank"] & 0xFF,
                row["key"]["cache_salt"],
            ): {(p["instance_id"], p["tier"]) for p in row["placements"]}
            for row in data["keys"]
        }
        assert held_at == {
            (2, 0, 0, ""): {("node-a", "l1")},
            (2, 0, 1, ""): {("node-a", "l1"), ("node-b", "l1")},
            (2, 1, 0, ""): {("node-a", "l1")},
            (2, 1, 1, ""): {("node-a", "l1")},
            (1, 0, 0, ""): {("node-a", "l1"), ("node-a", "l2")},
            (1, 0, 0, "bob"): {("node-a", "l1")},
        }

        on_b = client.get(
            "/directory/keys", params={"chunk_hash": "aa", "instance_id": "node-b"}
        ).json()
        assert on_b["total"] == 1
        assert client.get("/directory/keys", params={"chunk_hash": "cc"}).json() == {
            "total": 0,
            "keys": [],
        }
        assert (
            client.get("/directory/keys", params={"chunk_hash": "zz"}).status_code
            == 422
        )


def _stored_at_two_world_sizes() -> list[dict]:
    """Chunk ``aa`` stored at TP=2 (both ranks, object groups 0 and 1) and
    at TP=1 on node-a's L1, plus once in L2, with rank 1 of TP=2 also on
    node-b; the same hash for another tenant; and chunk ``bb``."""
    tp2 = [
        {**_key(h="aa", rank=rank, world_size=2), "object_group_id": group}
        for group in (0, 1)
        for rank in (0, 1)
    ]
    return [
        _batch(
            seq=1,
            entries=[
                *({"key": key, "size_bytes": 10} for key in tp2),
                {"key": _key(h="aa"), "size_bytes": 5, "token_ids": [1, 2]},
                {"key": _key(h="aa", salt="bob"), "size_bytes": 5},
                {"key": _key(h="bb"), "size_bytes": 5},
            ],
        ),
        _batch(
            seq=2,
            tier="l2",
            backend="fs",
            entries=[{"key": _key(h="aa"), "size_bytes": 5}],
        ),
        _batch(
            instance_id="node-b",
            entries=[{"key": _key(h="aa", rank=1, world_size=2), "size_bytes": 10}],
        ),
    ]


def test_list_chunks_gives_one_row_per_chunk_whatever_its_keys():
    """A chunk's keys on every rank, object group and world size are one
    row, listing each place any of them is held once per world size --
    keys of one chunk may sit in different places, such as each node's
    ranks; the same hash for another tenant is another chunk. A placement's
    world size says which setup an instance can prefetch the chunk at, and
    the row's hash and those world sizes name every copy in the chunk-hash
    form, one request per world size."""
    with _client() as client:
        _post_events(client, _stored_at_two_world_sizes())

        data = client.get("/directory/chunks").json()

        assert data["total"] == 3
        rows = {(c["chunk_hash_hex"], c["cache_salt"]): c for c in data["chunks"]}
        assert set(rows) == {("aa", ""), ("aa", "bob"), ("bb", "")}
        aa = rows[("aa", "")]
        assert aa["model_name"] == MODEL
        assert aa["tags"] == {}
        assert aa["num_tokens"] == 2
        places = {
            (p["instance_id"], p["tier"], p["backend"], p["world_size"], p["shared"])
            for p in aa["placements"]
        }
        assert len(aa["placements"]) == len(places) == 4
        assert places == {
            ("node-a", "l1", "dram", 1, False),
            ("node-a", "l1", "dram", 2, False),
            ("node-a", "l2", "fs", 1, False),
            ("node-b", "l1", "dram", 2, False),
        }
        assert all(len(p) == 5 for p in aa["placements"])
        held_at = {
            (
                ObjectKey.WorldSizeFromKVRank(k["key"]["kv_rank"]),
                k["key"]["object_group_id"],
                k["key"]["kv_rank"] & 0xFF,
            ): {(p["instance_id"], p["tier"]) for p in k["placements"]}
            for k in aa["keys"]
        }
        assert len(aa["keys"]) == len(held_at) == 5
        assert held_at == {
            (2, 0, 0): {("node-a", "l1")},
            (2, 0, 1): {("node-a", "l1"), ("node-b", "l1")},
            (2, 1, 0): {("node-a", "l1")},
            (2, 1, 1): {("node-a", "l1")},
            (1, 0, 0): {("node-a", "l1"), ("node-a", "l2")},
        }
        copies = [
            result
            for world_size in sorted({p["world_size"] for p in aa["placements"]})
            for result in client.post(
                "/directory/lookup",
                json={
                    "chunk_hashes": [aa["chunk_hash_hex"]],
                    "model_name": MODEL,
                    "world_size": world_size,
                },
            ).json()["results"]
        ]
        assert len(copies) == 5


def test_list_chunks_filters_placements_and_pages_whole_chunks():
    """Filters keep only matching placements and drop chunks left with
    none; a page holds whole chunks, so paging never splits one."""
    with _client() as client:
        _post_events(client, _stored_at_two_world_sizes())

        l2 = client.get("/directory/chunks", params={"tier": "l2"}).json()
        assert l2["total"] == 1
        [row] = l2["chunks"]
        assert row["chunk_hash_hex"] == "aa"
        assert [(p["backend"], p["world_size"]) for p in row["placements"]] == [
            ("fs", 1)
        ]
        [key] = row["keys"]
        assert [p["backend"] for p in key["placements"]] == ["fs"]

        pages = [
            client.get("/directory/chunks", params={"offset": i, "limit": 1}).json()
            for i in range(3)
        ]
        assert [page["total"] for page in pages] == [3, 3, 3]
        assert [len(page["chunks"]) for page in pages] == [1, 1, 1]
        first = pages[0]["chunks"][0]
        assert (first["chunk_hash_hex"], first["cache_salt"]) == ("aa", "")
        assert len(first["placements"]) == 4
        assert client.get("/directory/chunks", params={"limit": 0}).status_code == 422


def test_list_chunks_counts_accesses_once_per_chunk():
    """A chunk's access count is its most-accessed key's: adding them would
    count one read once per rank."""
    rank0, rank1 = (_key(h="aa", rank=rank, world_size=2) for rank in (0, 1))

    def _access(seq: int, *keys: dict) -> dict:
        return _batch(
            seq=seq,
            event_type="access",
            backend="",
            entries=[{"key": key} for key in keys],
        )

    with _client() as client:
        _post_events(
            client,
            [
                _batch(seq=1, entries=[{"key": rank0}, {"key": rank1}]),
                _access(2, rank0, rank1),
                _access(3, rank0),
            ],
        )

        [row] = client.get("/directory/chunks").json()["chunks"]
        assert row["access_count"] == 2


def test_lookup_keys_form_returns_placements_and_tokens():
    with _client() as client:
        entry = {"key": _key(h="aa"), "size_bytes": 1, "token_ids": [1, 2, 3]}
        _post_events(client, [_batch(entries=[entry])])

        resp = client.post(
            "/directory/lookup", json={"keys": [_key(h="aa"), _key(h="ff")]}
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["chunks"] == 2
        results = body["results"]
        assert results[0]["token_ids"] == [1, 2, 3]
        assert len(results[0]["placements"]) == 1
        assert results[1]["token_ids"] == []  # unknown chunk
        assert results[1]["placements"] == []


def test_lookup_by_chunk_hash_reports_every_rank_and_group_of_that_chunk():
    """A chunk named by hash resolves like the token form, without its prefix:
    one result per rank, across every object group the directory holds, all
    counted as one chunk. Other chunks are left out."""
    with _client() as client:
        stored = [
            {**_key(h="aa", rank=rank, world_size=2), "object_group_id": group}
            for group in (0, 1)
            for rank in (0, 1)
        ]
        other = _key(h="bb", world_size=2)
        entries = [{"key": key, "size_bytes": 1} for key in [*stored, other]]
        _post_events(client, [_batch(entries=entries)])

        resp = client.post(
            "/directory/lookup",
            json={"chunk_hashes": ["aa"], "model_name": MODEL, "world_size": 2},
        )

        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["chunks"] == 1
        found = [
            (r["key"]["object_group_id"], r["key"]["kv_rank"]) for r in body["results"]
        ]
        assert sorted(found) == sorted(
            (key["object_group_id"], key["kv_rank"]) for key in stored
        )
        assert all(len(r["placements"]) == 1 for r in body["results"])


def test_lookup_by_chunk_hash_without_a_world_size_reports_each_stored_one():
    """Without a world size a hash resolves at each world size its chunk is
    stored at; a chunk stored nowhere has no results."""
    with _client() as client:
        stored = [
            _key(h="aa", rank=rank, world_size=world_size)
            for world_size in (1, 2)
            for rank in range(world_size)
        ]
        entries = [{"key": key, "size_bytes": 1} for key in stored]
        _post_events(client, [_batch(entries=entries)])

        resp = client.post(
            "/directory/lookup",
            json={"chunk_hashes": ["aa", "ff"], "model_name": MODEL},
        )

        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["chunks"] == 2
        assert sorted(r["key"]["kv_rank"] for r in body["results"]) == sorted(
            key["kv_rank"] for key in stored
        )


def test_lookup_and_listing_report_access_counts():
    def _access(seq: int) -> dict:
        return _batch(
            seq=seq, event_type="access", backend="", entries=[{"key": _key(h="aa")}]
        )

    with _client() as client:
        _post_events(
            client,
            [
                _batch(
                    seq=1,
                    entries=[
                        {"key": _key(h="aa"), "size_bytes": 1},
                        {"key": _key(h="bb"), "size_bytes": 1},
                    ],
                ),
                _access(seq=2),
                _access(seq=3),
            ],
        )

        results = _lookup(client, [_key(h="aa"), _key(h="bb"), _key(h="ff")])["results"]
        assert [r["access_count"] for r in results] == [2, 0, 0]

        listed = client.get("/directory/keys").json()["keys"]
        by_hash = {row["key"]["chunk_hash_hex"]: row["access_count"] for row in listed}
        assert by_hash == {"aa": 2, "bb": 0}


def test_lookup_malformed_key_is_rejected():
    with _client() as client:
        resp = client.post("/directory/lookup", json={"keys": [_key(h="zz")]})
        assert resp.status_code == 422


def test_lookup_requires_exactly_one_form():
    with _client() as client:
        both = client.post(
            "/directory/lookup",
            json={"keys": [_key()], "token_ids": [1, 2], "model_name": "m"},
        )
        assert both.status_code == 422
        neither = client.post("/directory/lookup", json={})
        assert neither.status_code == 422
        no_model = client.post("/directory/lookup", json={"token_ids": [1, 2]})
        assert no_model.status_code == 422


@pytest.mark.parametrize(
    "body",
    [
        pytest.param({"chunk_hashes": ["aa"], "world_size": 1}, id="no-model"),
        pytest.param(
            {"chunk_hashes": ["aa"], "model_name": "m", "world_size": 0},
            id="zero-world-size",
        ),
        pytest.param(
            {"chunk_hashes": ["zz"], "model_name": "m", "world_size": 1},
            id="not-hex",
        ),
        pytest.param(
            {"chunk_hashes": [""], "model_name": "m", "world_size": 1},
            id="empty-hash",
        ),
        pytest.param(
            {
                "chunk_hashes": ["aa"],
                "keys": [_key()],
                "model_name": "m",
                "world_size": 1,
            },
            id="with-keys",
        ),
        pytest.param(
            {
                "chunk_hashes": ["aa"],
                "token_ids": [1],
                "model_name": "m",
                "world_size": 1,
            },
            id="with-token-ids",
        ),
    ],
)
def test_lookup_rejects_a_malformed_chunk_hash_form(body: dict):
    """The chunk form needs model_name, a world_size given is at least 1,
    and it excludes the other forms; each hash must be non-empty hex."""
    with _client() as client:
        assert client.post("/directory/lookup", json=body).status_code == 422


# -- Request validation ------------------------------------------------------


def test_tier_all_is_rejected():
    with _client() as client:
        resp = client.post("/events", json={"batches": [_batch(tier="all")]})
        assert resp.status_code == 422


def test_seq_zero_is_rejected():
    with _client() as client:
        resp = client.post("/events", json={"batches": [_batch(seq=0)]})
        assert resp.status_code == 422


def test_malformed_key_hex_is_rejected():
    with _client() as client:
        resp = client.post(
            "/events",
            json={"batches": [_batch(entries=[{"key": _key(h="zz")}])]},
        )
        assert resp.status_code == 422


def test_stats_reports_blend_index_counts():
    """The e2e ladder needs a way to confirm the fleet index actually got
    populated from the event stream."""
    chunk_size = MPCoordinatorConfig().chunk_size
    content = _chunk_tokens(1000, chunk_size)
    with _blend_client() as client:
        assert client.get("/directory/stats").json()["blend"] == {
            "num_contents": 0,
            "num_chunks": 0,
            "num_claims": 0,
            "num_namespaces": 0,
            "table_size": 1024,
        }

        entry = {
            "key": _key(),
            "size_bytes": 1024,
            "token_ids": content,
            "token_offset": 0,
        }
        _post_events(client, [_batch(entries=[entry])])

        data = client.get("/directory/stats").json()["blend"]
        assert data["num_contents"] == 1
        assert data["num_chunks"] == 1
        assert data["num_claims"] == 1
        assert data["num_namespaces"] == 1


# -- Separate object groups --------------------------------------------------


def test_a_token_lookup_reports_every_object_group_it_is_stored_in():
    """Under --separate-object-groups a chunk is stored once per group. A
    lookup that resolved group 0 alone answered "cached" while reporting a
    fraction of what was held; it now reports every group, each with its
    own placement."""
    config = MPCoordinatorConfig(
        health_check_interval=0.0, eviction_check_interval=0.0, chunk_size=4
    )
    body = {"model_name": MODEL, "world_size": 1, "token_ids": [1, 2, 3, 4]}
    with TestClient(create_app(config)) as client:
        [group_zero] = client.post("/directory/lookup", json=body).json()["results"]
        stored = [{**group_zero["key"], "object_group_id": g} for g in (0, 1, 2)]
        _post_events(
            client,
            [_batch(entries=[{"key": key, "size_bytes": 64} for key in stored])],
        )

        results = client.post("/directory/lookup", json=body).json()

    assert results["chunks"] == 1
    assert sorted(r["key"]["object_group_id"] for r in results["results"]) == [0, 1, 2]
    assert all(r["placements"] for r in results["results"])


# -- Lookup counts -------------------------------------------------------------


def test_prefix_lookups_are_counted_in_directory_stats():
    with _client() as client:
        _post_events(client, [_batch()])
        _lookup(client, [_key("aa"), _key("bb")])

        stats = client.get("/directory/stats").json()

    prefix = stats["lookups"]["prefix"]
    assert (prefix["lookups"], prefix["chunks_requested"], prefix["chunks_found"]) == (
        1,
        2,
        1,
    )
    assert prefix["chunks_found_per_request"]["count"] == 1
    assert stats["lookups"]["non_prefix"]["lookups"] == 0
    assert stats["blend_lookup_enabled"] is False


def test_blend_lookups_are_counted_as_non_prefix():
    chunk_size = MPCoordinatorConfig().chunk_size
    content = _chunk_tokens(1000, chunk_size)
    with _blend_client() as client:
        entry = {
            "key": _key(),
            "size_bytes": 1024,
            "token_ids": content,
            "token_offset": 512,
        }
        _post_events(client, [_batch(entries=[entry])])
        _blend_lookup(client, [7, 8, 9] + content + [11, 12])

        stats = client.get("/directory/stats").json()

    non_prefix = stats["lookups"]["non_prefix"]
    assert (non_prefix["lookups"], non_prefix["chunks_requested"]) == (1, 1)
    assert non_prefix["chunks_found"] == 1
    assert stats["blend_lookup_enabled"] is True


def test_overlapping_blend_matches_count_no_more_chunks_than_requested():
    """Two stored chunks sharing tokens both match a query 1.5 chunks long:
    two matches, but they cover one chunk's worth of the query."""
    chunk_size = MPCoordinatorConfig().chunk_size
    half = chunk_size // 2
    first = _chunk_tokens(1000, chunk_size)
    second = first[half:] + _chunk_tokens(5000, half)
    with _blend_client() as client:
        entries = [
            {"key": _key("aa"), "size_bytes": 1, "token_ids": first, "token_offset": 0},
            {
                "key": _key("bb"),
                "size_bytes": 1,
                "token_ids": second,
                "token_offset": 0,
            },
        ]
        _post_events(client, [_batch(entries=entries)])
        data = _blend_lookup(client, first + second[half:])
        stats = client.get("/directory/stats").json()

    assert len(data["matches"]) == 2
    non_prefix = stats["lookups"]["non_prefix"]
    assert (non_prefix["chunks_requested"], non_prefix["chunks_found"]) == (1, 1)
