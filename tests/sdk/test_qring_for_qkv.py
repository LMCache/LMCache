# SPDX-License-Identifier: Apache-2.0
"""Unit tests for staging KV and query tensors through the engine's Q ring.

A fake server keeps each chunk's object as bytes and a CPU ring. It answers
``get_q_ring`` with the ring's state and moves object bytes between its store
and the given ring pieces in the order the server's ``sdk_retrieve`` /
``sdk_store`` use: chunks in order.

Reservations are shared by every mapping of the process and keyed by the
ring's instance ID, so every fake ring takes a fresh instance ID.
"""

# Standard
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch
import itertools
import math
import threading
import time

# Third Party
import pytest
import torch

# First Party
from lmcache.sdk.wrapper import ring_mapping, ring_transfer
from lmcache.sdk.wrapper.ring_mapping import (
    RingMapping,
    RingStateError,
    check_ring_unchanged,
)
from lmcache.sdk.wrapper.ring_transfer import RingSDKTransferWrapper, SDKObjectLayout
from lmcache.v1.common.custom_types import IPCCacheServerKey, PrefetchStatus
from lmcache.v1.common.engine_dtype import KV_DTYPE_TAG_NAME
from lmcache.v1.common.token_codec import TOKEN_STRIDE
from lmcache.v1.distributed.api import get_request_tags
from lmcache.v1.transport.qstore import QRingInfo
import lmcache.sdk as sdk

CHUNK = 8
RING_LAYERS = 2
# A ring block is [4, 8] float32 per layer: 128-byte pieces.
RING_BLOCK = (4, 8)
PIECE_BYTES = 4 * 8 * 4
NUM_RING_BLOCKS = 16
Q_WIDTH = 6

_INSTANCE_IDS = itertools.count(1000)


def _done(value: object) -> SimpleNamespace:
    return SimpleNamespace(
        result=lambda timeout=None: value,
        to_device_future=lambda **_kw: SimpleNamespace(
            result=lambda timeout=None: value
        ),
    )


@pytest.fixture(autouse=True)
def cpu_device(monkeypatch: pytest.MonkeyPatch) -> None:
    """The wrappers pin work to the ring's device; here the ring is CPU."""
    backend = SimpleNamespace(
        create_event=lambda _d: object(),
        record_event=lambda _e, _s: None,
        export_event=lambda _e, _d: b"event",
    )
    device = SimpleNamespace(
        device=lambda _d: nullcontext(),
        current_stream=lambda: None,
        empty_cache=lambda: None,
    )
    monkeypatch.setattr(ring_transfer, "get_event_ipc_backend", lambda _d: backend)
    monkeypatch.setattr(ring_transfer, "torch_dev", device)
    monkeypatch.setattr(ring_mapping, "torch_dev", device)


def _kv_layout() -> SDKObjectLayout:
    """One attention object per chunk: 2 x 2 x 8 x 4 float16, 256 bytes."""
    return SDKObjectLayout(0, (2, 2, CHUNK, 4), torch.float16)


def _query_layout() -> SDKObjectLayout:
    return SDKObjectLayout(0, (1, 2, CHUNK, Q_WIDTH), torch.float32)


def _object_key(
    key: IPCCacheServerKey, prefix: bytes
) -> tuple[bytes, tuple[tuple[str, str], ...]]:
    return prefix, tuple(get_request_tags(key.request_configs).items())


class FakeServer:
    """Serves ``get_q_ring``, ``sdk_retrieve``, ``sdk_store`` and
    ``free_lookup_locks`` over one CPU ring."""

    def __init__(self, layout: SDKObjectLayout | None = None) -> None:
        self.layout = layout or _kv_layout()
        self.instance_id = next(_INSTANCE_IDS)
        self.ring = [
            torch.zeros(NUM_RING_BLOCKS, *RING_BLOCK) for _ in range(RING_LAYERS)
        ]
        self.used: list[int] = []
        self.num_alloc = 1
        # Token prefix and identity tags determine the cached object.
        self.objects: dict[tuple[bytes, tuple[tuple[str, str], ...]], torch.Tensor] = {}
        self.lookups: dict[str, int] = {}
        self.closed = False
        self.calls: list[tuple[int, int]] = []
        self.freed: list[IPCCacheServerKey] = []
        self.alloc_on_call = False
        self.fail = False

    def info(self) -> QRingInfo:
        return QRingInfo(
            instance_id=self.instance_id,
            worker_id=0,
            q_caches=[
                SimpleNamespace(to_tensor=lambda t=t: t)  # type: ignore[misc]
                for t in self.ring
            ],
            used_blocks=list(self.used),
            num_alloc=self.num_alloc,
        )

    def get_q_ring(self, model_name: str, world_size: int, engine_id=None):
        return _done([self.info()])

    def lookup(
        self, key: IPCCacheServerKey, world_size: int, engine_id: str | None = None
    ) -> SimpleNamespace:
        """Look up the contiguous prefix in the requested identity namespace."""
        hit = 0
        for end in range(CHUNK, key.end + 1, CHUNK):
            prefix = key.token_bytes[: end * TOKEN_STRIDE]
            if _object_key(key, prefix) not in self.objects:
                break
            hit = end
        self.lookups[key.request_id] = hit
        return _done(None)

    def query_prefetch_status(self, request_id: str) -> SimpleNamespace:
        """Return the lookup's completed hit length."""
        return _done(PrefetchStatus(restorable_hit_tokens=self.lookups[request_id]))

    def end_session(self, request_id: str) -> SimpleNamespace:
        """Release the lookup's session state."""
        self.lookups.pop(request_id, None)
        return _done(None)

    def close(self) -> None:
        """Record closure of the request client."""
        self.closed = True

    def sdk_retrieve(self, key, instance_id, group_ids, piece_ids, _handle):
        return _done(self._move(False, key, instance_id, group_ids, piece_ids))

    def sdk_store(self, key, instance_id, group_ids, piece_ids, _handle):
        return _done(self._move(True, key, instance_id, group_ids, piece_ids))

    def free_lookup_locks(self, key: IPCCacheServerKey, _world_size: int):
        self.freed.append(key)
        return _done(None)

    def _piece(self, piece_id: int) -> torch.Tensor:
        block, layer = divmod(piece_id, RING_LAYERS)
        return self.ring[layer][block].reshape(-1).view(torch.uint8)

    def _move(self, store, key, instance_id, group_ids, piece_ids):
        assert instance_id == self.instance_id
        assert not {p // RING_LAYERS for p in piece_ids} & set(self.used)
        self.calls.append((key.start, key.end))
        count = math.ceil(self.layout.num_bytes / PIECE_BYTES)
        objects = []
        for index, start in enumerate(range(key.start, key.end, CHUNK)):
            prefix = key.token_bytes[: (start + CHUNK) * TOKEN_STRIDE]
            ids = piece_ids[index * count : (index + 1) * count]
            objects.append((prefix, ids, self.layout.num_bytes))
        if len(group_ids) > 1:  # the recurrent object, after the last chunk
            ids = piece_ids[len(objects) * count :]
            objects.append((prefix + b"state", ids, len(ids) * PIECE_BYTES))
        for prefix, ids, num_bytes in objects:
            object_key = _object_key(key, prefix)
            if store:
                data = torch.cat([self._piece(p) for p in ids])
                self.objects[object_key] = data[:num_bytes].clone()
            else:
                data = self.objects[object_key]
                for i, piece_id in enumerate(ids):
                    segment = data[i * PIECE_BYTES : (i + 1) * PIECE_BYTES]
                    self._piece(piece_id)[: segment.numel()] = segment
        if self.alloc_on_call:
            self.num_alloc += 1
        return not self.fail


def _mapping(server: FakeServer, timeout: float = 5.0) -> RingMapping:
    mapping = RingMapping(server, "m##query", 1, timeout)  # type: ignore[arg-type]
    mapping.connect()
    return mapping


def _wrapper(server: FakeServer, writable: bool = True) -> RingSDKTransferWrapper:
    return RingSDKTransferWrapper(
        _mapping(server), server.layout, CHUNK, timeout=1.0, writable=writable
    )


def _key(
    num_tokens: int, request_configs: dict[str, object] | None = None
) -> IPCCacheServerKey:
    return IPCCacheServerKey.from_token_ids(
        "m",
        1,
        0,
        list(range(num_tokens)),
        0,
        num_tokens,
        "req",
        request_configs=request_configs,
    )


def _kv(num_tokens: int) -> torch.Tensor:
    return torch.randn(2, 2, num_tokens, 4).to(torch.float16)


def _ranges(server: FakeServer) -> list[tuple[int, int]]:
    return [(key.start, key.end) for key in server.freed]


# Ring mapping


def test_no_registered_ring_raises():
    """connect() raises when vLLM registered no Q ring for the model."""
    server = FakeServer()
    server.get_q_ring = lambda *_a: _done([])  # type: ignore[method-assign]

    with pytest.raises(RingStateError, match="no Q ring"):
        _mapping(server)


def test_free_lookup_locks_releases_the_unread_range_without_a_worker():
    """Frees only [start, end) under a worker-less key; an empty range sends nothing."""
    server = FakeServer()
    key = _key(3 * CHUNK)

    _mapping(server).free_lookup_locks(key, 8, 16)
    _mapping(server).free_lookup_locks(key, 16, 16)  # empty: nothing sent

    (freed,) = server.freed
    assert (freed.start, freed.end, freed.worker_id) == (8, 16, None)
    assert freed.token_bytes == key.token_bytes[: 16 * TOKEN_STRIDE]


def test_an_allocation_or_a_restarted_worker_fails_the_transfer():
    """The ring check fails if vLLM allocated blocks or re-registered the ring."""
    server = FakeServer()
    before = server.info()

    check_ring_unchanged(before, server.info(), "tensors")
    server.num_alloc += 1
    with pytest.raises(RingStateError, match="took Q ring blocks"):
        check_ring_unchanged(before, server.info(), "tensors")
    server.num_alloc -= 1
    server.instance_id = next(_INSTANCE_IDS)
    with pytest.raises(RingStateError, match="took Q ring blocks"):
        check_ring_unchanged(before, server.info(), "tensors")


def test_reservations_take_whole_chunks_of_disjoint_free_pieces():
    """Reservations take whole chunks of free, non-overlapping pieces only."""
    server = FakeServer()
    server.used = list(range(3, NUM_RING_BLOCKS))  # 3 free blocks: 6 pieces
    mapping = _mapping(server)

    first = mapping.reserve(pieces_per_chunk=4, max_chunks=10)
    second = mapping.reserve(pieces_per_chunk=2, max_chunks=10)

    assert (len(first.pieces), len(second.pieces)) == (4, 2)
    assert set(first.pieces) | set(second.pieces) == set(range(6))


def test_reserve_waits_for_a_release_when_no_chunk_fits():
    """reserve() blocks while another transfer holds the pieces, until it releases."""
    mapping = _mapping(FakeServer())
    whole_ring = NUM_RING_BLOCKS * RING_LAYERS
    held = mapping.reserve(pieces_per_chunk=whole_ring, max_chunks=1)
    got: list = []
    waiter = threading.Thread(
        target=lambda: got.append(mapping.reserve(pieces_per_chunk=1, max_chunks=1))
    )

    waiter.start()
    time.sleep(0.3)
    assert not got  # still waiting
    mapping.release(held)
    waiter.join(timeout=5)

    assert len(got) == 1


def test_set_max_transfers_changes_the_shared_slots():
    """Every mapping shares the transfer slots, whose count set_max_transfers sets."""
    first, second = _mapping(FakeServer()), _mapping(FakeServer())
    try:
        RingMapping.set_max_transfers(1)
        assert first.transfer_slot is second.transfer_slot
        assert first.transfer_slot.acquire(blocking=False)
        assert not second.transfer_slot.acquire(blocking=False)
        first.transfer_slot.release()
        with pytest.raises(ValueError, match="at least 1"):
            RingMapping.set_max_transfers(0)
    finally:
        RingMapping.set_max_transfers(2)


# Ring transfer


def test_kv_round_trip_avoids_the_blocks_vllm_holds():
    """Stored KV comes back unchanged, via free blocks only, with pieces released."""
    server = FakeServer()
    server.used = [0, 1, 5]
    wrapper = _wrapper(server)
    kv = _kv(3 * CHUNK)

    assert wrapper.store(_key(3 * CHUNK), 0, kv)
    back, _ = wrapper.retrieve(_key(3 * CHUNK), 0)

    assert back is not None and torch.equal(back, kv)
    assert not ring_mapping._RESERVED[server.instance_id]


def test_a_range_larger_than_the_free_blocks_is_batched():
    """A range larger than the free blocks is retrieved in several batches."""
    server = FakeServer()
    wrapper = _wrapper(server)
    kv = _kv(3 * CHUNK)
    wrapper.store(_key(3 * CHUNK), 0, kv)
    server.calls.clear()
    server.used = [b for b in range(NUM_RING_BLOCKS) if b not in (3, 7)]

    back, _ = wrapper.retrieve(_key(3 * CHUNK), 0)

    assert back is not None and torch.equal(back, kv)
    assert server.calls == [(0, 2 * CHUNK), (2 * CHUNK, 3 * CHUNK)]


def test_too_few_free_blocks_raises_and_releases_the_locks():
    """No room for one chunk raises and frees the lookup locks of the whole range."""
    server = FakeServer()
    wrapper = _wrapper(server)
    server.used = list(range(NUM_RING_BLOCKS))

    with pytest.raises(RingStateError, match="ring_blocks"):
        wrapper.retrieve(_key(CHUNK), 0)
    assert _ranges(server) == [(0, CHUNK)]


@pytest.mark.parametrize("failure", ["alloc", "fail"])
def test_a_failed_batch_releases_the_rest(failure):
    """A failed batch (vLLM allocation or server failure) frees the unread locks."""
    server = FakeServer()
    wrapper = _wrapper(server)
    wrapper.store(_key(2 * CHUNK), 0, _kv(2 * CHUNK))
    server.used = list(range(1, NUM_RING_BLOCKS))  # one chunk per batch
    server.alloc_on_call = failure == "alloc"
    server.fail = failure == "fail"

    if failure == "alloc":
        with pytest.raises(RingStateError, match="took Q ring blocks"):
            wrapper.retrieve(_key(2 * CHUNK), 0)
    else:
        assert wrapper.retrieve(_key(2 * CHUNK), 0) is None
    assert _ranges(server) == [(CHUNK, 2 * CHUNK)]


@pytest.mark.parametrize("num_tokens", [CHUNK + 1, CHUNK // 2])
def test_store_rejects_tensors_that_do_not_match_the_layout(num_tokens):
    """store() rejects tensors that are not whole chunks of the layout."""
    wrapper = _wrapper(FakeServer())

    with pytest.raises(ValueError, match="does not match"):
        wrapper.store(_key(num_tokens), 0, _kv(num_tokens))


def test_query_rows_come_back_in_token_order_and_are_read_only():
    """Query chunks come back concatenated in token order, and cannot be stored."""
    server = FakeServer(_query_layout())
    chunks = [torch.randn(1, 2, CHUNK, Q_WIDTH) for _ in range(3)]
    for index, chunk in enumerate(chunks):
        end = (index + 1) * CHUNK
        key = _key(3 * CHUNK)
        server.objects[_object_key(key, key.token_bytes[: end * TOKEN_STRIDE])] = (
            chunk.reshape(-1).view(torch.uint8)
        )
    wrapper = _wrapper(server, writable=False)

    back, _ = wrapper.retrieve(_key(3 * CHUNK), 0)

    assert back is not None and torch.equal(back, torch.cat(chunks, dim=2))
    with pytest.raises(NotImplementedError):
        wrapper.store(_key(CHUNK), 0, torch.zeros(1, 2, CHUNK, Q_WIDTH))


# Context: building the wrapper from the engine's /status.


def _connect_with_identity_metadata(
    monkeypatch: pytest.MonkeyPatch,
    server: FakeServer,
    registrations: list[tuple[str | None, dict[str, str] | None]],
    engine_id: str | None = None,
    kind: sdk.LMCacheSDKCacheKind = sdk.LMCacheSDKCacheKind.KV,
    *,
    world_sizes: list[int] | None = None,
) -> sdk.context.LMCacheSDKContext:
    """Serve the registrations and Q rings through the public connect API."""
    kv_entries = {}
    q_entries = {}
    layouts = []
    kernel = {"kernel_groups": [{"tokens_per_block": CHUNK, "slots_per_block": CHUNK}]}
    model_name = kind.server_model_name("m")
    sizes = [1] * len(registrations) if world_sizes is None else world_sizes
    for index, ((registered_id, identity_tags), world_size) in enumerate(
        zip(registrations, sizes, strict=True)
    ):
        registration = {"world_size": world_size, "engine_id": registered_id}
        entry: dict[str, object] = {
            **registration,
            "model_name": "m",
            "kv_cache_layout": kernel,
        }
        if identity_tags is not None:
            entry["cache_identity_tags"] = identity_tags
        kv_entries[str(index)] = entry
        q_entries[str(index)] = {
            **registration,
            "model_name": "m##query",
            "q_ring_layout": kernel,
        }
        layouts.append(
            {
                **registration,
                "model_name": model_name,
                "object_groups": [
                    {
                        "object_group_idx": 0,
                        "kind": "attention",
                        "num_chunks_in_sw": -1,
                        "chunk_object_shapes": [list(server.layout.shape)],
                        "chunk_object_dtypes": [str(server.layout.dtype)],
                    }
                ],
            }
        )
    responses = {
        "/config": {"mp": {"chunk_size": CHUNK}},
        "/status": {
            "cache_context_meta": kv_entries,
            "q_context_meta": q_entries,
            "object_layouts": layouts,
        },
    }

    def get(url: str, **kwargs: object) -> SimpleNamespace:
        response = responses[url.removeprefix("http://mp")]
        return SimpleNamespace(json=lambda: response, raise_for_status=lambda: None)

    monkeypatch.setattr(sdk.context.requests, "get", get)
    monkeypatch.setattr(sdk.context, "load_request_client_api_key", lambda: None)
    monkeypatch.setattr(
        sdk.context.RequestClientFactory, "create", lambda *a, **k: server
    )
    return sdk.connect(kind, "grpc://mp:5555", "http://mp", "m", engine_id=engine_id)


@pytest.mark.parametrize(
    ("registrations", "engine_id", "dtype_tag"),
    [
        ([(None, None)], None, None),
        ([(None, {KV_DTYPE_TAG_NAME: "f16"})], None, "f16"),
        (
            [("a", {KV_DTYPE_TAG_NAME: "f8pth|skip:0|auto:f16"})],
            None,
            "f8pth|skip:0|auto:f16",
        ),
        (
            [
                (None, None),
                ("a", {KV_DTYPE_TAG_NAME: "f16"}),
                ("b", {KV_DTYPE_TAG_NAME: "bf16"}),
                ("b", {KV_DTYPE_TAG_NAME: "bf16"}),
            ],
            "b",
            "bf16",
        ),
    ],
)
def test_sdk_edits_share_the_selected_engines_cache_identity(
    monkeypatch: pytest.MonkeyPatch,
    registrations: list[tuple[str | None, dict[str, str] | None]],
    engine_id: str | None,
    dtype_tag: str | None,
) -> None:
    """Find engine-prefilled KV and write the edit into the same namespace."""
    server = FakeServer()
    key = _key(CHUNK, {KV_DTYPE_TAG_NAME: dtype_tag} if dtype_tag else None)
    original = _kv(CHUNK)
    server.objects[_object_key(key, key.token_bytes)] = original.view(
        torch.uint8
    ).reshape(-1)
    tokens = list(range(CHUNK))
    edited_tokens = list(range(CHUNK, 2 * CHUNK))
    ctx = _connect_with_identity_metadata(monkeypatch, server, registrations, engine_id)
    try:
        assert ctx.lookup(tokens) == CHUNK
        result = ctx.retrieve(tokens)
        assert result is not None
        torch.testing.assert_close(result[0], original)
        assert server.freed
        assert all(
            get_request_tags(freed.request_configs)
            == get_request_tags(key.request_configs)
            for freed in server.freed
        )
        edited = original + 1
        assert ctx.store(edited, edited_tokens)
        stored_key = IPCCacheServerKey.from_token_ids(
            "m",
            1,
            0,
            edited_tokens,
            0,
            CHUNK,
            "engine",
            request_configs=key.request_configs,
        )
        assert _object_key(stored_key, stored_key.token_bytes) in server.objects
        result = ctx.retrieve(edited_tokens)
        assert result is not None
        torch.testing.assert_close(result[0], edited)
    finally:
        ctx.close()


@pytest.mark.parametrize("other_revision", [None, "rev-b"])
def test_sdk_inherits_the_pinned_revision_without_aliasing_other_kv(
    monkeypatch: pytest.MonkeyPatch,
    other_revision: str | None,
) -> None:
    """Same model and dtype can contain different KV for a pinned revision."""
    server = FakeServer()
    dtype_config = {KV_DTYPE_TAG_NAME: "f16"}
    revision_config = {**dtype_config, "lmcache.tag.revision": "rev-a"}
    other_config = dict(dtype_config)
    if other_revision is not None:
        other_config["lmcache.tag.revision"] = other_revision
    other_key = _key(CHUNK, dict(other_config))
    original = _kv(CHUNK)
    server.objects[_object_key(other_key, other_key.token_bytes)] = original.view(
        torch.uint8
    ).reshape(-1)
    ctx = _connect_with_identity_metadata(
        monkeypatch,
        server,
        [("other", other_config), ("pinned", revision_config)],
        "pinned",
    )
    tokens = list(range(CHUNK))
    try:
        assert ctx.lookup(tokens) == 0
        assert ctx.retrieve(tokens) is None
        pinned_key = _key(CHUNK, dict(revision_config))
        pinned = original + 1
        server.objects[_object_key(pinned_key, pinned_key.token_bytes)] = pinned.view(
            torch.uint8
        ).reshape(-1)
        assert ctx.lookup(tokens) == CHUNK
        result = ctx.retrieve(tokens)
        assert result is not None
        torch.testing.assert_close(result[0], pinned)
        edited_tokens = list(range(CHUNK, 2 * CHUNK))
        assert ctx.store(pinned + 1, edited_tokens)
        edited_key = IPCCacheServerKey.from_token_ids(
            "m",
            1,
            0,
            edited_tokens,
            0,
            CHUNK,
            "edited",
            request_configs=revision_config,
        )
        assert _object_key(edited_key, edited_key.token_bytes) in server.objects
        assert all(
            get_request_tags(key.request_configs) == get_request_tags(revision_config)
            for key in server.freed
        )
        with pytest.raises(sdk.context.LMCacheSDKError, match="revision"):
            ctx.retrieve(tokens, request_configs={"lmcache.tag.revision": "rev-b"})
        with pytest.raises(sdk.context.LMCacheSDKError, match="revision"):
            ctx.store(pinned, tokens, request_configs={"lmcache.tag.revision": "rev-b"})
        result = ctx.retrieve(tokens, request_configs={"lmcache.tag.revision": "rev-a"})
        assert result is not None
        torch.testing.assert_close(result[0], pinned)
        configs: dict[str, object] = {
            "lmcache.tag.project": "sdk",
            "lmcache.mp.foo": True,
        }
        assert ctx.store(pinned, tokens, request_configs=configs)
        assert configs == {"lmcache.tag.project": "sdk", "lmcache.mp.foo": True}
        result = ctx.retrieve(tokens, request_configs=configs)
        assert result is not None
        torch.testing.assert_close(result[0], pinned)
    finally:
        ctx.close()


@pytest.mark.parametrize("registered_tag", [None, "f16"])
def test_sdk_preserves_request_configs(
    monkeypatch: pytest.MonkeyPatch, registered_tag: str | None
) -> None:
    """The automatic tag merges with caller tags and legacy explicit tags work."""
    server = FakeServer()
    ctx = _connect_with_identity_metadata(
        monkeypatch,
        server,
        [("engine", {KV_DTYPE_TAG_NAME: registered_tag} if registered_tag else None)],
    )
    tokens = list(range(CHUNK))
    original = _kv(CHUNK)
    configs: dict[str, object] = {"lmcache.tag.revision": "rev-a"}
    if registered_tag is None:
        configs[KV_DTYPE_TAG_NAME] = "f16"
    before = dict(configs)
    try:
        assert ctx.store(original, tokens, request_configs=configs)
        assert configs == before
        result = ctx.retrieve(
            tokens, request_configs={**configs, KV_DTYPE_TAG_NAME: "f16"}
        )
        assert result is not None
        torch.testing.assert_close(result[0], original)
        assert ctx.lookup(tokens) == 0
    finally:
        ctx.close()


def test_sdk_rejects_explicit_conflicting_dtype_tag(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A caller cannot reinterpret the selected engine's bytes with another dtype."""
    server = FakeServer()
    ctx = _connect_with_identity_metadata(
        monkeypatch, server, [("engine", {KV_DTYPE_TAG_NAME: "f16"})]
    )
    tokens = list(range(CHUNK))
    configs: dict[str, object] = {KV_DTYPE_TAG_NAME: "bf16"}
    try:
        with pytest.raises(sdk.context.LMCacheSDKError, match="lmcache.tag.kv_dtype"):
            ctx.retrieve(tokens, request_configs=configs)
        with pytest.raises(sdk.context.LMCacheSDKError, match="lmcache.tag.kv_dtype"):
            ctx.store(_kv(CHUNK), tokens, request_configs=configs)
        assert server.objects == {} and server.calls == [] and server.lookups == {}
    finally:
        ctx.close()


@pytest.mark.parametrize("engine_id", [None, "a"])
@pytest.mark.parametrize(
    "other_tags",
    [
        {KV_DTYPE_TAG_NAME: "bf16"},
        {KV_DTYPE_TAG_NAME: "f16", "lmcache.tag.revision": "rev-b"},
        None,
    ],
)
def test_sdk_rejects_conflicting_tags_within_one_engine_group(
    monkeypatch: pytest.MonkeyPatch,
    engine_id: str | None,
    other_tags: dict[str, str] | None,
) -> None:
    """Do not guess an identity when the selected group has conflicting metadata."""
    server = FakeServer()
    with pytest.raises(
        sdk.context.LMCacheSDKError, match="conflicting KV identity tags"
    ):
        _connect_with_identity_metadata(
            monkeypatch,
            server,
            [(engine_id, {KV_DTYPE_TAG_NAME: "f16"}), (engine_id, other_tags)],
            engine_id,
        )
    assert server.closed


def test_sdk_legacy_tags_are_scoped_by_world_size(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Accept a legacy TP1 registration alongside a different TP layout."""
    server = FakeServer()
    tp1_tags = {KV_DTYPE_TAG_NAME: "f16", "lmcache.tag.revision": "rev-a"}
    tp2_tags = {KV_DTYPE_TAG_NAME: "bf16", "lmcache.tag.revision": "rev-b"}
    key = _key(CHUNK, dict(tp1_tags))
    server.objects[_object_key(key, key.token_bytes)] = (
        _kv(CHUNK).view(torch.uint8).reshape(-1)
    )
    ctx = _connect_with_identity_metadata(
        monkeypatch,
        server,
        [(None, tp1_tags), (None, tp2_tags)],
        world_sizes=[1, 2],
    )
    try:
        assert ctx.lookup(list(range(CHUNK))) == CHUNK
    finally:
        ctx.close()


def test_sdk_query_cache_keeps_its_untagged_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Query rows are stored without the engine's KV dtype tag."""
    server = FakeServer(_query_layout())
    key = _key(CHUNK)
    query = torch.randn(*server.layout.shape)
    server.objects[_object_key(key, key.token_bytes)] = query.view(torch.uint8).reshape(
        -1
    )
    ctx = _connect_with_identity_metadata(
        monkeypatch,
        server,
        [("a", {KV_DTYPE_TAG_NAME: "f16", "lmcache.tag.revision": "rev-a"})],
        kind=sdk.LMCacheSDKCacheKind.QUERY,
    )
    try:
        tokens = list(range(CHUNK))
        assert ctx.lookup(tokens) == CHUNK
        result = ctx.retrieve(tokens)
        assert result is not None
        torch.testing.assert_close(result[0], query)
    finally:
        ctx.close()


def _connect(
    world_size: int = 1,
    mutate=lambda _: None,
    kind="KV",
    server_chunk_size=CHUNK,
    **kernel_group,
):
    """Connect a bare KV context as /status would: object layouts from
    qstore's report, the kernel group from the registration's layout."""
    # First Party
    from lmcache.sdk.context import LMCacheSDKContext
    from lmcache.v1.common.cache_kind import LMCacheSDKCacheKind

    ctx = object.__new__(LMCacheSDKContext)
    ctx._kind = LMCacheSDKCacheKind[kind]
    ctx._engine_id = None
    ctx._model_name = ctx._kind.server_model_name("m")
    ctx._world_size = world_size
    ctx._chunk_size = server_chunk_size
    ctx._mq_timeout = 1.0
    ctx._mp_conf = {}
    ctx._req_client = FakeServer()  # type: ignore[assignment]
    ctx._transfer_ctx = None
    groups = [
        {
            "object_group_idx": 0,
            "kind": "attention",
            "num_chunks_in_sw": -1,
            "chunk_object_shapes": [[2, 2, CHUNK, 4]],
            "chunk_object_dtypes": ["torch.float16"],
        }
    ]
    mutate(groups)
    ctx._object_layouts = [
        {
            "model_name": ctx._model_name,
            "world_size": world_size,
            "object_groups": groups,
        }
    ]
    kernel = {"tokens_per_block": CHUNK, "slots_per_block": CHUNK, **kernel_group}
    entry = {
        "model_name": ctx._model_name,
        "world_size": world_size,
        ctx._kind.status_layout_field(): {"kernel_groups": [kernel]},
    }
    if server_chunk_size != CHUNK:
        entry["chunk_size"] = CHUNK
    ctx._engine_meta_conf = {"1": entry}
    ctx.register_caches()
    return ctx


@pytest.mark.parametrize("kind", ["KV", "QUERY"])
def test_sdk_uses_registered_chunk_size(kind: str) -> None:
    """Align to the worker's chunk even when the server default is smaller."""
    ctx = _connect(kind=kind, server_chunk_size=CHUNK // 2)
    assert ctx.chunk_size == CHUNK
    assert ctx.windowed_range(CHUNK + CHUNK // 2) == (0, CHUNK)


def test_the_context_builds_the_wrapper_from_the_reported_object_layout():
    """The context builds a writable KV wrapper from the reported object layout."""
    wrapper = _connect()._transfer_ctx

    assert isinstance(wrapper, RingSDKTransferWrapper)
    assert wrapper._writable
    assert wrapper._layout == _kv_layout()


def test_sdk_selects_the_same_engine_for_lookup_and_ring() -> None:
    """Both RPCs use the selected ID. Selection errors list only this model's IDs."""
    layout = _connect()._object_layouts[0]
    kernel = dict(tokens_per_block=CHUNK, slots_per_block=CHUNK)
    meta = dict(model_name="m", kv_cache_layout={"kernel_groups": [kernel]})
    entries = {e: dict(meta, engine_id=e) for e in ("a", "b")}
    entries["other"] = dict(meta, model_name="other", engine_id="c")
    with (
        patch.object(sdk.context.RequestClientFactory, "create") as create,
        patch.object(sdk.context.requests, "get") as get,
    ):
        client = create.return_value
        client.get_q_ring.return_value = _done([FakeServer().info()])
        get.return_value.json.return_value = dict(
            mp={"chunk_size": CHUNK},
            cache_context_meta=entries,
            object_layouts=[layout, dict(layout, engine_id="b")],
        )
        ctx = sdk.kvcache.connect("test", "http://test", "m", engine_id="b")
        ctx.maybe_submit_lookup_request("req", list(range(CHUNK)))
        client.get_q_ring.assert_called_once_with("m##query", 1, "b")
        assert client.lookup.call_args.args[-1] == "b"

        with pytest.raises(
            sdk.context.LMCacheSDKError, match="specify engine_id"
        ) as exc:
            sdk.kvcache.connect("test", "http://test", "m")
        assert "Available engine_ids: ['a', 'b']" in str(exc.value)

        with pytest.raises(
            sdk.context.LMCacheSDKError, match="engine_id='missing'"
        ) as exc:
            sdk.kvcache.connect("test", "http://test", "m", engine_id="missing")
        assert "Available engine_ids: ['a', 'b']" in str(exc.value)

        # An untagged KV registration may have no Q ring of its own.
        entries["a"].pop("engine_id")
        with pytest.raises(sdk.context.LMCacheSDKError, match="specify engine_id"):
            sdk.kvcache.connect("test", "http://test", "m")
        client.get_q_ring.assert_called_once()

        del entries["a"]
        client.reset_mock()
        ctx = sdk.kvcache.connect("test", "http://test", "m")
        ctx.maybe_submit_lookup_request("auto", list(range(CHUNK)))
        client.get_q_ring.assert_called_once_with("m##query", 1, "b")
        assert client.lookup.call_args.args[-1] == "b"


@pytest.mark.parametrize(
    ("world_size", "mutate", "kernel_group", "match"),
    [
        (2, lambda groups: None, {}, "TP 1 only"),
        (1, lambda groups: groups.clear(), {}, "no object layout"),
        (1, lambda groups: groups[0].update(kind="recurrent"), {}, "full attention"),
        (1, lambda groups: groups[0].update(num_chunks_in_sw=2), {}, "full attention"),
        (1, lambda groups: groups.append(dict(groups[0])), {}, "dense models"),
        (1, lambda groups: None, {"slots_per_block": 4}, "compressed"),
    ],
)
def test_the_context_rejects_layouts_the_sdk_cannot_serve(
    world_size, mutate, kernel_group, match
):
    """The context rejects TP > 1, missing, non-dense or compressed layouts."""
    # First Party
    from lmcache.sdk.context import LMCacheSDKError

    with pytest.raises(LMCacheSDKError, match=match):
        _connect(world_size, mutate, **kernel_group)


def test_the_query_context_reads_only_a_sliding_windows_trailing_rows():
    """vLLM's lmcache.mp.q.sw_size_tokens, as the server reports it: 12
    tokens (chunk 8) keep the last 2 chunks."""

    def windowed(groups):
        groups[0].update(
            num_chunks_in_sw=2, chunk_object_shapes=[[1, 2, CHUNK, Q_WIDTH]]
        )

    ctx = _connect(mutate=windowed, kind="QUERY")

    assert not ctx._transfer_ctx._writable
    assert ctx.windowed_range(5 * CHUNK + 3) == (3 * CHUNK, 2 * CHUNK)


# Hybrid models: attention KV plus a recurrent state (object group 1).

STATE = SDKObjectLayout(1, (1, 3, 2, 4), torch.float32)  # 3 layers, 96 bytes


def test_hybrid_round_trip_carries_the_state_with_the_last_chunk():
    """The last chunk goes in its own batch, with the recurrent object; a
    sub-paged attention layout is stored in vLLM's kernel-page order and
    comes back as true K and V."""
    layout = SDKObjectLayout(0, (2, 2, CHUNK, 4), torch.float16, CHUNK, 4)
    server = FakeServer(layout)
    wrapper = RingSDKTransferWrapper(
        _mapping(server), layout, CHUNK, timeout=1.0, recurrent=[STATE]
    )
    kv = _kv(3 * CHUNK)
    state = tuple(torch.randn(1, 2, 4) for _ in range(3))

    with pytest.raises(ValueError, match="one page per recurrent layer"):
        wrapper.store(_key(3 * CHUNK), 0, kv)
    assert wrapper.store(_key(3 * CHUNK), 0, kv, state)
    # Each layer's block bytes are kernel pages of K's 4 rows then V's 4
    # rows, which the registered view reads back as [2, CHUNK, W].
    k, v = kv[0, :, :CHUNK], kv[1, :, :CHUNK]
    pages = torch.cat(
        [torch.cat([k[:, p : p + 4], v[:, p : p + 4]], dim=1) for p in (0, 4)],
        dim=1,
    )
    expected = pages.view(2, 2, CHUNK, 4).transpose(0, 1)  # [planes, L, CHUNK, W]
    first_object = next(iter(server.objects.values()))
    assert torch.equal(first_object.view(torch.float16).view(layout.shape), expected)
    back, back_state = wrapper.retrieve(_key(3 * CHUNK), 0)

    assert torch.equal(back, kv)
    assert all(map(torch.equal, back_state, state))
    assert server.calls[-2:] == [(0, 2 * CHUNK), (2 * CHUNK, 3 * CHUNK)]


@pytest.mark.parametrize(
    ("heads", "override", "expected"),
    [("2, 4", 0, CHUNK), ("1, 8", 4, 4), ("1, 8", 0, "sdk.kernel_block_size")],
)
def test_the_attention_kernel_block_size_detects_sub_paging(heads, override, expected):
    """The model's 2 KV heads x 4 registered as is, or as one synthetic head
    of 8 (sub-paged), whose kernel page size the server must set."""
    # First Party
    from lmcache.sdk.context import LMCacheSDKError, _attention_kernel_block_size

    group = {
        "kernel_group_idx": 0,
        "tokens_per_block": CHUNK,
        "engine_kv_format": "NL_X_NB_TWO_BS_NH_HS",
        "engine_kv_concrete_shape": f"2 x [6, 2, {CHUNK}, {heads}]",
    }
    mp_conf = {
        "runtime_plugin_config": {"extra_config": {"sdk.kernel_block_size": override}}
    }
    if isinstance(expected, str):
        with pytest.raises(LMCacheSDKError, match=expected):
            _attention_kernel_block_size(group, 2, 4, mp_conf)
    else:
        assert _attention_kernel_block_size(group, 2, 4, mp_conf) == expected


def test_the_kv_context_takes_a_hybrid_layout(monkeypatch):
    # First Party
    from lmcache.sdk import context

    monkeypatch.setattr(context, "_model_kv_heads", lambda *_: (2, 4))

    def hybrid(groups):
        groups.append(
            {
                "object_group_idx": 1,
                "kind": "recurrent",
                "num_chunks_in_sw": 1,
                "chunk_object_shapes": [list(STATE.shape)],
                "chunk_object_dtypes": ["torch.float32"],
            }
        )

    ctx = _connect(
        mutate=hybrid,
        engine_kv_format="NL_X_NB_TWO_BS_NH_HS",
        engine_kv_concrete_shape=f"2 x [6, 2, {CHUNK}, 2, 4]",
    )

    assert ctx._transfer_ctx._recurrent == (STATE,)
