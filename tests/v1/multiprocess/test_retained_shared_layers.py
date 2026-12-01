# SPDX-License-Identifier: Apache-2.0
"""CPU ownership tests for retained STORE using counted mapping leases."""

# Standard
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import threading

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.common.token_codec import pack_token_ids
from lmcache.v1.distributed.api import ObjectKey
from lmcache.v1.multiprocess.retained_views import RetainedStore, encode_key


class CountingWrapper:
    def __init__(self, tensor, layer):
        self.tensor = tensor
        self.layer = layer
        self.opens = self.closes = 0

    def acquire_mapping_lease(self):
        self.opens += 1
        return SimpleNamespace(
            tensor=self.tensor,
            creation_id="source",
            export_id=str(self.layer),
            alloc_size=self.tensor.untyped_storage().nbytes(),
            alloc_offset=0,
            close=self.close,
        )

    def close(self):
        self.closes += 1
        assert self.closes <= self.opens, "mapping lease closed twice"


@pytest.fixture
def source():
    # The transport constructor binds a Unix socket, reads Linux /proc and
    # requires the private benchmark fixture. Exercise its in-memory state
    # machine with real ObjectKeys, token encoding, condition and BF16 views.
    store = RetainedStore.__new__(RetainedStore)
    store.cv = threading.Condition()
    store.tokens = pack_token_ids(range(4096))
    store.entries = {}
    store.chunks = {}
    store.readers = Counter()
    store.dropping = set()
    store.active = {}
    store.paused = store.sealed = store.zero = False
    store.pause_after = store.source_context = None
    store.event = lambda *args, **kwargs: None

    # Each physical page has a known value. Broadcast spatial axes keep the
    # fixture small while preserving real as_strided/permute/index semantics.
    pages = torch.arange(257).to(torch.bfloat16).reshape(257, 1, 1, 1)
    tensors = [pages.clone().expand(-1, 16, 8, 256) for _ in range(36)]
    wrappers = [CountingWrapper(t, i) for i, t in enumerate(tensors)]
    ctx = SimpleNamespace(
        _kv_wrappers=wrappers,
        kv_tensors=tensors,
        get_engine_kv_format=lambda group: "NL_X_NB_BS_NH_CS",
        device="cpu",
        stream=None,
    )
    store.register(ctx, 42)
    backend = SimpleNamespace(
        import_event=lambda h, d: h,
        synchronize_event=lambda e, d: None,
        create_event=lambda d: object(),
        record_event=lambda e, s: None,
        export_event=lambda e, d: b"ack",
    )
    keys = [
        ObjectKey(chunk_hash=bytes([i]), model_name="cpu", kv_rank=0, cache_salt="run")
        for i in range(16)
    ]

    def publish(first=0, stop=16, blocks=None):
        request = SimpleNamespace(
            world_size=1,
            worker_id=0,
            start=256 * first,
            end=256 * stop,
            token_bytes=store.tokens,
            request_id="seed",
        )
        if blocks is None:
            blocks = list(range(1 + 16 * first, 1 + 16 * stop))
        return store.publish(
            42, ctx, backend, object(), request, keys[first:stop], [blocks], 256
        )

    return store, ctx, wrappers, keys, publish


def test_complete_prefix_shares_leases_until_final_reader(source, monkeypatch):
    store, ctx, wrappers, keys, publish = source
    assert publish() == (b"ack", True, [True] * 16)
    assert publish() == (b"ack", True, [True] * 16)  # Idempotent repeated STORE.
    assert all(w.opens == 1 and w.closes == 0 for w in wrappers)
    for i, key in enumerate(keys):
        with store.acquire(key) as entry:
            assert entry.index == i
            assert entry.blocks == tuple(range(16 * i + 1, 16 * i + 17))
            assert entry.descriptor()["key"] == encode_key(key)
            assert [entry.planes(layer).data_ptr() for layer in range(36)] == [
                w.tensor.data_ptr() for w in wrappers
            ]

    assert store.retire(ctx) == 42
    for key in keys[:-1]:  # Drop the creator key first.
        assert store.control({"op": "drop", "key": encode_key(key)}) == 1
        with pytest.raises(KeyError):
            with store.acquire(key):
                pytest.fail("removed key admitted a reader")
        assert all(w.closes == 0 for w in wrappers)

    key = keys[-1]
    waiting = threading.Event()
    original_wait = store.cv.wait

    def observe_wait(timeout=None):
        waiting.set()
        return original_wait(timeout)

    monkeypatch.setattr(store.cv, "wait", observe_wait)
    with ThreadPoolExecutor(1) as pool:
        with store.acquire(key) as reader:
            drop = pool.submit(store.control, {"op": "drop", "key": encode_key(key)})
            assert waiting.wait(timeout=5), "drop never waited for the reader"
            assert not store.contains(key)
            assert not drop.done()
            assert all(w.closes == 0 for w in wrappers)
            assert reader.planes(35)[1, reader.blocks[0], 0, 0, 0].item() == 241
        assert drop.result(timeout=5) == 1
    assert all(w.opens == w.closes == 1 for w in wrappers)
    assert store.control({"op": "drop"}) == 0


def test_failed_first_capture_rolls_back_and_can_retry(source, monkeypatch):
    store, _, wrappers, keys, publish = source

    def fail():
        raise RuntimeError("injected mapping failure")

    with monkeypatch.context() as patch:
        patch.setattr(wrappers[7], "acquire_mapping_lease", fail)
        with pytest.raises(RuntimeError, match="injected mapping failure"):
            publish(0, 1)
    assert not store.contains(keys[0])
    assert all(w.opens == w.closes == 1 for w in wrappers[:7])
    assert all(w.opens == w.closes == 0 for w in wrappers[7:])
    assert publish(0, 1) == (b"ack", True, [True])
    assert store.control({"op": "drop"}) == 1
    assert all(w.opens == w.closes for w in wrappers)


def test_later_invalid_chunk_keeps_committed_mappings(source):
    store, ctx, wrappers, keys, publish = source
    # One layer is shorter; later STORE must use the minimum layer capacity.
    ctx.kv_tensors[-1] = wrappers[-1].tensor = ctx.kv_tensors[-1][:32]
    assert publish(0, 1) == (b"ack", True, [True])
    with pytest.raises(ValueError, match="invalid source block"):
        publish(1, 2)
    assert not store.contains(keys[1])
    with store.acquire(keys[0]) as reader:
        assert reader.planes(35)[0, reader.blocks[-1], 0, 0, 0].item() == 16
    assert all(w.opens == 1 and w.closes == 0 for w in wrappers)
    assert store.control({"op": "drop"}) == 1
    assert all(w.closes == 1 for w in wrappers)


def test_interrupted_publication_keeps_only_committed_prefix(source):
    store, ctx, wrappers, keys, publish = source
    store.pause_after = 5
    with ThreadPoolExecutor(1) as pool:
        task = pool.submit(publish)
        try:
            with store.cv:
                assert store.cv.wait_for(lambda: store.paused, timeout=5)
                assert [store.contains(k) for k in keys] == [True] * 5 + [False] * 11
        finally:
            store.retire(ctx)
        assert task.result(timeout=5) == (b"", False, [True] * 5 + [False] * 11)
    assert all(w.opens == 1 and w.closes == 0 for w in wrappers)
    assert store.control({"op": "drop"}) == 5
    assert all(w.closes == 1 for w in wrappers)


def test_zero_entry_control_acquires_no_leases(source):
    store, _, wrappers, keys, publish = source
    store.zero = True
    assert publish() == (b"ack", True, [False] * 16)
    assert not any(store.contains(k) for k in keys)
    assert store.control({"op": "drop"}) == 0
    assert all(w.opens == w.closes == 0 for w in wrappers)
