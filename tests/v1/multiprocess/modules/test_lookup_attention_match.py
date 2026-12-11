# SPDX-License-Identifier: Apache-2.0
"""Tests for ``QUERY_ATTENTION_MATCH``: attention data found past the hit.

A hybrid model stores two kinds of rows for a prompt: full-attention data for
every chunk, and a recurrent state only for some chunks. A prefix is a hit
only when its attention data and a state at its end are both stored. These
tests cover the case where the attention data reaches further than the hit,
which the server reports so that the engine can save the missing state.
The storage manager is mocked; the session manager is real.
"""

# Standard
from unittest import mock
import threading

# First Party
from lmcache.lmcache_native import Bitmap
from lmcache.v1.common.token_hasher import TokenHasher
from lmcache.v1.distributed.api import PrefetchResult
from lmcache.v1.multiprocess.modules.lookup import LookupModule, _PrefetchJob
from lmcache.v1.multiprocess.session import SessionManager

CHUNK_SIZE = 16
NUM_CHUNKS = 5
# Row windows of a hybrid model: full attention, then recurrent state (a
# prefix needs the state of its last chunk only).
HYBRID_WINDOWS = (-1, 1)


def _bitmap(set_bits: tuple[int, ...]) -> Bitmap:
    bitmap = Bitmap(NUM_CHUNKS)
    for bit in set_bits:
        bitmap.set(bit)
    return bitmap


def _lookup(found, hit, windows=HYBRID_WINDOWS) -> tuple[LookupModule, int | None]:
    """Run one finished lookup and return the module and its hit tokens.

    Args:
        found: Chunks that exist, per row; None when the result has no
            ``found_cells``.
        hit: Chunks that are part of the hit, per row.
        windows: Window of each row.
    """
    hit_cells = [_bitmap(bits) for bits in hit]
    storage_manager = mock.Mock()
    storage_manager.query_prefetch_status.return_value = PrefetchResult(
        hit_cells=hit_cells,
        l1_hit_cells=[row.copy() for row in hit_cells],
        l2_hit_cells=[Bitmap(NUM_CHUNKS) for _ in hit_cells],
        found_cells=None if found is None else [_bitmap(bits) for bits in found],
    )
    token_hasher = TokenHasher(chunk_size=CHUNK_SIZE)
    ctx = mock.Mock()
    ctx.storage_manager = storage_manager
    ctx.session_manager = SessionManager(token_hasher, cleanup_interval=None)
    module = object.__new__(LookupModule)
    module._ctx = ctx
    module._prefetch_jobs = {}
    module._prefetch_job_lock = threading.Lock()
    module._prefetch_jobs["req"] = _PrefetchJob(
        handle=mock.sentinel.handle,
        row_windows=windows,
        request_id="req",
        requested_tokens=NUM_CHUNKS * CHUNK_SIZE,
        token_hasher=token_hasher,
    )
    return module, module.query_prefetch_status("req")


def test_reports_attention_data_past_a_miss():
    # An earlier prompt shares the first 3 chunks. Its only state is at its
    # own last chunk, which this prompt does not share, so nothing is a hit.
    module, hit_tokens = _lookup(found=[(0, 1, 2), ()], hit=[(), ()])

    assert hit_tokens == 0
    assert module.query_attention_match("req") == 3 * CHUNK_SIZE


def test_reports_nothing_when_the_state_is_stored():
    # The state at the end of the shared chunks exists: a normal hit.
    module, hit_tokens = _lookup(found=[(0, 1, 2), (2,)], hit=[(0, 1, 2), (2,)])

    assert hit_tokens == 3 * CHUNK_SIZE
    assert module.query_attention_match("req") == 0


def test_reports_nothing_when_the_state_is_stored_but_not_loaded():
    # Everything exists, but the lookup did not make it a hit (for example
    # the load policy declined it). No state is missing.
    module, hit_tokens = _lookup(found=[(0, 1, 2), (2,)], hit=[(), ()])

    assert hit_tokens == 0
    assert module.query_attention_match("req") == 0


def test_reports_attention_data_past_a_shorter_hit():
    # A state exists at chunk 1 only, and the attention data reaches chunk 3.
    module, hit_tokens = _lookup(found=[(0, 1, 2), (0,)], hit=[(0,), (0,)])

    assert hit_tokens == 1 * CHUNK_SIZE
    assert module.query_attention_match("req") == 3 * CHUNK_SIZE


def test_reports_nothing_for_a_model_without_recurrent_state():
    module, hit_tokens = _lookup(
        found=[(0, 1, 2), (0, 1, 2)], hit=[(0, 1, 2), (0, 1, 2)], windows=(-1, -1)
    )

    assert hit_tokens == 3 * CHUNK_SIZE
    assert module.query_attention_match("req") == 0


def test_reports_nothing_when_found_cells_are_not_reported():
    module, hit_tokens = _lookup(found=None, hit=[(), ()])

    assert hit_tokens == 0
    assert module.query_attention_match("req") == 0


def test_reports_nothing_for_an_unknown_request():
    module, _hit_tokens = _lookup(found=[(0, 1, 2), ()], hit=[(), ()])

    assert module.query_attention_match("other") == 0


def test_a_new_lookup_clears_the_previous_answer():
    module, _hit_tokens = _lookup(found=[(0, 1, 2), ()], hit=[(), ()])
    session = module._ctx.session_manager.get("req")

    session.begin_lookup(mock.sentinel.key)

    assert module.query_attention_match("req") == 0
