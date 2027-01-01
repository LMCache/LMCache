# SPDX-License-Identifier: Apache-2.0
"""An APC-shrink re-lookup does not count its earlier lookup's locks against
itself.

The connector re-looks-up the full prefix and frees the earlier lookup's read
locks only with the FREE after it, so without ``held_bytes`` the admission
check waits for them until the read-lock TTL expires them.
"""

# Standard
from unittest.mock import MagicMock

# Third Party
import torch

# First Party
from lmcache.lmcache_native import Bitmap
from lmcache.v1.common.api import MemoryLayoutDesc
from lmcache.v1.common.attn_window import AttnWindowDesc
from lmcache.v1.common.custom_types import IPCCacheServerKey
from lmcache.v1.common.token_hasher import TokenHasher
from lmcache.v1.common.utils import get_size_bytes
from lmcache.v1.distributed.api import (
    DEFAULT_SHARD_REPLICATION_DESC,
    PrefetchHandle,
    PrefetchPriority,
    PrefetchResult,
)
from lmcache.v1.multiprocess.engine_context import LayoutDescEntry
from lmcache.v1.multiprocess.modules.lookup import LookupModule
from lmcache.v1.multiprocess.session import SessionManager

REQUEST_ID = "req-relookup"
CHUNK_SIZE = 256
NUM_CHUNKS = 4
LAYOUT = MemoryLayoutDesc([torch.Size([CHUNK_SIZE, 8])], [torch.float16])


def _module() -> tuple[LookupModule, MagicMock]:
    token_hasher = TokenHasher(chunk_size=CHUNK_SIZE)
    ctx = MagicMock()
    ctx.event_bus.has_subscribers.return_value = False
    registration = LayoutDescEntry(
        model_key=("m", 1),
        chunk_size=CHUNK_SIZE,
        token_hasher=token_hasher,
        layout_desc=LAYOUT,
        ref_count=1,
        attn_desc=AttnWindowDesc(num_chunks_in_sw=[-1], world_size=1),
        group_layout_descs={0: LAYOUT},
        shard_replication_desc=DEFAULT_SHARD_REPLICATION_DESC,
    )
    ctx.layout_desc_registry.get_registration.return_value = registration
    ctx.layout_desc_registry.require_registration.return_value = registration
    ctx.session_manager = SessionManager(token_hasher, ttl=600.0, cleanup_interval=None)
    ctx.storage_manager.submit_prefetch_task.return_value = PrefetchHandle(
        prefetch_request_id=7,
        external_request_id=REQUEST_ID,
        total_requested_keys=NUM_CHUNKS,
        submit_time=0.0,
    )
    # The APC-covered lookup [2, 4) hits and locks chunks 2 and 3.
    module = LookupModule(ctx)
    module.lookup(_key(start_chunks=2), 1)
    ctx.storage_manager.query_prefetch_status.return_value = PrefetchResult(
        hit_cells=[Bitmap(2, 2)],
        l1_hit_cells=[Bitmap(2, 2)],
        l2_hit_cells=[Bitmap(2)],
    )
    assert module.query_prefetch_status(REQUEST_ID).restorable_hit_tokens == (
        NUM_CHUNKS * CHUNK_SIZE
    )
    return module, ctx


def _key(start_chunks: int = 0, request_configs=None) -> IPCCacheServerKey:
    return IPCCacheServerKey.from_token_ids(
        model_name="m",
        world_size=1,
        worker_id=None,
        token_ids=tuple(range(NUM_CHUNKS * CHUNK_SIZE)),
        start=start_chunks * CHUNK_SIZE,
        end=NUM_CHUNKS * CHUNK_SIZE,
        request_id=REQUEST_ID,
        request_configs=request_configs,
    )


def _spec(ctx: MagicMock, call: int):
    return ctx.storage_manager.submit_prefetch_task.call_args_list[call].args[0]


def test_relookup_passes_the_earlier_lookups_locked_bytes_as_held() -> None:
    module, ctx = _module()

    module.lookup(_key(request_configs={"lmcache.hint.holds_previous_lookup": True}), 1)

    first, relookup = _spec(ctx, 0), _spec(ctx, 1)
    assert (first.held_bytes, first.priority) == (0, PrefetchPriority.NORMAL)
    assert relookup.held_bytes == 2 * get_size_bytes(LAYOUT.shapes, LAYOUT.dtypes)
    assert relookup.priority == PrefetchPriority.HIGH


def test_lookup_without_the_hint_holds_nothing() -> None:
    """Without the hint the earlier locks may already be freed or expired."""
    module, ctx = _module()

    module.lookup(_key(), 1)

    assert (_spec(ctx, 1).held_bytes, _spec(ctx, 1).priority) == (
        0,
        PrefetchPriority.NORMAL,
    )
