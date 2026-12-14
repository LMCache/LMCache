# SPDX-License-Identifier: Apache-2.0
"""``StorePins``: the GPU blocks the scheduler pins for stores to read, held
until every worker reported the store's end, against vLLM's own block pool."""

# Standard
from dataclasses import replace

# Third Party
import pytest

pytest.importorskip("vllm", reason="StorePins pins blocks of vLLM's BlockPool")

# Third Party
from vllm.distributed.kv_transfer.kv_connector.utils import (  # noqa: E402
    KVOutputAggregator,
)
from vllm.v1.core.block_pool import BlockPool  # noqa: E402
from vllm.v1.outputs import (  # noqa: E402
    EMPTY_MODEL_RUNNER_OUTPUT,
    KVConnectorOutput,
    ModelRunnerOutput,
)

# First Party
from lmcache.integration.vllm.lmcache_mp_metadata import (  # noqa: E402
    LMCacheMPWorkerMetadata,
    StorePins,
)

NUM_WORKERS = 8


def _pins_and_blocks(num_blocks: int) -> tuple[StorePins, BlockPool, list[int]]:
    """A ``StorePins`` bound to a real pool, and ``num_blocks`` blocks that
    vLLM allocated (each held once by vLLM)."""
    pool = BlockPool(num_gpu_blocks=16, enable_caching=True, hash_block_size=16)
    pins = StorePins(num_workers=NUM_WORKERS)
    pins.bind_block_pool(pool)
    block_ids = [block.block_id for block in pool.get_new_blocks(num_blocks)]
    return pins, pool, block_ids


def _ref_counts(pool: BlockPool, block_ids: list[int]) -> list[int]:
    return [pool.blocks[block_id].ref_cnt for block_id in block_ids]


def _drop_vllm_refs(pool: BlockPool, block_ids: list[int]) -> None:
    """vLLM lets go of the blocks, as align-mode Mamba does with old states."""
    pool.free_blocks([pool.blocks[block_id] for block_id in block_ids])


def aggregate_worker_reports(
    aggregator: KVOutputAggregator, ended_pins_by_worker: list[list[int]]
) -> KVConnectorOutput:
    """One step's connector output as vLLM's scheduler gets it: each worker's
    ``ended_pins`` report, merged by vLLM's own aggregator."""
    # Built from vLLM's empty output, whose other fields differ by version.
    outputs: list[ModelRunnerOutput | None] = [
        replace(
            EMPTY_MODEL_RUNNER_OUTPUT,
            kv_connector_output=KVConnectorOutput(
                kv_connector_worker_meta=(
                    LMCacheMPWorkerMetadata(
                        completed_store_requests={},
                        ended_pins=dict.fromkeys(ended_pins, 1),
                    )
                    if ended_pins
                    else None
                )
            ),
        )
        for ended_pins in ended_pins_by_worker
    ]
    merged = aggregator.aggregate(outputs)
    assert merged is not None and merged.kv_connector_output is not None
    return merged.kv_connector_output


def test_pin_holds_blocks_until_every_worker_reported_the_store():
    pins, pool, block_ids = _pins_and_blocks(2)
    num_free = pool.get_num_free_blocks()

    pin_id = pins.pin("req-0", block_ids)
    _drop_vllm_refs(pool, block_ids)

    assert pin_id is not None
    assert _ref_counts(pool, block_ids) == [1, 1]
    # The reports come over several steps; the last worker's frees the blocks.
    pins.on_stores_ended({pin_id: NUM_WORKERS - 1})
    assert _ref_counts(pool, block_ids) == [1, 1]
    assert pins.has_pins("req-0")
    pins.on_stores_ended({pin_id: 1})
    assert _ref_counts(pool, block_ids) == [0, 0]
    assert pool.get_num_free_blocks() == num_free + 2
    assert not pins.has_pins("req-0")


@pytest.mark.parametrize("bind_pool", [True, False])
def test_pinning_no_blocks_pins_nothing(bind_pool: bool):
    pins = StorePins(num_workers=NUM_WORKERS)
    if bind_pool:
        pins, _, _ = _pins_and_blocks(0)

    assert pins.pin("req-0", []) is None
    assert not pins.has_pins("req-0")


def test_pinning_blocks_without_a_block_pool_raises():
    _, pool, block_ids = _pins_and_blocks(1)
    pins = StorePins(num_workers=NUM_WORKERS)

    with pytest.raises(RuntimeError):
        pins.pin("req-0", block_ids)

    assert not pins.has_pins("req-0")
    assert _ref_counts(pool, block_ids) == [1]


def test_pins_of_one_request_end_independently():
    """A request preempted between two stores of the same boundary holds two
    pins; each goes when its own store has ended everywhere."""
    pins, pool, block_ids = _pins_and_blocks(2)
    first = pins.pin("req-0", block_ids[:1])
    second = pins.pin("req-0", block_ids[1:])
    _drop_vllm_refs(pool, block_ids)
    assert first is not None and second is not None and first != second

    pins.on_stores_ended({first: NUM_WORKERS, second: NUM_WORKERS - 1})

    assert _ref_counts(pool, block_ids) == [0, 1]
    assert pins.has_pins("req-0")


def test_release_request_frees_only_its_pins_and_late_reports_are_ignored():
    pins, pool, block_ids = _pins_and_blocks(3)
    early = pins.pin("req-0", block_ids[:1])
    late = pins.pin("req-0", block_ids[1:2])
    other = pins.pin("req-1", block_ids[2:])
    _drop_vllm_refs(pool, block_ids)
    assert early is not None and late is not None and other is not None
    pins.on_stores_ended({early: NUM_WORKERS, late: 3})

    pins.release_request("req-0")
    # Reports of the released pin arrive after the backstop.
    pins.on_stores_ended({late: NUM_WORKERS - 3})
    pins.release_request("req-0")

    assert _ref_counts(pool, block_ids) == [0, 0, 1]
    assert not pins.has_pins("req-0")
    assert pins.has_pins("req-1")


def test_worker_metadata_sums_ended_pins_over_workers():
    metas = [
        LMCacheMPWorkerMetadata(completed_store_requests={}, ended_pins={3: 1}),
        LMCacheMPWorkerMetadata(completed_store_requests={}),
        LMCacheMPWorkerMetadata(completed_store_requests={}, ended_pins={3: 1, 4: 1}),
    ]

    merged = metas[0].aggregate(metas[1]).aggregate(metas[2])

    assert isinstance(merged, LMCacheMPWorkerMetadata)
    assert merged.ended_pins == {3: 2, 4: 1}
    assert metas[0].ended_pins == {3: 1}
