# SPDX-License-Identifier: Apache-2.0
"""
Unit tests for TurboQuant serde skeleton.
"""

# Standard
from pathlib import Path
from typing import TYPE_CHECKING, cast
import shutil
import tempfile
import time

# Third Party
from torch.profiler import ProfilerActivity, profile
import pytest
import torch

# First Party
from lmcache import torch_dev, torch_device_type
from lmcache.lmcache_native import Bitmap
from lmcache.v1.distributed.api import (
    MemoryLayoutDesc,
    ObjectKey,
)
from lmcache.v1.distributed.config import (
    EvictionConfig,
    L1ManagerConfig,
    L1MemoryManagerConfig,
    StorageManagerConfig,
)
from lmcache.v1.distributed.l2_adapters.config import L2AdaptersConfig
from lmcache.v1.distributed.l2_adapters.fs_l2_adapter import FSL2AdapterConfig
from lmcache.v1.distributed.l2_adapters.mock_l2_adapter import MockL2AdapterConfig
from lmcache.v1.distributed.serde import (
    AsyncSerdeProcessor,
    SerdeConfig,
    create_serde_processor,
    get_registered_serde_types,
)
from lmcache.v1.distributed.serde.turboquant import (
    TurboQuantDeserializer,
    TurboQuantSerdeConfig,
    TurboQuantSerializer,
)
from lmcache.v1.distributed.storage_manager import StorageManager, l1_owners_of
from lmcache.v1.memory_management import MemoryObj, MemoryObjMetadata, TensorMemoryObj
from lmcache.v1.platform import current_device_spec

# Test helpers
from tests.v1.distributed.utils import single_row_spec

if TYPE_CHECKING:
    # Third Party
    from triton.compiler import CompiledKernel
    from triton.runtime import JITFunction


def _wrap_turboquant_tensor(tensor: torch.Tensor) -> TensorMemoryObj:
    return TensorMemoryObj(
        tensor.view(torch.uint8).flatten(),
        MemoryObjMetadata(
            shape=tensor.shape,
            dtype=tensor.dtype,
            address=tensor.data_ptr(),
            phy_size=tensor.numel() * tensor.element_size(),
            ref_count=1,
        ),
        parent_allocator=None,
    )


def _turboquant_record(
    original: torch.Tensor, cfg: TurboQuantSerdeConfig
) -> tuple[torch.Tensor, torch.Tensor]:
    serializer = TurboQuantSerializer(cfg)
    layout = MemoryLayoutDesc(shapes=[original.shape], dtypes=[original.dtype])
    encoded = torch.full(
        (serializer.estimate_serialized_size(layout),),
        0xA5,
        dtype=torch.uint8,
        device=original.device,
    )
    decoded = torch.empty_like(original)
    key = _make_turboquant_object_key(0)
    serializer.serialize(
        _wrap_turboquant_tensor(original), _wrap_turboquant_tensor(encoded), key
    )
    TurboQuantDeserializer(cfg).deserialize(
        _wrap_turboquant_tensor(encoded), _wrap_turboquant_tensor(decoded), key
    )
    return encoded, decoded


def test_turboquant_registered() -> None:
    assert "turboquant" in get_registered_serde_types()


def test_create_turboquant_serde_processor() -> None:
    processor = create_serde_processor(
        SerdeConfig(
            type="turboquant",
            kwargs={
                "preset": "turboquant_k8v4",
                "head_dim": 128,
                "block_size": 16,
                "max_workers": 1,
            },
        )
    )
    processor.close()


@pytest.mark.parametrize(
    (
        "preset",
        "key_fp8",
        "key_quant_bits",
        "key_mse_bits",
        "value_quant_bits",
        "norm_correction",
        "key_packed_size",
        "value_packed_size",
        "slot_size",
        "slot_size_aligned",
    ),
    [
        ("turboquant_k8v4", True, 8, 0, 4, False, 128, 68, 196, 196),
        ("turboquant_4bit_nc", False, 4, 4, 4, True, 66, 68, 134, 134),
        ("turboquant_k3v4_nc", False, 3, 3, 4, True, 50, 68, 118, 118),
        ("turboquant_3bit_nc", False, 3, 3, 3, True, 50, 52, 102, 102),
    ],
)
def test_turboquant_config_sizes_head_dim_128(
    preset: str,
    key_fp8: bool,
    key_quant_bits: int,
    key_mse_bits: int,
    value_quant_bits: int,
    norm_correction: bool,
    key_packed_size: int,
    value_packed_size: int,
    slot_size: int,
    slot_size_aligned: int,
) -> None:
    cfg = TurboQuantSerdeConfig(
        preset=preset,
        head_dim=128,
        block_size=16,
    )

    assert cfg.key_fp8 is key_fp8
    assert cfg.key_quant_bits == key_quant_bits
    assert cfg.key_mse_bits == key_mse_bits
    assert cfg.value_quant_bits == value_quant_bits
    assert cfg.norm_correction is norm_correction
    assert cfg.key_packed_size == key_packed_size
    assert cfg.value_packed_size == value_packed_size
    assert cfg.slot_size == slot_size
    assert cfg.slot_size_aligned == slot_size_aligned


def test_bf16_k8v4_store_compiles_on_ampere() -> None:
    """BF16 keys must compile through the Ampere FP8 conversion path."""
    triton = pytest.importorskip("triton")
    pytest.importorskip("triton.backends.nvidia.compiler")

    # Third Party
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    # First Party
    from lmcache.v1.distributed.serde.turboquant import TurboQuantSerdeConfig
    from lmcache.v1.distributed.serde.turboquant.store_kernel import _tq_fused_store_fp8

    config = TurboQuantSerdeConfig(
        preset="turboquant_k8v4",
        head_dim=64,
        block_size=16,
    )
    num_heads = 1
    slot_bytes = config.slot_size_aligned
    value_bytes = (config.head_dim * config.value_quant_bits + 7) // 8

    kernel_args = {
        "stride_cache_head": slot_bytes,
        "stride_cache_pos": num_heads * slot_bytes,
        "stride_cache_block": config.block_size * num_heads * slot_bytes,
        "D": config.head_dim,
        "H": num_heads,
        "BLOCK_SIZE": config.block_size,
        "BLOCK_D": triton.next_power_of_2(config.head_dim),
        "KPS": config.key_packed_size,
        "VQB": config.value_quant_bits,
        "VAL_DATA_BYTES": value_bytes,
        "BLOCK_VAL": triton.next_power_of_2(value_bytes),
        "BLOCK_GRP": triton.next_power_of_2(config.head_dim // 8),
        "FP8_E4B15": True,
    }

    pointer_types = {
        "Key_ptr": "*bf16",
        "Value_ptr": "*bf16",
        "KV_cache_ptr": "*u8",
        "Slot_mapping_ptr": "*i32",
    }
    source = ASTSource(
        fn=_tq_fused_store_fp8,
        signature={
            **pointer_types,
            **dict.fromkeys(kernel_args, "constexpr"),
        },
        constexprs=kernel_args,
    )

    # Compile for A100 regardless of which GPU is installed.
    triton.compile(
        source,
        target=GPUTarget("cuda", 80, 32),
        options={"num_warps": 4, "num_stages": 1},
    )


def test_turboquant_config_rejects_invalid_preset() -> None:
    cfg = TurboQuantSerdeConfig(
        preset="turboquant_invalid",
        head_dim=128,
        block_size=16,
    )

    with pytest.raises(ValueError, match="Unsupported TurboQuant preset"):
        _ = cfg.key_quant_bits


def test_estimate_serialized_size_k8v4() -> None:
    cfg = TurboQuantSerdeConfig(
        preset="turboquant_k8v4",
        head_dim=128,
        block_size=16,
    )
    serializer = TurboQuantSerializer(cfg)

    # LMCache KV layout: [2, num_layers, num_tokens, hidden_dim]
    # hidden_dim = num_heads * head_dim = 4 * 128 = 512
    layout = MemoryLayoutDesc(
        shapes=[torch.Size([2, 3, 20, 512])],
        dtypes=[torch.bfloat16],
    )

    # num_layers = 3
    # default skip_first_layers=2 and skip_last_layers=2 leaves no middle
    # layers to compress, so all layers are stored as raw bfloat16 KV.
    expected = 2 * 3 * 20 * 512 * torch.bfloat16.itemsize

    assert serializer.estimate_serialized_size(layout) == expected


def test_estimate_serialized_size_rejects_invalid_kv_size() -> None:
    cfg = TurboQuantSerdeConfig(
        preset="turboquant_k8v4",
        head_dim=128,
        block_size=16,
    )
    serializer = TurboQuantSerializer(cfg)

    layout = MemoryLayoutDesc(
        shapes=[torch.Size([1, 3, 20, 512])],
        dtypes=[torch.bfloat16],
    )

    with pytest.raises(ValueError, match="kv_size=2"):
        serializer.estimate_serialized_size(layout)


def test_estimate_serialized_size_rejects_bad_head_dim() -> None:
    cfg = TurboQuantSerdeConfig(
        preset="turboquant_k8v4",
        head_dim=128,
        block_size=16,
    )
    serializer = TurboQuantSerializer(cfg)

    layout = MemoryLayoutDesc(
        shapes=[torch.Size([2, 3, 20, 500])],
        dtypes=[torch.bfloat16],
    )

    with pytest.raises(ValueError, match="must be divisible"):
        serializer.estimate_serialized_size(layout)


# =============================================================================
# GPU E2E test: StorageManager + SerdeL2AdapterWrapper + MockL2Adapter
# =============================================================================


def _make_turboquant_object_key(chunk_id: int) -> ObjectKey:
    return ObjectKey(
        chunk_hash=ObjectKey.IntHash2Bytes(chunk_id),
        model_name="turboquant_test_model",
        kv_rank=0,
    )


def _make_turboquant_layout(num_layers: int = 2) -> MemoryLayoutDesc:
    # TurboQuant serde currently expects [2, num_layers, num_tokens, hidden_dim].
    # hidden_dim = num_heads * head_dim = 4 * 128 = 512.
    return MemoryLayoutDesc(
        shapes=[torch.Size([2, num_layers, 32, 512])],
        dtypes=[torch.bfloat16],
    )


def _wait_for_condition(
    predicate,
    timeout: float = 20.0,
    poll_interval: float = 0.05,
) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(poll_interval)
    return False


def _wait_for_prefetch_status(
    sm: StorageManager,
    handle,
    timeout: float = 20.0,
    poll_interval: float = 0.05,
) -> list[Bitmap] | None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        result = sm.query_prefetch_status(handle)
        if result is not None:
            return result.hit_cells
        time.sleep(poll_interval)
    return None


def _wait_for_mock_l2_store(
    sm: StorageManager,
    stored_before: int,
    expected_new_objects: int,
    timeout: float = 120.0,
) -> bool:
    """Wait for objects to reach mock L2 and for asynchronous cleanup."""

    def store_completed() -> bool:
        status = sm.report_status()
        stored_total = sum(
            adapter["stored_object_count"] for adapter in status["l2_adapters"]
        )
        controller = status["store_controller"]
        l1 = status["l1_manager"]
        return (
            stored_total >= stored_before + expected_new_objects
            and controller["in_flight_task_count"] == 0
            and controller["pending_keys_count"] == 0
            and l1["write_locked_count"] == 0
            and l1["read_locked_count"] == 0
            and l1["temporary_count"] == 0
        )

    return _wait_for_condition(store_completed, timeout=timeout)


def _wait_for_fs_l2_store(
    sm: StorageManager,
    base_dir: str,
    expected_files: int,
    timeout: float = 120.0,
) -> bool:
    """Wait for final FS objects and for asynchronous cleanup."""

    def store_completed() -> bool:
        stored_files = [
            path
            for path in Path(base_dir).rglob("*")
            if path.is_file() and path.suffix != ".tmp"
        ]
        status = sm.report_status()
        controller = status["store_controller"]
        l1 = status["l1_manager"]
        return (
            len(stored_files) >= expected_files
            and controller["in_flight_task_count"] == 0
            and controller["pending_keys_count"] == 0
            and l1["write_locked_count"] == 0
            and l1["read_locked_count"] == 0
            and l1["temporary_count"] == 0
        )

    return _wait_for_condition(store_completed, timeout=timeout)


def _finish_read_prefetched_until_clean(
    sm: StorageManager,
    keys: list[ObjectKey],
    timeout: float = 30.0,
) -> None:
    """Release prefetched temporary objects and wait for L1 cleanup.

    StorageManager / serde wrapper paths may hold more than one read lock
    on temporary prefetched objects. Release repeatedly until L1 is clean.
    """
    for _ in range(4):
        sm.finish_read_prefetched(keys)
        ok = _wait_for_condition(
            lambda: (
                sm.report_status()["l1_manager"]["memory_used_bytes"] == 0
                and sm.report_status()["l1_manager"]["total_object_count"] == 0
                and sm.report_status()["l1_manager"]["read_locked_count"] == 0
                and sm.report_status()["l1_manager"]["write_locked_count"] == 0
                and sm.report_status()["l1_manager"]["temporary_count"] == 0
            ),
            timeout=timeout,
        )
        if ok:
            return

    raise AssertionError(f"L1 memory not released: {sm.report_status()['l1_manager']}")


def _make_turboquant_storage_manager(preset: str) -> StorageManager:
    adapter_cfg = MockL2AdapterConfig(
        max_size_gb=0.1,
        mock_bandwidth_gb=10.0,
    )
    adapter_cfg.serde_config = SerdeConfig(
        type="turboquant",
        kwargs={
            "preset": preset,
            "head_dim": 128,
            "block_size": 16,
            "max_workers": 1,
        },
    )

    cfg = StorageManagerConfig(
        l1_manager_config=L1ManagerConfig(
            memory_config=L1MemoryManagerConfig(
                size_in_bytes=256 * 1024 * 1024,
                use_lazy=current_device_spec.is_pin_supported,
                init_size_in_bytes=64 * 1024 * 1024,
            ),
        ),
        eviction_config=EvictionConfig(eviction_policy="LRU"),
        l2_adapter_config=L2AdaptersConfig(adapters=[adapter_cfg]),
        # The cleanup checks expect loaded keys to leave L1 after the read.
        prefetch_policy="skip_l1",
    )
    return StorageManager(cfg)


@pytest.mark.skipif(
    not torch_dev.is_available(),
    reason="Requires torch_device_type",
)
@pytest.mark.parametrize(
    ("preset", "corr_lower_bound"),
    [
        ("turboquant_k8v4", 0.95),
        ("turboquant_4bit_nc", 0.90),
        ("turboquant_k3v4_nc", 0.85),
        ("turboquant_3bit_nc", 0.80),
    ],
)
def test_turboquant_storage_manager_roundtrip(
    preset: str,
    corr_lower_bound: float,
) -> None:
    """Store/load through StorageManager with TurboQuant serde.

    This verifies:
    reserve_write -> finish_write -> StoreController
    -> SerdeL2AdapterWrapper serialize -> MockL2Adapter store
    -> clear L1 -> prefetch -> MockL2Adapter load
    -> SerdeL2AdapterWrapper deserialize -> read_prefetched_results.
    """
    sm = _make_turboquant_storage_manager(preset)
    # Exercise more than one low-bit layer batch; preserve the FP8 control.
    layout = _make_turboquant_layout(2 if preset == "turboquant_k8v4" else 13)
    keys = [_make_turboquant_object_key(i) for i in range(3)]
    stored_before = sum(
        adapter["stored_object_count"] for adapter in sm.report_status()["l2_adapters"]
    )

    try:
        ret = sm.reserve_write(keys, layout)
        assert len(ret) == len(keys), f"reserve_write got {len(ret)} / {len(keys)}"

        original_by_key = {}
        for i, key in enumerate(keys):
            obj = ret[key]
            assert obj.tensor is not None

            torch.manual_seed(1234 + i)
            data = torch.randn(
                obj.tensor.shape,
                dtype=obj.tensor.dtype,
                device=obj.tensor.device,
            )
            data = data + float(i)

            obj.tensor.copy_(data)
            original_by_key[key] = data.detach().clone()

        sm.finish_write(list(ret), l1_owners_of(ret))

        ok = _wait_for_mock_l2_store(
            sm,
            stored_before=stored_before,
            expected_new_objects=len(keys),
        )
        assert ok, "Store to L2 did not fully complete"

        sm.clear()
        ok = _wait_for_condition(
            lambda: (
                sm.report_status()["l1_manager"]["total_object_count"] == 0
                and sm.report_status()["l1_manager"]["memory_used_bytes"] == 0
                and sm.report_status()["l1_manager"]["read_locked_count"] == 0
                and sm.report_status()["l1_manager"]["write_locked_count"] == 0
                and sm.report_status()["l1_manager"]["temporary_count"] == 0
            ),
            timeout=120.0,
        )
        assert ok, f"L1 not cleared: {sm.report_status()['l1_manager']}"

        handle = sm.submit_prefetch_task(single_row_spec(keys, layout))
        hit_bitmap = _wait_for_prefetch_status(sm, handle, timeout=120.0)
        assert hit_bitmap is not None
        hits = hit_bitmap[0].count_leading_ones()
        assert hits == len(keys), f"Expected {len(keys)} hits, got {hits}"

        with sm.read_prefetched_results(keys) as objs:
            assert objs is not None
            assert len(objs) == len(keys)

            for key, obj in zip(keys, objs, strict=True):
                assert obj.tensor is not None

                recovered = obj.tensor
                original = original_by_key[key]

                orig_f = original.float().flatten()
                rec_f = recovered.float().flatten()

                corr = torch.corrcoef(torch.stack([orig_f, rec_f]))[0, 1].item()
                mae = torch.mean(torch.abs(orig_f - rec_f)).item()
                mse = torch.mean((orig_f - rec_f) ** 2).item()

                assert corr > corr_lower_bound, (
                    f"low corr for preset={preset}, key={key}: "
                    f"corr={corr}, mae={mae}, mse={mse}"
                )

        _finish_read_prefetched_until_clean(sm, keys)
    finally:
        sm.close()


# =============================================================================
# GPU direct test: TurboQuantSerializer + TurboQuantDeserializer
# =============================================================================


class _FakeMemoryObj:
    def __init__(self, tensor: torch.Tensor):
        self.tensor = tensor


@pytest.mark.skipif(not torch_dev.is_available(), reason="Requires GPU")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    ("num_tokens", "num_heads", "head_dim"),
    [(16, 2, 64), (19, 2, 64), (1025, 8, 128)],
)
@pytest.mark.parametrize(
    "preset", ["turboquant_4bit_nc", "turboquant_k3v4_nc", "turboquant_3bit_nc"]
)
def test_turboquant_layer_records_are_independent(
    preset: str, num_tokens: int, num_heads: int, head_dim: int, dtype: torch.dtype
) -> None:
    """Batching must preserve each absolute layer's bytes, seeds and rounding."""
    torch.manual_seed(27)
    num_layers = 15
    original = torch.randn(
        (2, num_layers, num_tokens, num_heads * head_dim),
        device=torch_device_type,
        dtype=dtype,
    )
    cfg = TurboQuantSerdeConfig(preset=preset, head_dim=head_dim, block_size=16)
    encoded, decoded = _turboquant_record(original, cfg)
    raw_layer_bytes = 2 * num_tokens * num_heads * head_dim * dtype.itemsize
    layer_bytes = ((num_tokens + 15) // 16) * 16 * num_heads * cfg.slot_size_aligned

    assert torch.equal(decoded[:, :2], original[:, :2])
    assert torch.equal(decoded[:, -2:], original[:, -2:])
    for layer in range(2, num_layers - 2):
        single_cfg = TurboQuantSerdeConfig(
            preset=preset,
            head_dim=head_dim,
            block_size=16,
            skip_first_layers=layer,
            skip_last_layers=num_layers - layer - 1,
        )
        single_encoded, single_decoded = _turboquant_record(original, single_cfg)
        offset = 2 * raw_layer_bytes + (layer - 2) * layer_bytes
        single_offset = layer * raw_layer_bytes
        assert torch.equal(
            encoded[offset : offset + layer_bytes],
            single_encoded[single_offset : single_offset + layer_bytes],
        )
        assert torch.equal(decoded[:, layer], single_decoded[:, layer])


@pytest.mark.skipif(
    not torch_dev.is_available()
    or torch_device_type != "cuda"
    or bool(torch.version.hip),
    reason="Requires CUDA profiler",
)
@pytest.mark.parametrize("operation", ["encode", "decode"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_turboquant_low_bit_batches_parameter_transfers(
    operation: str, dtype: torch.dtype
) -> None:
    """Small KV objects must not upload four parameter tensors for every layer."""
    cfg = TurboQuantSerdeConfig(head_dim=64, preset="turboquant_4bit_nc")
    original = torch.randn((2, 28, 32, 128), dtype=dtype, device=torch_device_type)
    encoded, decoded = _turboquant_record(original, cfg)
    source = _wrap_turboquant_tensor(original)
    destination = _wrap_turboquant_tensor(encoded)
    recovered = _wrap_turboquant_tensor(decoded)
    key = _make_turboquant_object_key(0)
    serializer = TurboQuantSerializer(cfg)
    deserializer = TurboQuantDeserializer(cfg)
    torch_dev.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        if operation == "encode":
            serializer.serialize(source, destination, key)
        else:
            deserializer.deserialize(destination, recovered, key)
        torch_dev.synchronize()
    host_copies = sum(event.name.startswith("Memcpy HtoD") for event in prof.events())
    assert 0 < host_copies <= 12, (
        f"Expected batched parameter uploads, got {host_copies}"
    )


@pytest.mark.skipif(not torch_dev.is_available(), reason="Requires GPU")
@pytest.mark.parametrize("token_counts", [(16, 32, 48), (17, 33, 49)])
def test_turboquant_reuses_kernels_across_object_lengths(
    token_counts: tuple[int, ...], monkeypatch: pytest.MonkeyPatch
) -> None:
    """New object lengths must reuse codec binaries within an alignment class."""
    triton = pytest.importorskip("triton")
    kernels: dict[str, set[str]] = {
        "_tq_fused_store_mse": set(),
        "_tq_full_dequant_kv": set(),
    }
    run = triton.JITFunction.run

    def record_kernel(
        function: "JITFunction", *args: object, **kwargs: object
    ) -> "CompiledKernel":
        compiled = run(function, *args, **kwargs)
        if function.fn.__name__ in kernels:
            kernels[function.fn.__name__].add(compiled.hash)
        return compiled

    # Observe real launches, including existing cache hits, without replacing
    # codec kernels or depending on test order and the persistent Triton cache.
    monkeypatch.setattr(triton.JITFunction, "run", record_kernel)
    cfg = TurboQuantSerdeConfig(head_dim=64, preset="turboquant_4bit_nc")
    torch.manual_seed(7090)
    expected: dict[str, set[str]] | None = None
    for tokens in token_counts:
        original = torch.randn(
            (2, 13, tokens, 128), dtype=torch.float16, device=torch_device_type
        )
        _turboquant_record(original, cfg)
        torch_dev.synchronize()
        assert all(kernels.values()), "Both codec kernels must execute"
        if expected is None:
            expected = {name: hashes.copy() for name, hashes in kernels.items()}
        else:
            assert kernels == expected, f"New codec specialization at {tokens} tokens"


@pytest.mark.skipif(not torch_dev.is_available(), reason="Requires GPU")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_turboquant_concurrent_staged_objects(dtype: torch.dtype) -> None:
    """Async CPU staging must keep differently sized objects' layer data isolated."""
    cfg = TurboQuantSerdeConfig(
        preset="turboquant_k3v4_nc", head_dim=64, cuda_device="0"
    )
    torch.manual_seed(67)
    originals = [
        torch.randn((2, layers, tokens, 128), dtype=dtype).pin_memory()
        for layers, tokens in [(13, 17), (17, 33), (21, 16)]
    ]
    references = [
        _turboquant_record(original.to(torch_device_type), cfg)
        for original in originals
    ]
    sources = [_wrap_turboquant_tensor(original) for original in originals]
    encoded = [
        _wrap_turboquant_tensor(
            torch.full(ref.shape, 0xA5, dtype=torch.uint8, pin_memory=True)
        )
        for ref, _ in references
    ]
    decoded = [
        _wrap_turboquant_tensor(torch.empty_like(original, pin_memory=True))
        for original in originals
    ]
    keys = [_make_turboquant_object_key(i) for i in range(len(originals))]
    processor = AsyncSerdeProcessor(
        TurboQuantSerializer(cfg), TurboQuantDeserializer(cfg), max_workers=2
    )
    try:
        for submit, query, inputs, outputs in [
            (
                processor.submit_serialize,
                processor.query_serialize_result,
                sources,
                encoded,
            ),
            (
                processor.submit_deserialize,
                processor.query_deserialize_result,
                encoded,
                decoded,
            ),
        ]:
            tasks = [
                submit([src], [dst], [key])
                for src, dst, key in zip(inputs, outputs, keys, strict=True)
            ]
            for task in tasks:
                deadline = time.monotonic() + 20
                result = query(task)
                while result is None and time.monotonic() < deadline:
                    time.sleep(0.01)
                    result = query(task)
                assert result is True
        for actual, expected in zip(decoded, references, strict=True):
            assert torch.equal(actual.tensor, expected[1].cpu())
        for actual, expected, original in zip(
            encoded, references, originals, strict=True
        ):
            actual_bytes = actual.tensor
            assert actual_bytes is not None
            expected_bytes = expected[0].cpu()
            raw_bytes = original[:, :2].numel() * dtype.itemsize
            assert torch.equal(actual_bytes[:raw_bytes], expected_bytes[:raw_bytes])
            assert torch.equal(actual_bytes[-raw_bytes:], expected_bytes[-raw_bytes:])
            # Staging uses an uninitialized buffer; unused rows of the final
            # block are not part of the encoded token payload.
            layers, tokens = original.shape[1:3]
            payload_shape = (layers - 4, -1, 2, cfg.slot_size_aligned)
            actual_payload = actual_bytes[raw_bytes:-raw_bytes].view(payload_shape)
            expected_payload = expected_bytes[raw_bytes:-raw_bytes].view(payload_shape)
            assert torch.equal(actual_payload[:, :tokens], expected_payload[:, :tokens])
    finally:
        processor.close()


@pytest.mark.skipif(not torch_dev.is_available(), reason="Requires GPU")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("preset", ["turboquant_4bit_nc", "turboquant_3bit_nc"])
def test_turboquant_value_decode_preserves_fp16_rounding(
    preset: str, dtype: torch.dtype
) -> None:
    """Direct BF16 stores must retain the FP16 rounding of the legacy decoder."""
    cfg = TurboQuantSerdeConfig(
        preset=preset, head_dim=64, skip_first_layers=0, skip_last_layers=0
    )
    layers, tokens, heads = 9, 16, 2
    encoded = torch.zeros(
        (layers, 1, tokens, heads, cfg.slot_size_aligned),
        dtype=torch.uint8,
        device=torch_device_type,
    )
    bits = cfg.value_quant_bits
    codes = [i % (1 << bits) for i in range(cfg.head_dim)]
    packed = sum(code << (i * bits) for i, code in enumerate(codes))
    nbytes = cfg.head_dim * bits // 8
    offset = cfg.key_packed_size
    encoded[..., offset : offset + nbytes] = torch.tensor(
        list(packed.to_bytes(nbytes, "little")),
        dtype=torch.uint8,
        device=torch_device_type,
    )
    # With code=1 the first head rounds down through FP16, but would round
    # up if the FP32 intermediate were converted directly to BF16.
    scales = torch.tensor([2**-11, 2**-10], dtype=torch.float16)
    zeros = torch.tensor([1 + 2**-8, -1 - 2**-8], dtype=torch.float16)
    metadata = torch.stack((scales, zeros), dim=-1).view(torch.uint8)
    encoded[..., offset + nbytes : offset + nbytes + 4] = metadata.to(torch_device_type)
    decoded = torch.empty(
        (2, layers, tokens, heads * cfg.head_dim),
        dtype=dtype,
        device=torch_device_type,
    )
    TurboQuantDeserializer(cfg).deserialize(
        _wrap_turboquant_tensor(encoded.flatten()),
        _wrap_turboquant_tensor(decoded),
        _make_turboquant_object_key(0),
    )
    expected = (
        (torch.tensor(codes).float() * scales[:, None].float() + zeros[:, None].float())
        .half()
        .to(dtype)
    )
    assert torch.equal(decoded[1].cpu(), expected.flatten().expand(layers, tokens, -1))


@pytest.mark.skipif(
    not torch_dev.is_available(),
    reason="Requires torch_device_type",
)
@pytest.mark.parametrize(
    ("preset", "expected_ratio_lower_bound", "corr_lower_bound"),
    [
        ("turboquant_k8v4", 2.60, 0.95),
        ("turboquant_4bit_nc", 3.75, 0.90),
        ("turboquant_k3v4_nc", 4.20, 0.85),
        ("turboquant_3bit_nc", 4.85, 0.80),
    ],
)
def test_turboquant_direct_roundtrip_cuda(
    preset: str,
    expected_ratio_lower_bound: float,
    corr_lower_bound: float,
) -> None:
    """Direct GPU round-trip through TurboQuant serializer/deserializer."""
    # First Party
    from lmcache.v1.distributed.serde.turboquant import TurboQuantDeserializer

    device = torch.device(f"{torch_device_type}:0")
    dtype = torch.float16

    # LMCache KV layout: [2, num_layers, num_tokens, hidden_dim]
    num_layers = 4
    num_tokens = 128
    num_heads = 8
    head_dim = 128
    hidden_dim = num_heads * head_dim

    cfg = TurboQuantSerdeConfig(
        preset=preset,
        head_dim=head_dim,
        block_size=16,
        skip_first_layers=0,
        skip_last_layers=0,
    )

    torch.manual_seed(2026)
    shape = torch.Size([2, num_layers, num_tokens, hidden_dim])
    original = torch.randn(shape, dtype=dtype, device=device)

    serializer = TurboQuantSerializer(cfg)
    deserializer = TurboQuantDeserializer(cfg)

    layout = MemoryLayoutDesc(shapes=[shape], dtypes=[dtype])
    n_bytes = serializer.estimate_serialized_size(layout)

    compressed = torch.empty(n_bytes, dtype=torch.uint8, device=device)
    recovered = torch.empty_like(original)

    written = serializer.serialize(
        cast(MemoryObj, _FakeMemoryObj(original)),
        cast(MemoryObj, _FakeMemoryObj(compressed)),
        _make_turboquant_object_key(0),
    )
    assert written == n_bytes

    deserializer.deserialize(
        cast(MemoryObj, _FakeMemoryObj(compressed)),
        cast(MemoryObj, _FakeMemoryObj(recovered)),
        _make_turboquant_object_key(0),
    )

    orig_f = original.float().flatten()
    rec_f = recovered.float().flatten()

    corr = torch.corrcoef(torch.stack([orig_f, rec_f]))[0, 1].item()
    mae = torch.mean(torch.abs(orig_f - rec_f)).item()
    mse = torch.mean((orig_f - rec_f) ** 2).item()

    original_bytes = original.numel() * original.element_size()
    ratio = original_bytes / n_bytes

    assert ratio >= expected_ratio_lower_bound
    assert corr > corr_lower_bound, (
        f"low corr for preset={preset}: corr={corr}, mae={mae}, mse={mse}"
    )


# =============================================================================
# GPU E2E test: StorageManager + SerdeL2AdapterWrapper + FSL2Adapter
# =============================================================================


def _make_turboquant_fs_storage_manager(
    base_path: str,
    preset: str,
) -> StorageManager:
    adapter_cfg = FSL2AdapterConfig(
        base_path=base_path,
        relative_tmp_dir="tmp",
        use_odirect=False,
    )
    adapter_cfg.serde_config = SerdeConfig(
        type="turboquant",
        kwargs={
            "preset": preset,
            "head_dim": 128,
            "block_size": 16,
            "max_workers": 1,
        },
    )

    cfg = StorageManagerConfig(
        l1_manager_config=L1ManagerConfig(
            memory_config=L1MemoryManagerConfig(
                size_in_bytes=256 * 1024 * 1024,
                use_lazy=current_device_spec.is_pin_supported,
                init_size_in_bytes=64 * 1024 * 1024,
            ),
        ),
        eviction_config=EvictionConfig(eviction_policy="LRU"),
        l2_adapter_config=L2AdaptersConfig(adapters=[adapter_cfg]),
        # The cleanup checks expect loaded keys to leave L1 after the read.
        prefetch_policy="skip_l1",
    )
    return StorageManager(cfg)


@pytest.mark.skipif(
    not torch_dev.is_available(),
    reason="Requires torch_device_type",
)
@pytest.mark.parametrize(
    ("preset", "corr_lower_bound"),
    [
        ("turboquant_k8v4", 0.95),
        ("turboquant_4bit_nc", 0.90),
        ("turboquant_k3v4_nc", 0.85),
        ("turboquant_3bit_nc", 0.80),
    ],
)
def test_turboquant_fs_storage_manager_roundtrip(
    preset: str,
    corr_lower_bound: float,
) -> None:
    """Store/load through FSL2Adapter with TurboQuant serde."""
    base_dir = tempfile.mkdtemp(prefix="lmcache_turboquant_fs_")
    sm = None

    try:
        sm = _make_turboquant_fs_storage_manager(base_dir, preset)
        layout = _make_turboquant_layout(2 if preset == "turboquant_k8v4" else 13)
        keys = [_make_turboquant_object_key(i) for i in range(3)]

        ret = sm.reserve_write(keys, layout)
        assert len(ret) == len(keys), f"reserve_write got {len(ret)} / {len(keys)}"

        original_by_key = {}
        for i, key in enumerate(keys):
            obj = ret[key]
            assert obj.tensor is not None

            torch.manual_seed(5678 + i)
            data = torch.randn(
                obj.tensor.shape,
                dtype=obj.tensor.dtype,
                device=obj.tensor.device,
            )
            data = data + float(i)

            obj.tensor.copy_(data)
            original_by_key[key] = data.detach().clone()

        sm.finish_write(list(ret), l1_owners_of(ret))

        ok = _wait_for_fs_l2_store(
            sm,
            base_dir=base_dir,
            expected_files=len(keys),
        )
        assert ok, "Store to FS L2 did not fully complete"

        stored_files = [p for p in Path(base_dir).rglob("*") if p.is_file()]
        assert len(stored_files) >= len(keys)

        sm.clear()
        ok = _wait_for_condition(
            lambda: (
                sm.report_status()["l1_manager"]["total_object_count"] == 0
                and sm.report_status()["l1_manager"]["memory_used_bytes"] == 0
                and sm.report_status()["l1_manager"]["read_locked_count"] == 0
                and sm.report_status()["l1_manager"]["write_locked_count"] == 0
                and sm.report_status()["l1_manager"]["temporary_count"] == 0
            ),
            timeout=120.0,
        )
        assert ok, f"L1 not cleared: {sm.report_status()['l1_manager']}"

        handle = sm.submit_prefetch_task(single_row_spec(keys, layout))
        hit_bitmap = _wait_for_prefetch_status(sm, handle, timeout=120.0)
        assert hit_bitmap is not None
        hits = hit_bitmap[0].count_leading_ones()
        assert hits == len(keys), f"Expected {len(keys)} hits, got {hits}"

        with sm.read_prefetched_results(keys) as objs:
            assert objs is not None
            assert len(objs) == len(keys)

            for key, obj in zip(keys, objs, strict=True):
                assert obj.tensor is not None

                recovered = obj.tensor
                original = original_by_key[key]

                orig_f = original.float().flatten()
                rec_f = recovered.float().flatten()

                corr = torch.corrcoef(torch.stack([orig_f, rec_f]))[0, 1].item()
                mae = torch.mean(torch.abs(orig_f - rec_f)).item()
                mse = torch.mean((orig_f - rec_f) ** 2).item()

                assert corr > corr_lower_bound, (
                    f"low corr for preset={preset}, key={key}: "
                    f"corr={corr}, mae={mae}, mse={mse}"
                )

        _finish_read_prefetched_until_clean(sm, keys)

    finally:
        if sm is not None:
            sm.close()
        shutil.rmtree(base_dir, ignore_errors=True)
