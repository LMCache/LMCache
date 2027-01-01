# SPDX-License-Identifier: Apache-2.0
# Standard
from collections.abc import Iterator
from contextlib import ExitStack, nullcontext
from dataclasses import replace
from enum import IntEnum
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Callable, Protocol
from unittest.mock import MagicMock, PropertyMock, patch
import os
import sys
import threading
import time

# Third Party
import msgspec
import pytest
import torch

# First Party
from lmcache import torch_dev, torch_device_type
from lmcache.v1.client.transfer_context.base import (
    create_engine_driven_context,
)
from lmcache.v1.client.transfer_context.inline import EngineDrivenContextInline
from lmcache.v1.client.transfer_context.shm import EngineDrivenContextShm
from lmcache.v1.common.custom_types import (
    EngineType,
    PrepareRetrieveResponse,
    PrepareStoreResponse,
    RegisterEngineDrivenContextResponse,
)
from lmcache.v1.common.transfer_context import EngineDrivenContextMetadata
from lmcache.v1.distributed.api import MemoryLayoutDesc
from lmcache.v1.mp_observability.event import Event, EventType
from lmcache.v1.multiprocess.modules import server_transfer
from lmcache.v1.multiprocess.modules.management import ManagementModule
from lmcache.v1.platform.posix_shm import (
    shm_create_readwrite,
    shm_munmap,
    shm_open_pool_as_mmap,
    shm_unlink,
)
from lmcache.v1.transport.errors import InvalidRequestError
from lmcache.v1.transport.tensor_wire import (
    decode_tensors,
    encode_tensors,
)
import lmcache.lmcache_native as lmcache_native

if TYPE_CHECKING:
    # First Party
    from lmcache.v1.common.custom_types import (
        IPCCacheServerKey,
        RegisterEngineDrivenContextPayload,
    )
    from lmcache.v1.common.utils import LayoutHints
    from lmcache.v1.distributed.config import StorageManagerConfig
    from lmcache.v1.multiprocess.engine_context import MPCacheServerContext
    from lmcache.v1.multiprocess.modules.engine_driven_transfer import (
        EngineDrivenTransferModule,
    )


class ServerModuleFactory(Protocol):
    """Typed callable contract for creating patched server test modules.

    Args:
        storage_manager_config: Optional engine storage config override.
        chunk_size: Engine chunk size used to initialize the context.
        object_keys: Object keys returned by ``ipc_key_to_object_keys``.
        mock_storage: Optional storage mock; defaults to a new ``MagicMock``.
        mock_session: Optional session mock; defaults to a new ``MagicMock``.

    Returns a tuple of ``(EngineDrivenTransferModule, storage MagicMock,
    session MagicMock, MPCacheServerContext)``.
    """

    def __call__(
        self,
        *,
        storage_manager_config: "StorageManagerConfig | None" = None,
        chunk_size: int = 8,
        object_keys: list[str] | None = None,
        mock_storage: MagicMock | None = None,
        mock_session: MagicMock | None = None,
    ) -> tuple[
        "EngineDrivenTransferModule", MagicMock, MagicMock, "MPCacheServerContext"
    ]: ...


def _make_kv_caches(
    num_layers: int = 2,
    num_blocks: int = 6,
    block_size: int = 4,
    num_heads: int = 2,
    head_size: int = 8,
) -> dict[str, torch.Tensor]:
    """Build per-layer NHD KV tensors for device-agnostic data transfer tests."""
    kv_caches = {}
    for i in range(num_layers):
        kv_caches[f"layer_{i}"] = torch.randn(
            2, num_blocks, block_size, num_heads, head_size
        )
    return kv_caches


def _make_mla_kv_caches(
    num_layers: int = 2,
    num_blocks: int = 6,
    block_size: int = 4,
    hidden_size: int = 16,
) -> dict[str, torch.Tensor]:
    """Build per-layer MLA KV tensors for device-agnostic data transfer tests.

    Args:
        num_layers: Number of KV layers to generate.
        num_blocks: Number of paged blocks per layer.
        block_size: Number of tokens per block.
        hidden_size: Hidden size per token.

    Returns:
        Mapping from layer name to MLA KV tensor with shape
        ``[num_blocks, block_size, hidden_size]``.
    """
    kv_caches = {}
    for i in range(num_layers):
        kv_caches[f"layer_{i}"] = torch.randn(num_blocks, block_size, hidden_size)
    return kv_caches


def _make_hnd_kv_caches(
    num_layers: int = 2,
    num_blocks: int = 6,
    block_size: int = 4,
    num_heads: int = 2,
    head_size: int = 8,
) -> dict[str, torch.Tensor]:
    """Build per-layer HND KV tensors for device-agnostic data transfer tests."""
    kv_caches = {}
    for i in range(num_layers):
        kv_caches[f"layer_{i}"] = torch.randn(
            2, num_blocks, num_heads, block_size, head_size
        )
    return kv_caches


def _make_hnd_flashinfer_kv_caches(
    num_layers: int = 2,
    num_blocks: int = 6,
    block_size: int = 4,
    num_heads: int = 2,
    head_size: int = 8,
) -> dict[str, torch.Tensor]:
    """Build per-layer HND flash-infer KV tensors for
    device-agnostic data transfer tests.
    """
    kv_caches = {}
    for i in range(num_layers):
        kv_caches[f"layer_{i}"] = torch.randn(
            num_blocks, 2, num_heads, block_size, head_size
        )
    return kv_caches


def _make_fused_hnd_kv_caches(
    num_layers: int = 2,
    num_blocks: int = 6,
    block_size: int = 4,
    num_heads: int = 2,
    head_size: int = 8,
) -> dict[str, torch.Tensor]:
    """Build per-layer blocks-first fused-K/V HND tensors ([NB, NH, BS, 2*HS])."""
    kv_caches = {}
    for i in range(num_layers):
        kv_caches[f"layer_{i}"] = torch.randn(
            num_blocks, num_heads, block_size, 2 * head_size
        )
    return kv_caches


def _make_fused_nhd_kv_caches(
    num_layers: int = 2,
    num_blocks: int = 6,
    block_size: int = 4,
    num_heads: int = 2,
    head_size: int = 8,
) -> dict[str, torch.Tensor]:
    """Build per-layer blocks-first fused-K/V NHD tensors ([NB, BS, NH, 2*HS])."""
    kv_caches = {}
    for i in range(num_layers):
        kv_caches[f"layer_{i}"] = torch.randn(
            num_blocks, block_size, num_heads, 2 * head_size
        )
    return kv_caches


def _make_storage_manager_config(
    *,
    shm_name: str = "",
    pool_size: int = 4096,
    use_lazy: bool = False,
) -> Any:
    """Build a StorageManagerConfig for multiprocess engine-context tests."""
    # First Party
    from lmcache.v1.distributed.config import (
        EvictionConfig,
        L1ManagerConfig,
        L1MemoryManagerConfig,
        StorageManagerConfig,
    )

    return StorageManagerConfig(
        l1_manager_config=L1ManagerConfig(
            memory_config=L1MemoryManagerConfig(
                size_in_bytes=pool_size,
                use_lazy=use_lazy,
                shm_name=shm_name,
            ),
        ),
        eviction_config=EvictionConfig(eviction_policy="LRU"),
    )


def _default_register_payload(
    instance_id: int = 1,
    chunk_size: int = 8,
    num_physical_slots: int = 8,
    block_size: int = 4,
) -> "RegisterEngineDrivenContextPayload":
    """Build a default non-GPU registration payload for server-side tests.

    Args:
        instance_id: Worker instance id to register. Defaults to ``1``.
        chunk_size: Effective logical tokens per LMCache chunk.
        num_physical_slots: Physical slots per gathered chunk. Defaults to ``8``.
        block_size: Logical tokens per paged block. Defaults to ``4``.

    Uses fixed values ``model_name="m"``, ``world_size=1``, ``num_layers=2``,
    ``hidden_dim_size=16``, ``dtype_str="float32"``, and ``use_mla=False`` for
    a compact baseline scenario used by most tests.
    """
    # First Party
    from lmcache.v1.common.custom_types import RegisterEngineDrivenContextPayload

    return RegisterEngineDrivenContextPayload(
        instance_id=instance_id,
        model_name="m",
        world_size=1,
        block_size=block_size,
        num_layers=2,
        hidden_dim_size=16,
        dtype_str="float32",
        use_mla=False,
        chunk_size=chunk_size,
        num_physical_slots=num_physical_slots,
    )


def _default_key(tokens: int = 8) -> "IPCCacheServerKey":
    """Build a default IPC cache key with ``tokens`` contiguous token IDs.

    Args:
        tokens: Total token count and key end offset. Defaults to ``8``.

    Uses fixed values ``model_name="m"``, ``world_size=1``, ``rank=0``,
    token IDs of ``[1] * tokens``, ``start=0``, ``end=tokens``,
    and ``request_id="req"``.
    """
    # First Party
    from lmcache.v1.common.custom_types import IPCCacheServerKey

    return IPCCacheServerKey.from_token_ids(
        "m",
        1,
        0,
        [1] * tokens,
        start=0,
        end=tokens,
        request_id="req",
    )


def test_wrap_kv_caches_wraps_all_tensors() -> None:
    """Verify wrap_kv_caches wraps all provided KV tensors."""
    # First Party
    from lmcache.v1.platform import get_device_spec
    from lmcache.v1.platform.kv_wrap import wrap_kv_caches

    kv_caches = _make_kv_caches()

    # ``wrap_kv_caches`` dispatches through
    # :func:`resolve_kv_wrapper_factory`, which reads
    # ``DeviceSpec.ipc_wrapper_cls`` for each device. Substitute a fake
    # wrapper class per relevant spec so the test doesn't require the
    # real IPC-backed factories to be usable in the harness.
    class _FakeWrapper:
        @classmethod
        def wrap(cls, tensor: Any) -> tuple[str, Any]:
            return ("wrapped", tensor)

    with ExitStack() as stack:
        for device_type in {t.device.type for t in kv_caches.values()}:
            spec = get_device_spec(device_type)
            assert spec is not None, "no DeviceSpec registered for %r" % device_type
            stack.enter_context(
                patch.object(
                    type(spec),
                    "ipc_wrapper_cls",
                    new_callable=PropertyMock,
                    return_value=_FakeWrapper,
                )
            )
        wrapped = wrap_kv_caches(kv_caches)

    assert len(wrapped) == len(kv_caches)


def test_create_transfer_context_uses_default_context_on_cpu() -> None:
    """Ensure factory returns EngineDrivenTransferContext for CPU KV."""
    # First Party
    from lmcache.v1.client.worker_transfer import (
        EngineDrivenTransferContext,
        create_transfer_context,
    )

    context = create_transfer_context(
        {"layer_0": torch.randn(2, 2)}, instance_id=1, req_client=MagicMock()
    )
    assert isinstance(context, EngineDrivenTransferContext)


def test_resolve_extra_config_default_mp_transfer_mode_is_auto() -> None:
    """Without override the resolved mp_transfer_mode must be ``auto``."""
    # First Party
    from lmcache.integration.vllm.vllm_multi_process_adapter import (
        ExtraConfigDefault,
        _resolve_extra_config,
    )

    cfg = _resolve_extra_config(None)
    assert cfg[ExtraConfigDefault.mp_transfer_mode.name] == "auto"


def test_resolve_extra_config_overrides_mp_transfer_mode() -> None:
    """``lmcache.mp.mp_transfer_mode`` override flows through unchanged."""
    # First Party
    from lmcache.integration.vllm.vllm_multi_process_adapter import (
        ExtraConfigDefault,
        _resolve_extra_config,
    )

    cfg = _resolve_extra_config({"lmcache.mp.mp_transfer_mode": "lmcache_driven"})
    assert cfg[ExtraConfigDefault.mp_transfer_mode.name] == "lmcache_driven"


def test_extra_config_default_lets_env_var_select_mp_transfer_mode(
    monkeypatch: Any,
) -> None:
    """When extra_config omits mp_transfer_mode, env var must still win.

    The adapter detects the absence of ``lmcache.mp.mp_transfer_mode`` and
    passes ``mode=None`` to ``create_transfer_context``, which then reads
    the ``LMCACHE_MP_TRANSFER_MODE`` env var. Regression test for
    buildkite k3-multiprocess CI ``cpu_e2e_validation (server-side copy)``.
    """
    # First Party
    from lmcache.integration.vllm.vllm_multi_process_adapter import (
        _EXTRA_CONFIG_KEY_PREFIX,
        ExtraConfigDefault,
    )
    from lmcache.v1.client.worker_transfer import (
        ENV_MP_TRANSFER_MODE,
        EngineDrivenTransferContext,
        create_transfer_context,
    )

    mp_mode_key = _EXTRA_CONFIG_KEY_PREFIX + ExtraConfigDefault.mp_transfer_mode.name
    # Simulate adapter init: extra_config omits the mp_transfer_mode key.
    extra_config: dict[str, Any] = {"lmcache.mp.mq_timeout": "1"}
    resolved_mode = extra_config[mp_mode_key] if mp_mode_key in extra_config else None
    assert resolved_mode is None

    # With env=engine_driven and mode=None, CPU KV must pick
    # EngineDrivenTransferContext.
    monkeypatch.setenv(ENV_MP_TRANSFER_MODE, "engine_driven")
    context = create_transfer_context(
        {"layer_0": torch.randn(2, 2)},
        instance_id=1,
        req_client=MagicMock(),
        mode=resolved_mode,
    )
    assert isinstance(context, EngineDrivenTransferContext)


def test_create_transfer_context_force_lmcache_driven_mode() -> None:
    """``mode='lmcache_driven'`` must always pick
    LMCacheDrivenTransferContext (handle path); CPU also works because the
    CPU SHM wrapper factory is registered on import."""
    # First Party
    from lmcache.v1.client.transfer_context import MPTransferMode
    from lmcache.v1.client.worker_transfer import (
        LMCacheDrivenTransferContext,
        create_transfer_context,
    )

    # Importing the CPU sub-package self-registers its KV-wrapper factory.
    import lmcache.v1.platform.devices.cpu  # noqa: F401

    context = create_transfer_context(
        {"layer_0": torch.randn(2, 2)},
        instance_id=1,
        req_client=MagicMock(),
        mode=MPTransferMode.LMCACHE_DRIVEN,
    )
    assert isinstance(context, LMCacheDrivenTransferContext)


def test_create_transfer_context_force_engine_driven_mode_on_cpu() -> None:
    """``mode='engine_driven'`` on CPU returns EngineDrivenTransferContext
    (data path; no wrapper-factory capability check is performed)."""
    # First Party
    from lmcache.v1.client.worker_transfer import (
        EngineDrivenTransferContext,
        create_transfer_context,
    )

    context = create_transfer_context(
        {"layer_0": torch.randn(2, 2)},
        instance_id=1,
        req_client=MagicMock(),
        mode="engine_driven",
    )
    assert isinstance(context, EngineDrivenTransferContext)


def test_auto_non_cuda_context_does_not_require_event_ipc(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AUTO non-CUDA routing must not resolve an interprocess event backend."""
    # First Party
    from lmcache.v1.client import worker_transfer

    class MusaDevice:
        type = "musa"
        index = None

    monkeypatch.setattr(worker_transfer, "get_device", lambda _tensor: MusaDevice())
    monkeypatch.setattr(worker_transfer, "_supports_async_primitives", lambda: False)

    def fail_event_backend_resolution(_device: object) -> None:
        pytest.fail("engine-driven transfer must not resolve an event IPC backend")

    monkeypatch.setattr(
        worker_transfer,
        "get_event_ipc_backend",
        fail_event_backend_resolution,
    )

    context = worker_transfer.create_transfer_context(
        {"layer_0": MagicMock()},
        instance_id=1,
        req_client=MagicMock(),
    )

    assert isinstance(context, worker_transfer.EngineDrivenTransferContext)


def test_auto_npu_context_routes_to_lmcache_driven(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AUTO on NPU must route to LMCacheDrivenTransferContext.

    AUTO resolves to the device spec's declared default; NpuDeviceSpec
    declares lmcache-driven, so an unconfigured NPU worker pairs with the
    default-configured server (``--supported-transfer-mode lmcache_driven``).
    """
    # First Party
    from lmcache.v1.client import worker_transfer
    from lmcache.v1.platform.devices.npu import NpuDeviceSpec

    class NpuDevice:
        type = "npu"

    monkeypatch.setattr(worker_transfer, "get_device", lambda _t: NpuDevice())
    monkeypatch.setattr(worker_transfer, "get_device_spec", lambda _dt: NpuDeviceSpec())
    # The npu wrapper factory is only discoverable where the npu platform
    # imports cleanly; stub it so the routing assertion holds on any host.
    monkeypatch.setattr(
        worker_transfer,
        "resolve_kv_wrapper_factory",
        lambda _dt: lambda tensor: tensor,
    )

    context = worker_transfer.create_transfer_context(
        {"layer_0": MagicMock()},
        instance_id=1,
        req_client=MagicMock(),
    )

    assert isinstance(context, worker_transfer.LMCacheDrivenTransferContext)


def test_default_mp_transfer_mode_declarations() -> None:
    """AUTO routing defaults must stay pinned per device spec.

    The base default derives from ``is_lmcache_driven_available``:
    cuda and npu (capability ``True``) default to lmcache-driven; the
    fallback spec and opt-in-only stacks (cpu SHM, musa handles) stay
    engine-driven.
    """
    # First Party
    from lmcache.v1.platform.base.device_spec import DeviceSpec
    from lmcache.v1.platform.devices.cpu import CpuDeviceSpec
    from lmcache.v1.platform.devices.cuda import CudaDeviceSpec
    from lmcache.v1.platform.devices.musa import MusaDeviceSpec
    from lmcache.v1.platform.devices.npu import NpuDeviceSpec
    from lmcache.v1.platform.transfer_mode import MPTransferMode

    assert DeviceSpec().default_mp_transfer_mode() is MPTransferMode.ENGINE_DRIVEN
    assert CudaDeviceSpec().is_lmcache_driven_available() is True
    assert CudaDeviceSpec().default_mp_transfer_mode() is MPTransferMode.LMCACHE_DRIVEN
    assert NpuDeviceSpec().is_lmcache_driven_available() is True
    assert NpuDeviceSpec().default_mp_transfer_mode() is MPTransferMode.LMCACHE_DRIVEN
    # Available but opt-in-only stacks keep the portable data path as AUTO.
    assert CpuDeviceSpec().default_mp_transfer_mode() is MPTransferMode.ENGINE_DRIVEN
    assert MusaDeviceSpec().default_mp_transfer_mode() is MPTransferMode.ENGINE_DRIVEN


def test_create_transfer_context_invalid_mode_raises() -> None:
    """Unknown mode strings must raise a clear ValueError."""
    # First Party
    from lmcache.v1.client.worker_transfer import create_transfer_context

    with pytest.raises(ValueError, match="Invalid MP transfer mode"):
        create_transfer_context(
            {"layer_0": torch.randn(2, 2)},
            instance_id=1,
            req_client=MagicMock(),
            mode="bogus",
        )


def test_create_transfer_context_handle_mode_unsupported_device_raises(
    monkeypatch: Any,
) -> None:
    """``mode='lmcache_driven'`` must raise when no wrapper factory exists
    for the device."""
    # First Party
    from lmcache.v1.client.worker_transfer import create_transfer_context
    from lmcache.v1.platform import get_device_spec

    cpu_spec = get_device_spec("cpu")
    assert cpu_spec is not None
    # Strip the wrapper binding so ``resolve_kv_wrapper_factory('cpu')``
    # raises, mirroring the historical "empty registry" fixture.
    monkeypatch.setattr(
        type(cpu_spec),
        "ipc_wrapper_cls",
        property(lambda self: None),
    )
    with pytest.raises(ValueError, match="not supported for device type"):
        create_transfer_context(
            {"layer_0": torch.randn(2, 2)},
            instance_id=1,
            req_client=MagicMock(),
            mode="lmcache_driven",
        )


def test_create_transfer_context_env_var_overrides_default(
    monkeypatch: Any,
) -> None:
    """``LMCACHE_MP_TRANSFER_MODE=lmcache_driven`` must force the
    LMCache-driven path."""
    # First Party
    from lmcache.v1.client.worker_transfer import (
        ENV_MP_TRANSFER_MODE,
        LMCacheDrivenTransferContext,
        create_transfer_context,
    )

    # Importing the CPU sub-package self-registers its KV-wrapper factory,
    # which is required by the lmcache-driven (handle) path.
    import lmcache.v1.platform.devices.cpu  # noqa: F401

    monkeypatch.setenv(ENV_MP_TRANSFER_MODE, "lmcache_driven")
    context = create_transfer_context(
        {"layer_0": torch.randn(2, 2)}, instance_id=1, req_client=MagicMock()
    )
    assert isinstance(context, LMCacheDrivenTransferContext)


@pytest.mark.parametrize(
    ("builder_fn", "expected_block_size", "expected_hidden_dim", "layout_hints"),
    [
        pytest.param(
            lambda: _make_kv_caches(
                num_layers=2,
                num_blocks=8,
                block_size=4,
                num_heads=4,
                head_size=4,
            ),
            4,
            16,
            None,
            id="nhd",
        ),
        pytest.param(
            lambda: _make_mla_kv_caches(
                num_layers=2, num_blocks=8, block_size=4, hidden_size=16
            ),
            4,
            16,
            None,
            id="mla",
        ),
        pytest.param(
            lambda: _make_fused_hnd_kv_caches(
                num_layers=2, num_blocks=8, block_size=4, num_heads=2, head_size=8
            ),
            4,
            32,
            {"kv_layout": "HND"},
            id="fused_hnd",
        ),
        pytest.param(
            lambda: _make_fused_nhd_kv_caches(
                num_layers=2, num_blocks=8, block_size=4, num_heads=2, head_size=8
            ),
            4,
            32,
            {"kv_layout": "NHD"},
            id="fused_nhd",
        ),
    ],
)
def test_compute_kv_layout_and_gather_scatter_roundtrip(
    builder_fn: Callable[[], dict[str, torch.Tensor]],
    expected_block_size: int,
    expected_hidden_dim: int,
    layout_hints: "LayoutHints | None",
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Validate layout extraction and gather/scatter round-trip on CPU tensors."""
    # First Party
    from lmcache.v1.client.transfer_context.base import (
        compute_kv_layout,
        gather_paged_kv_to_cpu,
        scatter_cpu_to_paged_kv,
    )

    source = {k: v.to(torch_device_type) for k, v in builder_fn().items()}
    (
        block_size,
        num_layers,
        hidden_dim,
        dtype_str,
        detected_kv_format,
        kv_size,
    ) = compute_kv_layout(source, layout_hints=layout_hints)
    assert block_size == expected_block_size
    assert num_layers == 2
    assert hidden_dim == expected_hidden_dim
    assert dtype_str == "float32"
    assert detected_kv_format is not None

    blocks_per_chunk = 2
    gathered = gather_paged_kv_to_cpu(
        source, [0, 1], blocks_per_chunk, layout_hints=layout_hints
    )
    # The gathered chunk shape must equal the layout the worker registers with
    # the server (register() builds it from kv_size and hidden_dim), or the
    # server-side commit_store shape check rejects every chunk.
    expected_chunk_shape = (
        (num_layers, blocks_per_chunk * block_size, hidden_dim)
        if kv_size == 1
        else (2, num_layers, blocks_per_chunk * block_size, hidden_dim)
    )
    assert tuple(gathered[0].shape) == expected_chunk_shape
    destination = {name: torch.zeros_like(tensor) for name, tensor in source.items()}
    scatter_cpu_to_paged_kv(
        destination, [4, 5], gathered, blocks_per_chunk, layout_hints=layout_hints
    )

    for name in source:
        if source[name].dim() == 5:
            assert torch.allclose(source[name][:, 0], destination[name][:, 4])
            assert torch.allclose(source[name][:, 1], destination[name][:, 5])
        else:
            assert torch.allclose(source[name][0], destination[name][4])
            assert torch.allclose(source[name][1], destination[name][5])


def test_explicit_cpu_nhd_layout_preserves_physical_geometry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression for DeepSeek MLA on post-vllm#51718 CPU layouts.

    vLLM reports LBNHC/NHD and registers a rank-4 per-layer view. Treating it
    as the legacy CPU HND layout swaps BS and NH, changing block_size from 16
    to 1 and hidden_dim from 576 to 9216.
    """
    # First Party
    from lmcache.v1.client.transfer_context.base import (
        compute_kv_layout,
    )

    source = _make_fused_nhd_kv_caches(
        num_layers=2,
        num_blocks=16,
        block_size=16,
        num_heads=1,
        head_size=288,
    )
    layout_hints: LayoutHints = {"kv_layout": "NHD"}

    block_size, num_layers, hidden_dim, _, _, kv_size = compute_kv_layout(
        source, layout_hints=layout_hints
    )

    assert (block_size, num_layers, hidden_dim, kv_size) == (16, 2, 576, 1)


def test_engine_driven_register_sends_num_physical_slots(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Worker registration must describe its gathered chunk, not just tokens."""
    # First Party
    from lmcache.v1.client import worker_transfer
    from lmcache.v1.client.worker_transfer import EngineDrivenTransferContext
    from lmcache.v1.common.custom_types import (
        RegisterEngineDrivenContextPayload,
    )

    monkeypatch.setattr(
        worker_transfer,
        "compute_kv_layout",
        lambda *_args, **_kwargs: (
            16,
            2,
            576,
            "float32",
            lmcache_native.EngineKVFormat.NL_X_NB_BS_NH_CS,
            1,
        ),
    )
    monkeypatch.setattr(
        worker_transfer,
        "create_engine_driven_context",
        lambda *_args, **_kwargs: MagicMock(),
    )
    future = MagicMock()
    future.result.return_value = RegisterEngineDrivenContextResponse()
    req_client = MagicMock()
    req_client.register_kv_cache_engine_driven_context.return_value = future

    context = EngineDrivenTransferContext(1, req_client)
    context.register(
        kv_caches=_make_fused_nhd_kv_caches(),
        model_name="m",
        world_size=1,
        blocks_in_chunk=8,
        mq_timeout=1.0,
        layout_hints={"kv_layout": "NHD"},
    )

    unregister_future = context.unregister()

    payload = req_client.register_kv_cache_engine_driven_context.call_args.args[0]
    assert isinstance(payload, RegisterEngineDrivenContextPayload)
    assert payload.num_physical_slots == 128
    assert (
        unregister_future
        is req_client.unregister_kv_cache_engine_driven_context.return_value
    )
    req_client.unregister_kv_cache_engine_driven_context.assert_called_once_with(1)


def test_engine_driven_register_rejects_inconsistent_single_group_chunk_size(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A single-group chunk must match its complete paged-block coverage."""
    # First Party
    from lmcache.v1.client import worker_transfer
    from lmcache.v1.client.worker_transfer import EngineDrivenTransferContext

    monkeypatch.setattr(
        worker_transfer,
        "compute_kv_layout",
        lambda *_args, **_kwargs: (
            16,
            2,
            576,
            "float32",
            lmcache_native.EngineKVFormat.NL_X_NB_BS_NH_CS,
            1,
        ),
    )
    context = EngineDrivenTransferContext(1, MagicMock())

    with pytest.raises(ValueError, match="positive multiple"):
        context.register(
            kv_caches=_make_fused_nhd_kv_caches(),
            model_name="m",
            world_size=1,
            blocks_in_chunk=8,
            mq_timeout=1.0,
            layout_hints={"kv_layout": "NHD"},
            lmcache_chunk_tokens=300,
        )


def test_engine_driven_context_unregister_lifecycle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unregister is a no-op before REGISTER but rolls back a timed-out one."""
    # First Party
    from lmcache.v1.client import worker_transfer
    from lmcache.v1.client.worker_transfer import EngineDrivenTransferContext

    req_client = MagicMock()
    context = EngineDrivenTransferContext(7, req_client)
    assert context.unregister() is None
    req_client.unregister_kv_cache_engine_driven_context.assert_not_called()

    monkeypatch.setattr(
        worker_transfer,
        "compute_kv_layout",
        lambda *_args, **_kwargs: (
            16,
            2,
            576,
            "float32",
            lmcache_native.EngineKVFormat.NL_X_NB_BS_NH_CS,
            1,
        ),
    )
    register_future = MagicMock()
    register_future.result.side_effect = TimeoutError()
    req_client.register_kv_cache_engine_driven_context.return_value = register_future

    with pytest.raises(TimeoutError):
        context.register(
            _make_fused_nhd_kv_caches(),
            "m",
            1,
            8,
            1.0,
        )

    assert (
        context.unregister()
        is req_client.unregister_kv_cache_engine_driven_context.return_value
    )
    req_client.unregister_kv_cache_engine_driven_context.assert_called_once_with(7)


@pytest.mark.parametrize(
    ("hnd_builder", "expected_format"),
    [
        (_make_hnd_kv_caches, "NL_X_TWO_NB_NH_BS_HS"),
        (_make_hnd_flashinfer_kv_caches, "NL_X_NB_TWO_NH_BS_HS"),
    ],
)
def test_gather_scatter_roundtrip_hnd_layout(
    hnd_builder: Callable[[int, int, int, int, int], dict[str, torch.Tensor]],
    expected_format: str,
) -> None:
    """Validate gather/scatter round-trip for HND vLLM KV layout."""
    # First Party
    from lmcache.v1.client.transfer_context.base import (
        compute_kv_layout,
        gather_paged_kv_to_cpu,
        scatter_cpu_to_paged_kv,
    )

    source = {k: v.to(torch_device_type) for k, v in hnd_builder(2, 8, 4, 2, 8).items()}
    layout_hints: LayoutHints = {"kv_layout": "HND"}
    (
        block_size,
        num_layers,
        hidden_dim,
        dtype_str,
        detected_kv_format,
        _kv_size,
    ) = compute_kv_layout(source, layout_hints=layout_hints)
    assert block_size == 4
    assert num_layers == 2
    assert hidden_dim == 16
    assert dtype_str == "float32"
    assert detected_kv_format == getattr(lmcache_native.EngineKVFormat, expected_format)

    blocks_per_chunk = 2
    gathered = gather_paged_kv_to_cpu(
        source,
        [0, 1],
        blocks_per_chunk,
        layout_hints=layout_hints,
        engine_kv_format=detected_kv_format,
    )
    destination = {name: torch.zeros_like(tensor) for name, tensor in source.items()}
    scatter_cpu_to_paged_kv(
        destination,
        [4, 5],
        gathered,
        blocks_per_chunk,
        layout_hints=layout_hints,
        engine_kv_format=detected_kv_format,
    )

    for name in source:
        if detected_kv_format == lmcache_native.EngineKVFormat.NL_X_TWO_NB_NH_BS_HS:
            assert torch.allclose(source[name][:, 0], destination[name][:, 4])
            assert torch.allclose(source[name][:, 1], destination[name][:, 5])
        else:
            assert torch.allclose(source[name][0], destination[name][4])
            assert torch.allclose(source[name][1], destination[name][5])


def test_scatter_unpinned_chunks_survive_back_to_back_groups() -> None:
    """Back-to-back scatters of UNPINNED chunks must not corrupt each other.

    The compiled scatter path pins unpinned chunks into temporary copies and
    launches async H2D reads on them through raw pointers, which torch's
    stream tracking cannot see. Without completing the launches before the
    temporaries are released, the caching host allocator hands their memory
    to the next group's pin_memory() while the previous group's copies are
    still in flight -- the engine-driven inline retrieve path scatters one
    group after another and hit exactly this. Unpinned inputs are the
    contract here: the inline payload arrives decoded and unpinned.
    """
    # Third Party
    import pytest as _pytest

    # First Party
    from lmcache.v1.client.transfer_context.base import (
        scatter_cpu_to_paged_kv,
    )

    if not (torch_dev.is_available() and torch_device_type == "cuda"):
        _pytest.skip("needs CUDA and compiled block-transfer ops")
    _pytest.importorskip("lmcache.cuda_ops")

    torch.manual_seed(0)
    dev = "cuda:0"
    num_layers, block_size, heads, hs = 4, 16, 4, 32
    bpc, num_chunks, num_groups = 8, 5, 6

    sources, dests, chunk_lists, id_lists = [], [], [], []
    for g in range(num_groups):
        nblocks = num_chunks * bpc + 2
        src = {
            f"g{g}_l{i}": torch.randn(2, nblocks, block_size, heads, hs, device=dev)
            for i in range(num_layers)
        }
        block_ids = list(range(num_chunks * bpc))
        chunks = []
        for c in range(num_chunks):
            blk = block_ids[c * bpc : (c + 1) * bpc]
            per_layer = [
                torch.stack([src[f"g{g}_l{i}"][:, b] for b in blk], dim=1).reshape(
                    2, bpc * block_size, heads * hs
                )
                for i in range(num_layers)
            ]
            # Plain (unpinned) CPU tensors, as a decoded inline payload would be.
            chunks.append(
                torch.stack(per_layer, dim=1)
                .reshape(2, num_layers, bpc * block_size, heads * hs)
                .cpu()
            )
        sources.append(src)
        dests.append({k: torch.zeros_like(v) for k, v in src.items()})
        chunk_lists.append(chunks)
        id_lists.append(block_ids)

    for g in range(num_groups):
        scatter_cpu_to_paged_kv(dests[g], id_lists[g], chunk_lists[g], bpc)
    torch_dev.synchronize()

    for g in range(num_groups):
        for name in sources[g]:
            for b in id_lists[g]:
                assert torch.allclose(sources[g][name][:, b], dests[g][name][:, b]), (
                    f"corrupted block {b} of {name}"
                )


def test_gather_sliding_window_allocates_window_sized_chunks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """out=None gather for a sliding-window group must allocate window-sized
    chunks: that is the shape the server reserves for the group
    (``GroupLayout.window_tokens``), so a chunk-sized buffer makes the
    inline-path commit_store reject every chunk. The chunk content is the
    trailing window blocks, and scatter writes it back to the trailing
    blocks of each destination chunk."""
    # First Party
    from lmcache.v1.client.transfer_context.base import (
        gather_paged_kv_to_cpu,
        scatter_cpu_to_paged_kv,
    )

    num_layers, block_size, hidden_dim = 2, 4, 16
    source = {
        k: v.to(torch_device_type)
        for k, v in _make_kv_caches(
            num_layers=num_layers,
            num_blocks=8,
            block_size=block_size,
            num_heads=4,
            head_size=4,
        ).items()
    }
    blocks_per_chunk = 2
    blocks_per_window = 1  # keep the trailing 1 of 2 blocks per chunk
    window_tokens = blocks_per_window * block_size

    gathered = gather_paged_kv_to_cpu(
        source,
        [0, 1, 2, 3],
        blocks_per_chunk,
        blocks_per_window=blocks_per_window,
    )
    assert len(gathered) == 2
    for chunk in gathered:
        assert tuple(chunk.shape) == (2, num_layers, window_tokens, hidden_dim)
    # Chunk content is the trailing window block (blocks 1 and 3).
    for chunk, src_block in zip(gathered, (1, 3), strict=True):
        for layer_idx in range(num_layers):
            expected = source[f"layer_{layer_idx}"][:, src_block].reshape(
                2, block_size, hidden_dim
            )
            assert torch.allclose(chunk[:, layer_idx].cpu(), expected.cpu())

    destination = {name: torch.zeros_like(tensor) for name, tensor in source.items()}
    scatter_cpu_to_paged_kv(
        destination,
        [4, 5, 6, 7],
        gathered,
        blocks_per_chunk,
        blocks_per_window=blocks_per_window,
    )
    torch_dev.synchronize()
    for name in source:
        # Trailing window blocks are restored; leading blocks stay zero.
        assert torch.allclose(source[name][:, 1], destination[name][:, 5])
        assert torch.allclose(source[name][:, 3], destination[name][:, 7])
        assert destination[name][:, 4].abs().sum() == 0
        assert destination[name][:, 6].abs().sum() == 0


def test_compute_kv_layout_empty_raises_value_error() -> None:
    """Ensure compute_kv_layout rejects empty KV cache input."""
    # First Party
    from lmcache.v1.client.transfer_context.base import compute_kv_layout

    with pytest.raises(ValueError, match="kv_caches is empty"):
        compute_kv_layout({})


def test_sglang_unified_gather_scatter_roundtrip() -> None:
    """Engine-driven copies preserve SGLang's independent K/V components."""
    # First Party
    from lmcache.v1.client.transfer_context.base import (
        compute_kv_layout,
        gather_paged_kv_to_cpu,
        scatter_cpu_to_paged_kv,
    )

    shape = (8, 4, 2, 3)
    numel = 8 * 4 * 2 * 3
    source = {
        "k_0": torch.arange(numel, dtype=torch.float32)
        .reshape(shape)
        .to(torch_device_type),
        "v_0": torch.arange(numel, dtype=torch.float32)
        .add(numel)
        .reshape(shape)
        .to(torch_device_type),
    }
    layout_hints: LayoutHints = {}
    block_size, num_layers, hidden_dim, _, engine_kv_format, kv_size = (
        compute_kv_layout(
            source,
            layout_hints=layout_hints,
            engine_type=EngineType.SGLANG,
        )
    )

    assert (block_size, num_layers, hidden_dim, kv_size) == (4, 2, 6, 1)
    assert engine_kv_format == lmcache_native.EngineKVFormat.NL_X_NB_BS_NH_HS

    gathered = gather_paged_kv_to_cpu(
        source,
        [0, 1],
        blocks_per_chunk=2,
        layout_hints=layout_hints,
        engine_kv_format=engine_kv_format,
        engine_type=EngineType.SGLANG,
    )
    destination = {name: torch.zeros_like(tensor) for name, tensor in source.items()}
    scatter_cpu_to_paged_kv(
        destination,
        [4, 5],
        gathered,
        blocks_per_chunk=2,
        layout_hints=layout_hints,
        engine_kv_format=engine_kv_format,
        engine_type=EngineType.SGLANG,
    )

    for name in source:
        assert torch.equal(source[name][0], destination[name][4])
        assert torch.equal(source[name][1], destination[name][5])


@pytest.mark.parametrize(
    (
        "builder_fn",
        "skip_tokens",
        "expected_unchanged_blocks",
        "expected_copied_blocks",
    ),
    [
        pytest.param(
            lambda: _make_kv_caches(
                num_layers=2,
                num_blocks=8,
                block_size=4,
                num_heads=4,
                head_size=4,
            ),
            8,
            [0, 1],
            [2, 3],
            id="nhd-skip-two-blocks",
        ),
        pytest.param(
            lambda: _make_mla_kv_caches(
                num_layers=2, num_blocks=8, block_size=4, hidden_size=16
            ),
            8,
            [0, 1],
            [2, 3],
            id="mla-skip-two-blocks",
        ),
        pytest.param(
            lambda: _make_mla_kv_caches(
                num_layers=2, num_blocks=8, block_size=4, hidden_size=16
            ),
            40,
            [0, 1, 2, 3],
            [],
            id="mla-skip-past-chunk",
        ),
    ],
)
def test_scatter_respects_skip_first_n_tokens(
    builder_fn: Callable[[], dict[str, torch.Tensor]],
    skip_tokens: int,
    expected_unchanged_blocks: list[int],
    expected_copied_blocks: list[int],
) -> None:
    """Ensure scatter honors skip_first_n_tokens and preserves skipped blocks."""
    # First Party
    from lmcache.v1.client.transfer_context.base import (
        gather_paged_kv_to_cpu,
        scatter_cpu_to_paged_kv,
    )

    source = {k: v.to(torch_device_type) for k, v in builder_fn().items()}
    destination = {
        name: torch.full_like(tensor, 999.0) for name, tensor in source.items()
    }
    gathered = gather_paged_kv_to_cpu(source, [0, 1, 2, 3], blocks_per_chunk=4)
    scatter_cpu_to_paged_kv(
        destination,
        [0, 1, 2, 3],
        gathered,
        blocks_per_chunk=4,
        skip_first_n_tokens=skip_tokens,
    )

    for name in destination:
        for block_idx in expected_unchanged_blocks:
            if destination[name].dim() == 5:
                assert torch.all(destination[name][:, block_idx] == 999.0)
            else:
                assert torch.all(destination[name][block_idx] == 999.0)
        for block_idx in expected_copied_blocks:
            if destination[name].dim() == 5:
                assert torch.allclose(
                    destination[name][:, block_idx], source[name][:, block_idx]
                )
            else:
                assert torch.allclose(
                    destination[name][block_idx],
                    source[name][block_idx],
                )


@pytest.mark.parametrize(
    ("builder_fn", "layout_hints"),
    [
        pytest.param(
            lambda: _make_hnd_kv_caches(num_layers=2, num_blocks=4, block_size=4),
            {"kv_layout": "HND"},
            id="hnd",
        ),
        pytest.param(
            lambda: _make_mla_kv_caches(
                num_layers=2, num_blocks=4, block_size=4, hidden_size=16
            ),
            None,
            id="mla",
        ),
    ],
)
def test_scatter_rounds_down_partial_block_skip_first_n_tokens(
    builder_fn: Callable[[], dict[str, torch.Tensor]],
    layout_hints: "LayoutHints | None",
) -> None:
    """Scatter rounds non-block-aligned prefix skips down to whole blocks."""
    # First Party
    from lmcache.v1.client.transfer_context.base import (
        gather_paged_kv_to_cpu,
        scatter_cpu_to_paged_kv,
    )

    source = {k: v.to(torch_device_type) for k, v in builder_fn().items()}
    destination = {
        name: torch.full_like(tensor, 999.0) for name, tensor in source.items()
    }
    gathered = gather_paged_kv_to_cpu(
        source,
        [0, 1],
        blocks_per_chunk=2,
        layout_hints=layout_hints,
    )
    scatter_cpu_to_paged_kv(
        destination,
        [0, 1],
        gathered,
        blocks_per_chunk=2,
        skip_first_n_tokens=2,
        layout_hints=layout_hints,
    )

    for name in destination:
        for block_idx in (0, 1):
            if destination[name].dim() == 5:
                assert torch.allclose(
                    destination[name][:, block_idx],
                    source[name][:, block_idx],
                )
            else:
                assert torch.allclose(
                    destination[name][block_idx],
                    source[name][block_idx],
                )
        for block_idx in (2, 3):
            if destination[name].dim() == 5:
                assert torch.all(destination[name][:, block_idx] == 999.0)
            else:
                assert torch.all(destination[name][block_idx] == 999.0)


@pytest.fixture
def stub_lmcache_native() -> Any:
    """Stub native modules so server imports work in source-only test runs."""
    module = type(sys)("lmcache.lmcache_native")
    module.PageBufferShapeDesc = type("PageBufferShapeDesc", (), {})  # type: ignore[attr-defined]
    module.KernelGroupSpec = type(  # type: ignore[attr-defined]
        "KernelGroupSpec",
        (),
        {"__init__": lambda self, *args, **kwargs: None},
    )
    module.TTLLock = type("TTLLock", (), {})  # type: ignore[attr-defined]
    module.Bitmap = type("Bitmap", (), {})  # type: ignore[attr-defined]
    module.PeriodicEventNotifier = type(  # type: ignore[attr-defined]
        "PeriodicEventNotifier", (), {}
    )

    class TransferDirection(IntEnum):
        H2D = 0
        D2H = 1

    module.TransferDirection = TransferDirection  # type: ignore[attr-defined]
    with patch.dict(
        sys.modules,
        {
            "lmcache.lmcache_native": module,
            "cupy": MagicMock(),
        },
    ):
        yield


@pytest.fixture
def server_module_factory(
    stub_lmcache_native: Any,
) -> Iterator[ServerModuleFactory]:
    """Create a patched server module/context with configurable mocks."""
    # Standard
    from contextlib import ExitStack

    # First Party
    from lmcache.v1.multiprocess.engine_context import MPCacheServerContext
    from lmcache.v1.multiprocess.modules.engine_driven_transfer import (
        EngineDrivenTransferModule,
    )

    stack = ExitStack()

    def _create(
        *,
        storage_manager_config: "StorageManagerConfig | None" = None,
        chunk_size: int = 8,
        object_keys: list[str] | None = None,
        mock_storage: MagicMock | None = None,
        mock_session: MagicMock | None = None,
    ) -> tuple[
        "EngineDrivenTransferModule", MagicMock, MagicMock, "MPCacheServerContext"
    ]:
        """Create a patched module/context plus storage/session mocks.

        Args:
            storage_manager_config: Optional engine storage config override.
            chunk_size: Engine chunk size passed to context construction.
            object_keys: Keys returned from ``ipc_key_to_object_keys`` patch.
            mock_storage: Optional storage mock instance to inject.
            mock_session: Optional session mock instance to inject.

        Returns ``(module, mock_storage, mock_session, ctx)``.
        """
        mock_storage = mock_storage or MagicMock()
        if mock_session is None:
            mock_session = MagicMock()
            mock_session.get_hashes.return_value = [b"h"]

        stack.enter_context(
            patch(
                "lmcache.v1.multiprocess.engine_context.StorageManager",
                return_value=mock_storage,
            )
        )
        session_cls = stack.enter_context(
            patch("lmcache.v1.multiprocess.engine_context.SessionManager")
        )
        stack.enter_context(
            patch("lmcache.v1.multiprocess.engine_context.get_event_bus")
        )
        stack.enter_context(
            patch(
                "lmcache.v1.multiprocess.engine_context.ipc_key_to_object_keys",
                return_value=[object_keys or ["obj"]],
            )
        )

        session_cls.return_value.get_or_create.return_value = mock_session
        if storage_manager_config is None:
            storage_manager_config = MagicMock()
            # GDS L1 is off in these tests. A bare MagicMock would auto-vivify
            # gds_l1_config to a truthy mock, making MPCacheServerContext attempt
            # real cuFile init; pin it to None so GDS init stays a no-op.
            storage_manager_config.l1_manager_config.gds_l1_config = None
        ctx = MPCacheServerContext(
            storage_manager_config=storage_manager_config,
            chunk_size=chunk_size,
        )
        module = EngineDrivenTransferModule(ctx)
        stack.callback(module.close)

        return module, mock_storage, mock_session, ctx

    yield _create  # type: ignore[misc]
    stack.close()


@pytest.mark.parametrize(
    ("config_kwargs", "expected_pool_info"),
    [
        pytest.param(
            {"shm_name": "/test_pool", "pool_size": 1024},
            {"shm_name": "lmcache_l1_pool_test_pool", "pool_size": 1024},
            id="non-lazy",
        ),
        pytest.param(
            {
                "shm_name": "lmcache_l1_pool_existing",
                "pool_size": 2048,
                "use_lazy": True,
            },
            {"shm_name": "", "pool_size": 0},
            id="lazy",
        ),
    ],
)
def test_engine_context_shm_pool_info(
    stub_lmcache_native: Any,
    config_kwargs: dict[str, Any],
    expected_pool_info: dict[str, Any],
) -> None:
    """Ensure engine context computes SHM pool metadata for lazy and non-lazy modes."""
    # First Party
    from lmcache.v1.multiprocess.engine_context import MPCacheServerContext

    with patch(
        "lmcache.v1.distributed.config.current_device_spec",
        MagicMock(is_pin_supported=True),
    ):
        config = _make_storage_manager_config(**config_kwargs)

    with (
        patch("lmcache.v1.multiprocess.engine_context.StorageManager"),
        patch("lmcache.v1.multiprocess.engine_context.TokenHasher"),
        patch("lmcache.v1.multiprocess.engine_context.SessionManager"),
        patch("lmcache.v1.multiprocess.engine_context.get_event_bus"),
    ):
        ctx = MPCacheServerContext(storage_manager_config=config, chunk_size=16)

    assert ctx.shm_pool_info == expected_pool_info


def test_server_register_and_find_non_cuda_context_layout(
    stub_lmcache_native: Any,
    server_module_factory: ServerModuleFactory,
) -> None:
    """Ensure backend-agnostic registration stores metadata and lookup finds layout."""
    module, _, _, ctx = server_module_factory(chunk_size=16)
    payload = _default_register_payload(
        instance_id=1, chunk_size=16, num_physical_slots=16
    )
    response = module.register_kv_cache_engine_driven_context(
        msgspec.structs.replace(payload, worker_set_id="")
    )
    module.register_kv_cache_engine_driven_context(payload)
    with pytest.raises(InvalidRequestError, match="worker_set_id cannot change"):
        module.register_kv_cache_engine_driven_context(
            msgspec.structs.replace(payload, worker_set_id="p1")
        )
    assert response.shm_name == ""
    assert response.pool_size == 0

    layout = ctx.layout_desc_registry.find("m", 1)
    assert layout is not None
    assert layout.shapes[0] == torch.Size([2, 2, 16, 16])
    assert ctx.layout_desc_registry.get_chunk_size("m", 1) == 16


def test_server_rejects_invalid_single_group_chunk_geometry(
    server_module_factory: ServerModuleFactory,
) -> None:
    """Server rejects logical chunks that the single-group layout cannot hold."""
    module, _, _, _ = server_module_factory(chunk_size=256)
    payload = _default_register_payload(
        instance_id=11,
        chunk_size=300,
        num_physical_slots=300,
        block_size=16,
    )

    with pytest.raises(ValueError, match="multiple of block_size"):
        module.register_kv_cache_engine_driven_context(payload)


def test_server_register_uses_worker_physical_slots(
    stub_lmcache_native: Any,
    server_module_factory: ServerModuleFactory,
) -> None:
    """Server keeps physical slots separate from the logical chunk size."""
    module, _, _, ctx = server_module_factory(chunk_size=256)
    payload = _default_register_payload(
        instance_id=11,
        chunk_size=256,
        num_physical_slots=128,
    )

    module.register_kv_cache_engine_driven_context(payload)

    layout = ctx.layout_desc_registry.find("m", 1)
    assert layout is not None
    assert layout.shapes[0] == torch.Size([2, 2, 128, 16])


def test_register_multigroup_sizes_object_group_count(
    stub_lmcache_native: Any,
    server_module_factory: ServerModuleFactory,
) -> None:
    """A hybrid-KV registration must size the layout registry to
    ``len(group_layouts)`` object groups. The lookup/prefetch path fans out over
    the registered AttnWindowDesc's group count, while store/retrieve fan out
    over the worker's groups; if the desc keeps its single-group default, every
    group past 0 is never prefetched and misses at retrieve."""
    # First Party
    from lmcache.v1.common.custom_types import (
        GroupLayout,
        RegisterEngineDrivenContextPayload,
    )

    module, _, _, ctx = server_module_factory(chunk_size=16)
    group = GroupLayout(
        num_layers=1,
        hidden_dim_size=16,
        dtype_str="float32",
        tokens_per_block=4,
        num_physical_slots=16,
    )
    module.register_kv_cache_engine_driven_context(
        RegisterEngineDrivenContextPayload(
            instance_id=1,
            model_name="m",
            world_size=1,
            block_size=4,
            num_layers=2,
            hidden_dim_size=16,
            dtype_str="float32",
            use_mla=False,
            chunk_size=16,
            num_physical_slots=16,
            group_layouts=[group, group],
        )
    )

    assert ctx.layout_desc_registry.find_attn_desc("m", 1).num_object_groups == 2
    group_descs = ctx.layout_desc_registry.find_group_layout_descs("m", 1)
    assert group_descs is not None
    assert set(group_descs) == {0, 1}


@pytest.mark.parametrize("physical_slots", [2, 64])
def test_register_group_physical_slots(
    server_module_factory: ServerModuleFactory, physical_slots: int
) -> None:
    """Group object sizes use physical slots without changing logical windows."""
    # First Party
    from lmcache.v1.common.custom_types import GroupLayout

    module, _, _, ctx = server_module_factory(chunk_size=512)
    payload = _default_register_payload(
        instance_id=1, chunk_size=512, num_physical_slots=512
    )
    payload.group_layouts = [
        GroupLayout(
            num_layers=1,
            hidden_dim_size=16,
            dtype_str="uint8",
            tokens_per_block=256,
            window_tokens=256,
            kv_size=1,
            window_chunks=1,
            num_physical_slots=physical_slots,
        )
    ]
    module.register_kv_cache_engine_driven_context(payload)
    layouts = ctx.layout_desc_registry.find_group_layout_descs("m", 1)
    assert layouts is not None
    assert layouts[0].shapes == [torch.Size([1, physical_slots, 16])]
    assert layouts[0].dtypes == [torch.uint8]


def _group_obj_key(group: int, chunk: int) -> Any:
    # First Party
    from lmcache.v1.distributed.api import ObjectKey

    return ObjectKey(
        chunk_hash=ObjectKey.IntHash2Bytes(chunk),
        model_name="m",
        kv_rank=0,
        object_group_id=group,
    )


def _register_windowed_three_group_instance(module: Any) -> None:
    # First Party
    from lmcache.v1.common.custom_types import (
        GroupLayout,
        RegisterEngineDrivenContextPayload,
    )

    def _group(window_chunks: int) -> GroupLayout:
        return GroupLayout(
            num_layers=1,
            hidden_dim_size=16,
            dtype_str="float32",
            tokens_per_block=4,
            num_physical_slots=16,
            window_chunks=window_chunks,
        )

    module.register_kv_cache_engine_driven_context(
        RegisterEngineDrivenContextPayload(
            instance_id=1,
            model_name="m",
            world_size=1,
            block_size=4,
            num_layers=3,
            hidden_dim_size=16,
            dtype_str="float32",
            use_mla=False,
            chunk_size=16,
            num_physical_slots=16,
            group_layouts=[_group(0), _group(2), _group(1)],
        )
    )


def test_prepare_retrieve_serves_each_group_window(
    stub_lmcache_native: Any,
    server_module_factory: ServerModuleFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The server hands the strategy only each group's in-window suffix, the
    chunks prefetch locked, with each group's first chunk position."""
    module, _, _, _ = server_module_factory(chunk_size=16)
    _register_windowed_three_group_instance(module)
    keys = [[_group_obj_key(g, c) for c in range(4)] for g in range(3)]
    monkeypatch.setattr(
        module, "_group_keys_for", lambda entry, key: [list(k) for k in keys]
    )
    strategy = MagicMock()
    module._strategies[1] = strategy

    module.prepare_retrieve(_default_key(), 1)

    kwargs = strategy.prepare_retrieve.call_args.kwargs
    assert kwargs["group_keys"] == [keys[0], keys[1][2:], keys[2][3:]]
    assert kwargs["group_first_chunk"] == [0, 2, 3]

    # A page keeps the windows of the whole key and serves its slice of each.
    module.prepare_retrieve(_default_key(tokens=64), 1, 1, 2)

    kwargs = strategy.prepare_retrieve.call_args.kwargs
    assert kwargs["group_keys"] == [keys[0][1:3], keys[1][2:3], []]
    assert kwargs["group_first_chunk"] == [1, 2, 3]


def test_prepare_store_validates_skipped_chunks(
    stub_lmcache_native: Any,
    server_module_factory: ServerModuleFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module, _, _, _ = server_module_factory(chunk_size=16)
    _register_windowed_three_group_instance(module)
    keys = [[_group_obj_key(g, c) for c in range(4)] for g in range(3)]
    monkeypatch.setattr(
        module, "_group_keys_for", lambda entry, key: [list(k) for k in keys]
    )
    strategy = MagicMock()
    module._strategies[1] = strategy

    module.prepare_store(_default_key(), 1, ((), (0, 1), (0, 1, 2)))
    assert strategy.prepare_store.call_args.kwargs["skipped_chunks"] == (
        (),
        (0, 1),
        (0, 1, 2),
    )
    with pytest.raises(ValueError, match="2 groups for 3 registered"):
        module.prepare_store(_default_key(), 1, ((), (0,)))
    with pytest.raises(ValueError, match="outside its 4 chunks"):
        module.prepare_store(_default_key(), 1, ((), (4,), ()))


def test_register_multigroup_registers_group_windows_and_kinds(
    stub_lmcache_native: Any,
    server_module_factory: ServerModuleFactory,
) -> None:
    """The server registers each group's own window and kind, so lookup and
    prefetch need only a sliding-window or recurrent group's trailing chunks,
    and it tells the worker which block ID it treats as absent."""
    # First Party
    from lmcache.v1.common.custom_types import (
        GroupLayout,
        RegisterEngineDrivenContextPayload,
    )

    module, _, _, ctx = server_module_factory(chunk_size=16)
    ctx._null_block_id = 7

    def _group(window_chunks: int, recurrent: bool) -> GroupLayout:
        return GroupLayout(
            num_layers=1,
            hidden_dim_size=16,
            dtype_str="float32",
            tokens_per_block=4,
            num_physical_slots=16,
            window_chunks=window_chunks,
            recurrent=recurrent,
        )

    response = module.register_kv_cache_engine_driven_context(
        RegisterEngineDrivenContextPayload(
            instance_id=1,
            model_name="m",
            world_size=1,
            block_size=4,
            num_layers=3,
            hidden_dim_size=16,
            dtype_str="float32",
            use_mla=False,
            chunk_size=16,
            num_physical_slots=16,
            group_layouts=[_group(0, False), _group(2, False), _group(1, True)],
        )
    )

    attn_desc = ctx.layout_desc_registry.find_attn_desc("m", 1)
    assert attn_desc.num_chunks_in_sw == [-1, 2, 1]
    assert attn_desc.group_kinds == ("attention", "attention", "recurrent")
    assert response.null_block_id == 7


@pytest.mark.parametrize(
    ("use_mla", "kv_sizes", "expected_planes"),
    [
        # A two-plane K/V group beside a one-plane index cache: each group
        # keeps its own plane count whatever the top-level flag says.
        (False, [2, 1], [2, 1]),
        (True, [2, 1], [2, 1]),
        # Legacy workers report 0 and keep the top-level flag's sizing.
        (False, [0, 0], [2, 2]),
        (True, [0, 0], [1, 1]),
    ],
)
def test_register_multigroup_sizes_each_group_by_its_kv_size(
    stub_lmcache_native: Any,
    server_module_factory: ServerModuleFactory,
    use_mla: bool,
    kv_sizes: list[int],
    expected_planes: list[int],
) -> None:
    """The server must size each group from its own ``kv_size``, not from the
    top-level ``use_mla``, or a mixed-plane model reserves one group with the
    wrong shape and every inline store for it fails on the shape check."""
    # First Party
    from lmcache.v1.common.custom_types import (
        GroupLayout,
        RegisterEngineDrivenContextPayload,
    )

    module, _, _, ctx = server_module_factory(chunk_size=16)
    module.register_kv_cache_engine_driven_context(
        RegisterEngineDrivenContextPayload(
            instance_id=1,
            model_name="m",
            world_size=1,
            block_size=4,
            num_layers=2,
            hidden_dim_size=16,
            dtype_str="float32",
            use_mla=use_mla,
            chunk_size=16,
            num_physical_slots=16,
            group_layouts=[
                GroupLayout(
                    num_layers=1,
                    hidden_dim_size=16,
                    dtype_str="float32",
                    tokens_per_block=4,
                    num_physical_slots=16,
                    kv_size=kv_size,
                )
                for kv_size in kv_sizes
            ],
        )
    )

    group_descs = ctx.layout_desc_registry.find_group_layout_descs("m", 1)
    assert group_descs is not None
    expected = {
        gid: torch.Size([1, 16, 16]) if planes == 1 else torch.Size([2, 1, 16, 16])
        for gid, planes in enumerate(expected_planes)
    }
    assert {gid: desc.shapes[0] for gid, desc in group_descs.items()} == expected


def test_server_store_and_retrieve_cpu_chunks(
    stub_lmcache_native: Any,
    server_module_factory: ServerModuleFactory,
) -> None:
    """Validate mocked server-side CPU chunk store and retrieve behavior."""
    mock_storage = MagicMock()
    target_tensor = torch.zeros(2, 2, 8, 16)
    mock_memory_obj = MagicMock()
    mock_memory_obj.tensor = target_tensor
    mock_storage.reserve_write.return_value = ({"obj": mock_memory_obj}, {"obj": 0})

    mock_storage.unsafe_read.side_effect = lambda keys, l1_owners=None: (
        list(keys),
        [mock_memory_obj],
    )
    mock_session = MagicMock()
    mock_session.get_hashes.return_value = [b"h"]
    module, _, _, _ = server_module_factory(
        mock_storage=mock_storage,
        mock_session=mock_session,
    )
    module.register_kv_cache_engine_driven_context(
        _default_register_payload(instance_id=2)
    )
    payload = torch.ones(2, 2, 8, 16)
    key = _default_key()
    store_ok = module.commit_store(key, 2, encode_tensors([payload]))
    response = module.prepare_retrieve(key, 2)
    success = response.success
    cpu_data = response.data

    assert isinstance(store_ok, bool)
    assert torch.allclose(mock_memory_obj.tensor, payload)

    assert success is True
    recovered_chunks = decode_tensors(
        cpu_data,
        expected_shape=payload.shape,
        expected_dtype=payload.dtype,
        expected_count=1,
    )
    assert len(recovered_chunks) == 1
    assert torch.allclose(recovered_chunks[0], payload)


@pytest.mark.parametrize("use_shm", [False, True], ids=["inline", "shm"])
def test_server_publishes_transfer_events(
    server_module_factory: ServerModuleFactory,
    use_shm: bool,
) -> None:
    """Prepare/commit pairs report payload bytes and successful object counts."""
    tensors = [torch.ones(2, 2, 16, 16) for _ in range(2)]
    objects = []
    for index, tensor in enumerate(tensors):
        memory_obj = MagicMock()
        memory_obj.tensor = tensor
        memory_obj.shm_offset = index * tensor.nbytes
        memory_obj.shm_byte_length = tensor.nbytes
        objects.append(memory_obj)
    keys = ["obj0", "obj1"]
    storage = MagicMock()
    storage.reserve_write.return_value = (
        dict(zip(keys, objects, strict=True)),
        dict.fromkeys(keys, 0),
    )
    storage.unsafe_read.return_value = (keys, objects)
    module, _, _, ctx = server_module_factory(
        storage_manager_config=_make_storage_manager_config(
            shm_name="events" if use_shm else "", pool_size=8192
        ),
        object_keys=keys,
        mock_storage=storage,
    )
    module.register_kv_cache_engine_driven_context(
        _default_register_payload(instance_id=2, chunk_size=16, num_physical_slots=16)
    )
    key = _default_key(tokens=32)
    events: list[Event] = []
    with patch.object(ctx.event_bus, "publish", side_effect=events.append):
        module.prepare_store(key, 2)
        assert module.commit_store(key, 2, b"" if use_shm else encode_tensors(tensors))
        assert module.prepare_retrieve(key, 2).success
        assert module.commit_retrieve(key, 2)
    assert [event.event_type for event in events] == [
        EventType.MP_STORE_SUBMITTED,
        EventType.MP_STORE_START,
        EventType.MP_STORE_END,
        EventType.MP_RETRIEVE_SUBMITTED,
        EventType.MP_RETRIEVE_START,
        EventType.MP_RETRIEVE_END,
    ]
    for start, end, count_name in (
        (events[1], events[2], "stored_count"),
        (events[4], events[5], "retrieved_count"),
    ):
        assert start.session_id == end.session_id == key.request_id
        assert start.metadata["transfer_key"] == end.metadata["transfer_key"]
        assert end.metadata[count_name] == 2
        assert end.metadata["total_bytes"] == sum(tensor.nbytes for tensor in tensors)
        assert end.metadata["num_tokens"] == 32
        assert end.metadata["engine_id"] == 2
        assert end.metadata["device"] == "cpu"
    assert events[1].metadata["transfer_key"] != events[4].metadata["transfer_key"]


def test_server_pages_inline_store_and_retrieve(
    server_module_factory: ServerModuleFactory,
) -> None:
    """Each page touches only its chunks, and the transfer is observed once."""
    keys = ["obj0", "obj1", "obj2"]
    tensors = [torch.full((2, 2, 8, 16), float(i)) for i in range(3)]
    objects = {}
    for key_name in keys:
        memory_obj = MagicMock()
        memory_obj.tensor = torch.zeros(2, 2, 8, 16)
        objects[key_name] = memory_obj
    storage = MagicMock()
    storage.reserve_write.side_effect = lambda obj_keys, _layout: (
        {k: objects[k] for k in obj_keys},
        dict.fromkeys(obj_keys, 0),
    )

    storage.unsafe_read.side_effect = lambda obj_keys, l1_owners=None: (
        list(obj_keys),
        [objects[k] for k in obj_keys],
    )
    module, _, _, ctx = server_module_factory(
        storage_manager_config=_make_storage_manager_config(),
        object_keys=keys,
        mock_storage=storage,
    )
    module.register_kv_cache_engine_driven_context(
        _default_register_payload(instance_id=2)
    )
    key = _default_key(tokens=24)
    events: list[Event] = []
    with patch.object(ctx.event_bus, "publish", side_effect=events.append):
        module.prepare_store(key, 2)
        assert module.commit_store(key, 2, encode_tensors(tensors[:2]), 0, 2)
        assert storage.reserve_write.call_args.args[0] == keys[:2]
        assert EventType.MP_STORE_END not in [e.event_type for e in events]
        assert module.commit_store(key, 2, encode_tensors(tensors[2:]), 2, 0)
        assert storage.reserve_write.call_args.args[0] == keys[2:]

        pages = [
            module.prepare_retrieve(key, 2, 0, 2),
            module.prepare_retrieve(key, 2, 2, 0),
        ]
        assert module.commit_retrieve(key, 2)
    retrieved = [
        chunk
        for page, count in zip(pages, (2, 1), strict=True)
        for chunk in decode_tensors(
            page.data,
            expected_shape=tensors[0].shape,
            expected_dtype=tensors[0].dtype,
            expected_count=count,
        )
    ]
    assert all(torch.equal(a, b) for a, b in zip(retrieved, tensors, strict=True))
    assert [event.event_type for event in events] == [
        EventType.MP_STORE_SUBMITTED,
        EventType.MP_STORE_START,
        EventType.MP_STORE_END,
        EventType.MP_RETRIEVE_SUBMITTED,
        EventType.MP_RETRIEVE_START,
        EventType.MP_RETRIEVE_END,
    ]
    assert events[2].metadata["stored_count"] == 3
    assert events[5].metadata["retrieved_count"] == 3
    with pytest.raises(ValueError, match="outside"):
        module.commit_store(key, 2, b"", 2, 5)


def test_server_page_range_uses_registered_chunk_size(
    server_module_factory: ServerModuleFactory,
) -> None:
    """Page bounds use the engine's registered size, not the server default."""
    module, _, _, _ = server_module_factory(chunk_size=8)
    module.register_kv_cache_engine_driven_context(
        _default_register_payload(
            instance_id=2,
            chunk_size=16,
            num_physical_slots=16,
        )
    )

    with pytest.raises(ValueError, match="outside the key's 4 chunks"):
        module.prepare_retrieve(_default_key(tokens=64), 2, 4, 1)


@pytest.mark.parametrize("fails", [False, True])
def test_inline_retrieve_holds_read_locks_while_encoding(fails: bool) -> None:
    """The chunks alias L1 memory, so their read locks outlive the encoding."""
    obj_key = _group_obj_key(0, 0)
    storage = MagicMock()
    storage.unsafe_read.side_effect = lambda keys, l1_owners=None: (
        list(keys),
        [MagicMock(tensor=torch.zeros(2, 2))],
    )
    strategy = server_transfer.InlineTransferStrategy(storage)

    def encode(_tensors: list[torch.Tensor]) -> bytes:
        storage.finish_read.assert_not_called()
        if fails:
            raise ValueError("encode failed")
        return b"data"

    with patch.object(server_transfer, "encode_tensors", side_effect=encode):
        with pytest.raises(ValueError) if fails else nullcontext():
            strategy.prepare_retrieve(
                _default_key(), 2, lambda _key, _hasher: [obj_key], MagicMock()
            )

    storage.finish_read.assert_called_once_with([obj_key], l1_owners=None)


@pytest.mark.parametrize(
    ("failure", "expected_released"),
    [
        ("miss", [["obj0"], ["obj2"]]),
        ("raise", [["obj0"], ["obj2"]]),
        # The failing page covers obj1 and obj2 but only obj1 is still
        # readable: exactly the read subset is released.
        ("partial", [["obj0"], ["obj1"]]),
    ],
)
def test_server_failed_retrieve_page_releases_later_pages(
    server_module_factory: ServerModuleFactory,
    failure: str,
    expected_released: list[list[str]],
) -> None:
    """A failed page ends the retrieve and releases the pages the worker
    skips, plus the keys of the failed page that were read."""
    keys = ["obj0", "obj1", "obj2"]
    objects = {k: MagicMock(tensor=torch.zeros(2, 2, 8, 16)) for k in keys}
    storage = MagicMock()

    def read(
        obj_keys: list[str], l1_owners: object = None
    ) -> tuple[list[str], list[MagicMock]]:
        if obj_keys == ["obj1"]:
            if failure == "raise":
                raise RuntimeError("read failed")
            return [], []
        if obj_keys == ["obj1", "obj2"]:
            return ["obj1"], [objects["obj1"]]
        return list(obj_keys), [objects[k] for k in obj_keys]

    storage.unsafe_read.side_effect = read
    module, _, _, ctx = server_module_factory(
        storage_manager_config=_make_storage_manager_config(),
        object_keys=keys,
        mock_storage=storage,
    )
    module.register_kv_cache_engine_driven_context(
        _default_register_payload(instance_id=2)
    )
    key = _default_key(tokens=24)
    events: list[Event] = []
    with patch.object(ctx.event_bus, "publish", side_effect=events.append):
        assert module.prepare_retrieve(key, 2, 0, 1).success
        if failure == "raise":
            with pytest.raises(RuntimeError):
                module.prepare_retrieve(key, 2, 1, 1)
        else:
            count = 2 if failure == "partial" else 1
            assert not module.prepare_retrieve(key, 2, 1, count).success
    released = [c.args[0] for c in storage.finish_read.call_args_list]
    assert released == expected_released
    assert [event.event_type for event in events] == [
        EventType.MP_RETRIEVE_SUBMITTED,
        EventType.MP_RETRIEVE_START,
        EventType.MP_RETRIEVE_END,
    ]
    assert events[-1].metadata["retrieved_count"] == 0


def test_server_page_without_inline_data_releases_later_pages(
    server_module_factory: ServerModuleFactory,
) -> None:
    """An SHM server's answer to an inline worker's first page ends the retrieve."""
    keys = ["obj0", "obj1", "obj2"]
    storage = MagicMock()
    module, _, _, _ = server_module_factory(
        storage_manager_config=_make_storage_manager_config(),
        object_keys=keys,
        mock_storage=storage,
    )
    module.register_kv_cache_engine_driven_context(
        _default_register_payload(instance_id=2)
    )
    _, strategy = module._resolve_for_transfer(2)
    shm_answer = PrepareRetrieveResponse(success=True, data=b"", context={})
    with patch.object(strategy, "prepare_retrieve", return_value=shm_answer):
        module.prepare_retrieve(_default_key(tokens=24), 2, 0, 1)
    released = [c.args[0] for c in storage.finish_read.call_args_list]
    assert released == [["obj1", "obj2"]]


@pytest.mark.parametrize("pages_read", [1, 3])
def test_server_commit_after_failed_retrieve_records_failure(
    server_module_factory: ServerModuleFactory, pages_read: int
) -> None:
    """A worker that fails after a page the server served, e.g. on a timeout,
    leaves no read lock on the unread pages and the retrieve counts as failed."""
    keys = ["obj0", "obj1", "obj2"]
    objects = {k: MagicMock(tensor=torch.zeros(2, 2, 8, 16)) for k in keys}
    storage = MagicMock()

    storage.unsafe_read.side_effect = lambda obj_keys, l1_owners=None: (
        list(obj_keys),
        [objects[k] for k in obj_keys],
    )
    module, _, _, ctx = server_module_factory(
        storage_manager_config=_make_storage_manager_config(),
        object_keys=keys,
        mock_storage=storage,
    )
    module.register_kv_cache_engine_driven_context(
        _default_register_payload(instance_id=2)
    )
    key = _default_key(tokens=24)
    events: list[Event] = []
    with patch.object(ctx.event_bus, "publish", side_effect=events.append):
        for page in range(pages_read):
            assert module.prepare_retrieve(key, 2, page, 1 if page < 2 else 0).success
        assert not module.commit_retrieve(key, 2, True)
    released = [c.args[0] for c in storage.finish_read.call_args_list]
    if pages_read == 1:
        assert released == [["obj0"], ["obj1", "obj2"]]
    else:
        assert released == [["obj0"], ["obj1"], ["obj2"]]
    assert events[-1].event_type == EventType.MP_RETRIEVE_END
    assert events[-1].metadata["retrieved_count"] == 0


@pytest.mark.parametrize("finish", ["invalid_commit", "unregister", "reap", "close"])
def test_server_closes_failed_transfer_events(
    server_module_factory: ServerModuleFactory,
    finish: str,
) -> None:
    """Failed commits and worker teardown close pending spans without volume."""
    module, _, _, ctx = server_module_factory(
        storage_manager_config=_make_storage_manager_config()
    )
    module.register_kv_cache_engine_driven_context(_default_register_payload())
    key = _default_key()
    events: list[Event] = []
    with patch.object(ctx.event_bus, "publish", side_effect=events.append):
        module.prepare_store(key, 1)
        if finish == "invalid_commit":
            with pytest.raises(msgspec.DecodeError):
                module.commit_store(key, 1, b"invalid")
        elif finish == "unregister":
            module.unregister_kv_cache(1)
        elif finish == "reap":
            module.touch_instance(1)
            assert module.reap_stale_instances(0.0, 0.0) == [1]
        else:
            module.close()
    assert [event.event_type for event in events] == [
        EventType.MP_STORE_SUBMITTED,
        EventType.MP_STORE_START,
        EventType.MP_STORE_END,
    ]
    assert events[-1].metadata["total_bytes"] == 0
    assert events[-1].metadata["stored_count"] == 0


@pytest.mark.parametrize("reap_timeout", [0.0, 30.0], ids=["no-reap", "reap"])
@pytest.mark.parametrize("operation", ["store", "retrieve"])
@pytest.mark.parametrize("use_shm", [False, True], ids=["inline", "shm"])
def test_transfer_observations_expire_independently_of_worker_reaping(
    server_module_factory: ServerModuleFactory,
    reap_timeout: float,
    operation: str,
    use_shm: bool,
) -> None:
    """Maintenance closes abandoned observations, not live workers or SHM locks.

    Recent observations remain active. Late commits still finalize storage
    after expiry, without reporting the same transfer's completion twice.
    """
    events: list[Event] = []
    tensor = torch.ones(2, 2, 8, 16)
    memory_obj = MagicMock(tensor=tensor, shm_offset=0, shm_byte_length=tensor.nbytes)

    key = _default_key()
    with (
        ExitStack() as patches,
        patch(
            "lmcache.v1.multiprocess.modules.engine_driven_transfer."
            "create_periodic_thread"
        ) as create_cleanup,
        patch(
            "lmcache.v1.multiprocess.modules.management.create_periodic_thread"
        ) as create_reaper,
        patch(
            "lmcache.v1.multiprocess.modules.engine_driven_transfer.time", wraps=time
        ) as clock,
    ):
        module, storage, _, ctx = server_module_factory(
            storage_manager_config=_make_storage_manager_config(
                shm_name="expiry" if use_shm else "", pool_size=8192
            )
        )
        patches.enter_context(
            patch.object(ctx.event_bus, "publish", side_effect=events.append)
        )
        storage.reserve_write.return_value = ({"obj": memory_obj}, {"obj": 0})
        storage.unsafe_read.return_value = (["obj"], [memory_obj])
        clock.monotonic.return_value = 1000.0
        module.register_kv_cache_engine_driven_context(_default_register_payload())
        management = ManagementModule(
            ctx,
            liveness_targets=[module],
            worker_reap_timeout_seconds=reap_timeout,
            worker_registration_grace_seconds=3600.0,
        )
        try:
            create_cleanup.assert_called_once()
            create_cleanup.return_value.start.assert_called_once()
            cleanup = create_cleanup.call_args.kwargs["execute_fn"]
            if reap_timeout > 0:
                create_reaper.assert_called_once()
            else:
                create_reaper.assert_not_called()
            if operation == "store":
                module.prepare_store(key, 1)
                end_type = EventType.MP_STORE_END
                count_name = "stored_count"
            else:
                assert module.prepare_retrieve(key, 1).success
                end_type = EventType.MP_RETRIEVE_END
                count_name = "retrieved_count"

            clock.monotonic.return_value = 1060.0
            if reap_timeout > 0:
                management.ping(1)
                create_reaper.call_args.kwargs["execute_fn"]()
            cleanup()
            assert not any(event.event_type == end_type for event in events)

            clock.monotonic.return_value = 1181.0
            if reap_timeout > 0:
                management.ping(1)
                create_reaper.call_args.kwargs["execute_fn"]()
            for _ in range(2):
                cleanup()
            ends = [event for event in events if event.event_type == end_type]
            assert len(ends) == 1
            assert ends[0].metadata["total_bytes"] == 0
            assert ends[0].metadata["num_tokens"] == 0
            assert ends[0].metadata[count_name] == 0
            assert (
                ends[0].metadata["transfer_key"] == events[1].metadata["transfer_key"]
            )
            assert module.tracked_instance_count() == 1
            assert management.report_status()["worker_liveness"]["enabled"] == (
                reap_timeout > 0
            )
            storage.finish_write.assert_not_called()
            if use_shm:
                storage.finish_read.assert_not_called()

            if operation == "store":
                data = b"" if use_shm else encode_tensors([tensor])
                assert module.commit_store(key, 1, data)
            else:
                assert module.commit_retrieve(key, 1)
            assert sum(event.event_type == end_type for event in events) == 1
            if use_shm:
                if operation == "store":
                    storage.finish_write.assert_called_once_with(
                        ["obj"], l1_owners={"obj": 0}
                    )
                else:
                    storage.finish_read.assert_called_once_with(["obj"])
        finally:
            management.close()
            module.close()
        create_cleanup.return_value.stop.assert_called_once()


@pytest.mark.parametrize(
    ("configured_ttl", "expected_ttl"),
    [(None, 600.0), (240, 240.0)],
    ids=["default-600s", "custom-l1-240s"],
)
def test_abandoned_shm_prepare_records_expire_after_write_lease_ttl(
    server_module_factory: ServerModuleFactory,
    configured_ttl: int | None,
    expected_ttl: float,
) -> None:
    """Abandoned SHM store PREPARE records expire once the L1 write lease elapses.

    Active workers that keep pinging remain registered, observation expiry at
    120s leaves live SHM write records intact, and write-lease expiry purges
    abandoned entries from ``_pending_shm_writes`` and aborts them rather than
    calling ``finish_write``.
    """
    tensor = torch.ones(2, 2, 8, 16)
    storage = MagicMock()
    if configured_ttl is not None:
        storage.l1_managers.return_value = [
            SimpleNamespace(
                config=SimpleNamespace(tag="_default", write_ttl_seconds=configured_ttl)
            )
        ]
    else:
        storage.l1_managers.return_value = []

    def _reserve_write(
        obj_keys: list[Any], _layout: Any
    ) -> tuple[dict[Any, MagicMock], dict[Any, int]]:
        out: dict[Any, MagicMock] = {}
        owners: dict[Any, int] = {}
        for idx, obj_key in enumerate(obj_keys):
            mem = MagicMock(
                tensor=tensor, shm_offset=idx * 4096, shm_byte_length=tensor.nbytes
            )
            out[obj_key] = mem
            owners[obj_key] = 0
        return out, owners

    storage.reserve_write.side_effect = _reserve_write

    with (
        patch(
            "lmcache.v1.multiprocess.modules.engine_driven_transfer."
            "create_periodic_thread"
        ) as create_cleanup,
        patch(
            "lmcache.v1.multiprocess.modules.management.create_periodic_thread"
        ) as create_reaper,
        patch(
            "lmcache.v1.multiprocess.modules.engine_driven_transfer.time", wraps=time
        ) as clock,
    ):
        module, _, _, ctx = server_module_factory(
            storage_manager_config=_make_storage_manager_config(
                shm_name="abandoned-prepare", pool_size=8192
            ),
            mock_storage=storage,
        )
        clock.monotonic.return_value = 1000.0
        module.register_kv_cache_engine_driven_context(_default_register_payload())
        management = ManagementModule(
            ctx,
            liveness_targets=[module],
            worker_reap_timeout_seconds=30.0,
            worker_registration_grace_seconds=3600.0,
        )
        try:
            # First Party
            from lmcache.v1.common.custom_types import IPCCacheServerKey

            cleanup = create_cleanup.call_args.kwargs["execute_fn"]
            reap = create_reaper.call_args.kwargs["execute_fn"]
            keys = [
                IPCCacheServerKey.from_token_ids(
                    "m",
                    1,
                    0,
                    [i + 1] * 8,
                    0,
                    8,
                    f"abandoned-{i}",
                )
                for i in range(3)
            ]
            for key in keys:
                resp = module.prepare_store(key, 1)
                assert len(resp.context["slots"]) == 1

            assert len(module._pending_shm_writes) == 3
            assert len(module._pending_shm_write_times) == 3

            # Past 120s observation timeout, still within write lease TTL.
            clock.monotonic.return_value = 1000.0 + 181.0
            management.ping(1)
            reap()
            summary_obs = cleanup()
            assert summary_obs.message == "expired=3"
            assert module.tracked_instance_count() == 1
            assert len(module._pending_shm_writes) == 3
            assert len(module._pending_shm_write_times) == 3
            storage.abort_write.assert_not_called()
            storage.finish_write.assert_not_called()

            # Past write lease TTL while worker stays alive.
            clock.monotonic.return_value = 1000.0 + expected_ttl + 1.0
            management.ping(1)
            reap()
            summary_ttl = cleanup()
            assert "expired_shm_writes=3" in summary_ttl.message
            assert module.tracked_instance_count() == 1
            assert len(module._pending_shm_writes) == 0
            assert len(module._pending_shm_write_times) == 0
            assert storage.abort_write.call_count == 3
            storage.finish_write.assert_not_called()

            # Late commit after expiry must fail without admitting unwritten data.
            assert module.commit_store(keys[0], 1, b"") is False
            storage.finish_write.assert_not_called()
        finally:
            management.close()
            module.close()


def test_late_shm_commit_store_rejected_after_write_lease_ttl_before_cleanup(
    server_module_factory: ServerModuleFactory,
) -> None:
    """A late SHM commit after write-lease expiry fails and aborts before cleanup."""
    tensor = torch.ones(2, 2, 8, 16)
    memory_obj = MagicMock(tensor=tensor, shm_offset=0, shm_byte_length=tensor.nbytes)
    memory_obj.get_l1_manager.return_value = 0

    with (
        patch(
            "lmcache.v1.multiprocess.modules.engine_driven_transfer."
            "create_periodic_thread"
        ),
        patch(
            "lmcache.v1.multiprocess.modules.engine_driven_transfer.time", wraps=time
        ) as clock,
    ):
        module, storage, _, _ = server_module_factory(
            storage_manager_config=_make_storage_manager_config(
                shm_name="late-commit", pool_size=8192
            )
        )
        storage.reserve_write.return_value = ({"obj": memory_obj}, {"obj": 0})
        clock.monotonic.return_value = 1000.0
        module.register_kv_cache_engine_driven_context(_default_register_payload())
        try:
            key = _default_key()
            resp = module.prepare_store(key, 1)
            assert len(resp.context["slots"]) == 1
            assert len(module._pending_shm_writes) == 1

            clock.monotonic.return_value = 1600.0
            assert module.commit_store(key, 1, b"") is False
            assert len(module._pending_shm_writes) == 0
            assert len(module._pending_shm_write_times) == 0
            storage.abort_write.assert_called_once_with(["obj"], l1_owners={"obj": 0})
            storage.finish_write.assert_not_called()
        finally:
            module.close()


def test_shm_prepare_store_overwrite_aborts_only_superseded_keys(
    server_module_factory: ServerModuleFactory,
) -> None:
    """Re-preparing the same transfer key aborts only keys not in the new set."""
    tensor = torch.ones(2, 2, 8, 16)

    def _mem() -> MagicMock:
        mem = MagicMock(tensor=tensor, shm_offset=0, shm_byte_length=tensor.nbytes)
        mem.get_l1_manager.return_value = 0
        return mem

    with patch(
        "lmcache.v1.multiprocess.modules.engine_driven_transfer.create_periodic_thread"
    ):
        module, storage, _, _ = server_module_factory(
            storage_manager_config=_make_storage_manager_config(
                shm_name="overwrite-prepare", pool_size=8192
            )
        )
        storage.reserve_write.side_effect = [
            ({"k1": _mem(), "k2": _mem()}, {"k1": 0, "k2": 0}),
            ({"k2": _mem(), "k3": _mem()}, {"k2": 0, "k3": 0}),
        ]
        module.register_kv_cache_engine_driven_context(_default_register_payload())
        try:
            key = _default_key()
            with patch.object(
                module,
                "_resolve_single_group_obj_keys",
                side_effect=[["k1", "k2"], ["k2", "k3"]],
            ):
                module.prepare_store(key, 1)
                module.prepare_store(key, 1)

            storage.abort_write.assert_called_once_with(["k1"], l1_owners={"k1": 0})
            assert module.commit_store(key, 1, b"") is True
            storage.finish_write.assert_called_once_with(
                ["k2", "k3"], l1_owners={"k2": 0, "k3": 0}
            )
        finally:
            module.close()


def test_server_pairs_interleaved_worker_transfers(
    server_module_factory: ServerModuleFactory,
) -> None:
    """Workers sharing a request retain distinct transfer keys through commit."""
    storage = MagicMock()
    storage.reserve_write.return_value = ({}, {})
    module, _, _, ctx = server_module_factory(
        storage_manager_config=_make_storage_manager_config(),
        mock_storage=storage,
    )
    for instance_id in (1, 2):
        module.register_kv_cache_engine_driven_context(
            _default_register_payload(instance_id)
        )
    key = _default_key()
    data = encode_tensors([torch.ones(2, 2, 8, 16)])
    events: list[Event] = []
    with patch.object(ctx.event_bus, "publish", side_effect=events.append):
        for instance_id in (1, 2):
            module.prepare_store(key, instance_id)
        for instance_id in (1, 2):
            assert module.commit_store(key, instance_id, data)
    starts = [event for event in events if event.event_type == EventType.MP_STORE_START]
    ends = [event for event in events if event.event_type == EventType.MP_STORE_END]
    assert len(starts) == len(ends) == 2
    assert starts[0].metadata["transfer_key"] != starts[1].metadata["transfer_key"]
    for start, end in zip(starts, ends, strict=True):
        assert start.metadata["engine_id"] == end.metadata["engine_id"]
        assert start.metadata["transfer_key"] == end.metadata["transfer_key"]


def test_server_commit_store_rejects_untyped_payload_before_storage_access(
    stub_lmcache_native: Any,
    server_module_factory: ServerModuleFactory,
) -> None:
    """A network-controlled untyped payload fails before storage is touched."""
    mock_storage = MagicMock()
    mock_session = MagicMock()
    mock_session.get_hashes.return_value = [b"h"]
    module, _, _, _ = server_module_factory(
        mock_storage=mock_storage,
        mock_session=mock_session,
    )
    module.register_kv_cache_engine_driven_context(
        _default_register_payload(instance_id=2)
    )
    with pytest.raises(msgspec.DecodeError):
        module.commit_store(_default_key(), 2, b"not-a-typed-tensor-envelope")

    mock_storage.reserve_write.assert_not_called()


def test_server_shm_commit_store_allows_noop_when_all_keys_exist(
    stub_lmcache_native: Any,
    server_module_factory: ServerModuleFactory,
) -> None:
    """Regression: repeated prompt after worker restart should no-op-store cleanly.

    When all object keys already exist in cache, SHM ``prepare_store`` reserves
    no new objects and returns empty slots (``{"slots": [], "chunk_indices": []}``).
    The worker sees an empty chunk_indices list, skips gather and commit entirely,
    so no entry leaks in ``_pending_shm_writes`` and no spurious error is logged.
    """
    mock_storage = MagicMock()
    # Empty reserve_write indicates all object keys already exist in cache.
    mock_storage.reserve_write.return_value = ({}, {})
    mock_session = MagicMock()
    mock_session.get_hashes.return_value = [b"h"]

    module, _, _, ctx = server_module_factory(
        storage_manager_config=_make_storage_manager_config(
            shm_name="lmcache_test_pool", pool_size=1024
        ),
        mock_storage=mock_storage,
        mock_session=mock_session,
    )
    module.register_kv_cache_engine_driven_context(
        _default_register_payload(instance_id=3)
    )
    key = _default_key()
    with patch.object(ctx.event_bus, "publish") as publish:
        prepare_response = module.prepare_store(key, 3)
        # Server signals all-cached via empty slots list (not missing "slots" key).
        assert prepare_response.context == {"slots": [], "chunk_indices": []}

        # commit_store without a matching prepare must fail (no entry leaked).
        assert module.commit_store(key, 3, b"") is False
        module.unregister_kv_cache(3)
    publish.assert_not_called()


def test_server_prepare_store_releases_unused_reserved_write_locks(
    stub_lmcache_native: Any,
    server_module_factory: ServerModuleFactory,
) -> None:
    """Ensure SHM prepare_store releases reserved keys that have no writable tensor."""
    # First Party
    from lmcache.v1.common.custom_types import PrepareStoreResponse

    mock_storage = MagicMock()
    memory_obj = MagicMock()
    memory_obj.tensor = None
    mock_storage.reserve_write.side_effect = lambda obj_keys, *_args, **_kwargs: (
        dict.fromkeys(obj_keys, memory_obj),
        dict.fromkeys(obj_keys, 0),
    )
    mock_session = MagicMock()
    mock_session.get_hashes.return_value = [b"h"]

    module, _, _, _ = server_module_factory(
        storage_manager_config=_make_storage_manager_config(
            shm_name="lmcache_test_pool", pool_size=1024
        ),
        mock_storage=mock_storage,
        mock_session=mock_session,
    )
    module.register_kv_cache_engine_driven_context(
        _default_register_payload(instance_id=5)
    )
    key = _default_key()
    prepare_response = module.prepare_store(key, 5)
    assert isinstance(prepare_response, PrepareStoreResponse)
    assert prepare_response.context == {"slots": [], "chunk_indices": []}
    reserved_keys = mock_storage.reserve_write.call_args[0][0]
    mock_storage.finish_write.assert_called_once_with(
        reserved_keys,
        l1_owners=dict.fromkeys(reserved_keys, 0),
    )


def test_server_shm_transport_uses_engine_level_config(
    stub_lmcache_native: Any,
    server_module_factory: ServerModuleFactory,
) -> None:
    """Ensure all instances share the same engine-level SHM transport setting."""
    mock_storage = MagicMock()
    mock_memory_obj = MagicMock()
    mock_memory_obj.tensor = torch.zeros(2, 2, 8, 16)
    mock_memory_obj.shm_offset = 0
    mock_memory_obj.shm_byte_length = 2048
    mock_storage.reserve_write.side_effect = lambda obj_keys, *_args, **_kwargs: (
        dict.fromkeys(obj_keys, mock_memory_obj),
        dict.fromkeys(obj_keys, 0),
    )
    mock_session = MagicMock()
    mock_session.get_hashes.return_value = [b"h"]

    module, _, _, _ = server_module_factory(
        storage_manager_config=_make_storage_manager_config(
            shm_name="lmcache_test_pool", pool_size=1024
        ),
        mock_storage=mock_storage,
        mock_session=mock_session,
    )
    module.register_kv_cache_engine_driven_context(
        _default_register_payload(instance_id=6)
    )
    module.register_kv_cache_engine_driven_context(
        _default_register_payload(instance_id=7)
    )
    key = _default_key()
    assert module.prepare_store(key, 6).context.get("slots")
    assert module.prepare_store(key, 7).context.get("slots")
    assert mock_storage.reserve_write.call_count == 2


def test_server_engine_driven_reregister_returns_existing_shm_response(
    stub_lmcache_native: Any,
    server_module_factory: ServerModuleFactory,
) -> None:
    """Ensure duplicate non-GPU registration returns existing SHM response."""
    module, _, _, _ = server_module_factory(
        storage_manager_config=_make_storage_manager_config(
            shm_name="lmcache_test_pool", pool_size=2048
        ),
    )
    payload = _default_register_payload(
        instance_id=8, chunk_size=16, num_physical_slots=16
    )
    first_response = module.register_kv_cache_engine_driven_context(payload)
    second_response = module.register_kv_cache_engine_driven_context(payload)

    assert first_response.shm_name == "lmcache_l1_pool_lmcache_test_pool"
    assert first_response.pool_size == 2048
    assert second_response.shm_name == "lmcache_l1_pool_lmcache_test_pool"
    assert second_response.pool_size == 2048
    with pytest.raises(ValueError, match="already registered"):
        module.register_kv_cache_engine_driven_context(
            msgspec.structs.replace(
                payload,
                chunk_size=32,
                num_physical_slots=32,
            )
        )


def test_server_unregister_engine_driven_context_releases_pending_shm_locks(
    stub_lmcache_native: Any,
    server_module_factory: ServerModuleFactory,
) -> None:
    """Ensure unregister releases pending SHM read/write reservations."""
    mock_storage = MagicMock()
    mock_memory_obj = MagicMock()
    mock_memory_obj.tensor = torch.zeros(2, 2, 8, 16)
    mock_memory_obj.shm_offset = 0
    mock_memory_obj.shm_byte_length = 2048
    mock_storage.reserve_write.side_effect = lambda obj_keys, *_args, **_kwargs: (
        dict.fromkeys(obj_keys, mock_memory_obj),
        dict.fromkeys(obj_keys, 0),
    )
    mock_storage.unsafe_read.side_effect = lambda obj_keys: (
        obj_keys,
        [mock_memory_obj for _ in obj_keys],
    )
    mock_session = MagicMock()
    mock_session.get_hashes.return_value = [b"h"]

    module, _, _, _ = server_module_factory(
        storage_manager_config=_make_storage_manager_config(
            shm_name="lmcache_test_pool", pool_size=4096
        ),
        mock_storage=mock_storage,
        mock_session=mock_session,
    )
    module.register_kv_cache_engine_driven_context(
        _default_register_payload(instance_id=4)
    )
    key = _default_key()
    assert module.prepare_store(key, 4).context.get("slots")
    assert module.prepare_retrieve(key, 4).success is True

    module.unregister_kv_cache(4)

    mock_storage.finish_write.assert_called_once()
    mock_storage.finish_read.assert_called_once()


def test_gather_paged_kv_with_chunk_indices_subset() -> None:
    """gather_paged_kv_to_cpu with chunk_indices only gathers the specified chunks.

    This tests the fix for the IndexError that occurred when SHM prepare_store
    returned fewer slots than total chunks because some chunks already existed
    in cache.
    """
    # First Party
    from lmcache.v1.client.transfer_context.base import gather_paged_kv_to_cpu

    # 3 chunks (6 blocks, 2 blocks per chunk), but we only want chunks 0 and 2
    source = {
        k: v.to(torch_device_type)
        for k, v in _make_kv_caches(
            num_layers=2,
            num_blocks=6,
            block_size=4,
            num_heads=4,
            head_size=4,
        ).items()
    }
    blocks_per_chunk = 2
    # Pre-allocate output buffers for chunks 0 and 2 only (2 tensors, not 3).
    # Shape: [2, num_layers, chunk_tokens, hidden_dim] where
    # chunk_tokens = blocks_per_chunk * block_size = 2 * 4 = 8.
    out0 = torch.zeros(2, 2, 8, 16)
    out2 = torch.zeros(2, 2, 8, 16)
    out_buffers = [out0, out2]

    # With chunk_indices=[0, 2], gather only chunks at positions 0 and 2
    # block_ids has 6 entries: [0,1] for chunk 0, [2,3] for chunk 1, [4,5] for chunk 2
    result = gather_paged_kv_to_cpu(
        source,
        block_ids=[0, 1, 2, 3, 4, 5],
        blocks_per_chunk=blocks_per_chunk,
        out=out_buffers,
        chunk_indices=[0, 2],
    )
    torch_dev.synchronize()
    # Result should be the same list as out_buffers (in-place fill)
    assert result is out_buffers

    # out_buffers[0] should contain chunk 0 (blocks 0,1) data
    # out_buffers[1] should contain chunk 2 (blocks 4,5) data
    # Verify by independently gathering all chunks and comparing
    all_chunks = gather_paged_kv_to_cpu(source, [0, 1, 2, 3, 4, 5], blocks_per_chunk)
    torch_dev.synchronize()

    assert torch.allclose(out_buffers[0], all_chunks[0])
    assert torch.allclose(out_buffers[1], all_chunks[2])


def test_server_prepare_store_includes_chunk_indices(
    stub_lmcache_native: Any,
    server_module_factory: ServerModuleFactory,
) -> None:
    """prepare_store response context includes chunk_indices for SHM mode.

    Regression test: the server must return the positional indices of the
    reserved chunks so the client only gathers KV data for those chunks.
    """
    mock_storage = MagicMock()
    obj1 = "obj1"
    obj2 = "obj2"
    mock_memory_obj = MagicMock()
    mock_memory_obj.tensor = torch.zeros(2, 2, 8, 16)
    mock_memory_obj.shm_offset = 0
    mock_memory_obj.shm_byte_length = 2048
    # Only obj2 (index 1) is reserved; obj1 (index 0) already exists in cache.
    mock_storage.reserve_write.return_value = ({obj2: mock_memory_obj}, {obj2: 0})
    mock_session = MagicMock()
    mock_session.get_hashes.return_value = [b"h1", b"h2"]

    module, _, _, _ = server_module_factory(
        storage_manager_config=_make_storage_manager_config(
            shm_name="lmcache_test_pool", pool_size=4096
        ),
        object_keys=[obj1, obj2],
        mock_storage=mock_storage,
        mock_session=mock_session,
    )
    module.register_kv_cache_engine_driven_context(
        _default_register_payload(instance_id=10)
    )
    key = _default_key(tokens=16)
    response = module.prepare_store(key, 10)
    response_context = response.context

    # slots should have 1 entry (only obj2 reserved)
    assert len(response_context.get("slots", [])) == 1
    # chunk_indices should be [1] (position of obj2 in [obj1, obj2])
    assert response_context.get("chunk_indices") == [1]

    other = replace(key, request_configs={"lmcache.tag.tenant": "other"})
    assert other == key
    module.prepare_store(other, 10)
    assert module.commit_store(key, 10, b"") is True
    assert module.commit_store(other, 10, b"") is True


class _CompletedFuture:
    def __init__(self, value):
        self._value = value

    def wait(self, timeout=None):  # noqa: ARG002
        return True

    def result(self, timeout=None):  # noqa: ARG002
        return self._value


def _create_shm_segment(shm_name: str, size: int) -> int:
    """Create a POSIX SHM segment via the project facade.

    Returns the owner mmap address so the test can release the segment
    with ``shm_munmap`` + ``shm_unlink`` regardless of platform
    (Linux/macOS), instead of hard-coding ``/dev/shm`` paths.
    """
    return shm_create_readwrite(shm_name, size)


def test_engine_driven_inline_context_uses_typed_tensor_wire_format() -> None:
    """Worker-side inline store and retrieve use the validated tensor codec."""
    req_client = MagicMock()
    req_client.commit_store.return_value = _CompletedFuture(True)
    chunks = [torch.arange(4, dtype=torch.float32).reshape(2, 2) for _ in range(2)]
    req_client.prepare_retrieve.return_value = _CompletedFuture(
        PrepareRetrieveResponse(
            success=True,
            data=encode_tensors(chunks),
            context={},
        )
    )
    context = EngineDrivenContextInline(
        metadata=EngineDrivenContextMetadata(
            layout_desc=MemoryLayoutDesc(
                shapes=[torch.Size([2, 2])],
                dtypes=[torch.float32],
            ),
            block_size=4,
            use_mla=False,
        ),
        req_client=req_client,
        mq_timeout=1.0,
    )
    key = _default_key(tokens=8)

    assert context.commit_store(key, 1, chunks)
    encoded = req_client.commit_store.call_args.args[2]
    decoded_store = decode_tensors(
        encoded,
        expected_shape=torch.Size([2, 2]),
        expected_dtype=torch.float32,
        expected_count=2,
    )
    assert all(
        torch.equal(actual, expected)
        for actual, expected in zip(decoded_store, chunks, strict=True)
    )
    decoded_retrieve = context.prepare_retrieve(key, 1, expected_count=2)
    assert decoded_retrieve is not None
    assert all(
        torch.equal(actual, expected)
        for actual, expected in zip(decoded_retrieve, chunks, strict=True)
    )


def test_engine_driven_context_shm_tensor_view_from_buffer() -> None:
    shm_name = f"lmcache_test_view_{os.getpid()}"
    addr = _create_shm_segment(shm_name, 4096)
    try:
        mm = shm_open_pool_as_mmap(shm_name, 4096)
        try:
            src = torch.arange(8, dtype=torch.float32).reshape(2, 4)
            mm[: src.numel() * src.element_size()] = src.numpy().tobytes()
        finally:
            mm.close()

        context = EngineDrivenContextShm(
            metadata=EngineDrivenContextMetadata(
                layout_desc=MemoryLayoutDesc(
                    shapes=[torch.Size([2, 4])],
                    dtypes=[torch.float32],
                ),
                block_size=1,
                use_mla=False,
            ),
            req_client=MagicMock(),
            mq_timeout=1.0,
            shm_name=shm_name,
            pool_size=4096,
        )
        try:
            view = context._make_tensor_view(
                offset=0,
                length=src.numel() * src.element_size(),
                shape=[2, 4],
                dtype_str="float32",
            )
            assert torch.equal(view, src)
        finally:
            context.close()
    finally:
        shm_munmap(addr, 4096)
        shm_unlink(shm_name)


def test_engine_driven_context_shm_close_defers_release_past_drain_timeout() -> None:
    """A transfer still in flight after the drain timeout keeps the pool mapped:
    close() returns, and the pool is released only after the transfer ends."""
    shm_name = f"lmcache_test_defer_{os.getpid()}"
    addr = _create_shm_segment(shm_name, 4096)
    try:
        context = EngineDrivenContextShm(
            metadata=EngineDrivenContextMetadata(
                layout_desc=MemoryLayoutDesc(
                    shapes=[torch.Size([2, 4])],
                    dtypes=[torch.float32],
                ),
                block_size=1,
                use_mla=False,
            ),
            req_client=MagicMock(),
            mq_timeout=1.0,
            shm_name=shm_name,
            pool_size=4096,
        )
        context.drain_timeout_s = 0.1
        released = threading.Event()
        release_shm = context._release_shm

        def _record_release() -> None:
            release_shm()
            released.set()

        context._release_shm = _record_release  # type: ignore[method-assign]
        entered = threading.Event()
        finish = threading.Event()

        def _transfer() -> None:
            with context.transfer_guard():
                entered.set()
                finish.wait(timeout=10.0)

        worker = threading.Thread(target=_transfer)
        worker.start()
        assert entered.wait(timeout=5.0)

        start = time.monotonic()
        context.close()
        assert time.monotonic() - start < 2.0
        # Past the timeout, but the transfer still owns views into the pool.
        assert not released.is_set()
        assert context._shm is not None
        # A second close while the release is pending is a no-op.
        context.close()
        assert context._shm is not None

        finish.set()
        worker.join(timeout=5.0)
        assert released.wait(timeout=5.0)
        assert context._shm is None
    finally:
        shm_munmap(addr, 4096)
        shm_unlink(shm_name)


def test_engine_driven_context_shm_deferred_release_uses_closing_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The deferred release thread unpins on the closing thread's device."""
    # First Party
    from lmcache.v1.client.transfer_context import shm as shm_module

    shm_name = f"lmcache_test_defer_dev_{os.getpid()}"
    addr = _create_shm_segment(shm_name, 4096)
    try:
        context = EngineDrivenContextShm(
            metadata=EngineDrivenContextMetadata(
                layout_desc=MemoryLayoutDesc(
                    shapes=[torch.Size([2, 4])],
                    dtypes=[torch.float32],
                ),
                block_size=1,
                use_mla=False,
            ),
            req_client=MagicMock(),
            mq_timeout=1.0,
            shm_name=shm_name,
            pool_size=4096,
        )
        context.drain_timeout_s = 0.1
        context._pinned = True  # _pinned_ptr stays 0, so unpinning is a no-op
        fake_torch_dev = MagicMock()
        fake_torch_dev.current_device.return_value = 1
        monkeypatch.setattr(shm_module, "torch_dev", fake_torch_dev)
        release_threads: list[str] = []
        fake_torch_dev.set_device.side_effect = lambda _d: release_threads.append(
            threading.current_thread().name
        )
        entered = threading.Event()
        finish = threading.Event()

        def _transfer() -> None:
            with context.transfer_guard():
                entered.set()
                finish.wait(timeout=10.0)

        worker = threading.Thread(target=_transfer)
        worker.start()
        assert entered.wait(timeout=5.0)
        context.close()
        finish.set()
        worker.join(timeout=5.0)
        deadline = time.monotonic() + 5.0
        while context._shm is not None and time.monotonic() < deadline:
            time.sleep(0.01)
        assert context._shm is None
        fake_torch_dev.set_device.assert_called_once_with(1)
        assert release_threads == [f"lmcache-shm-release-{shm_name}"]
    finally:
        shm_munmap(addr, 4096)
        shm_unlink(shm_name)


def test_engine_driven_context_shm_store_retrieve_flow_with_mocked_mq() -> None:
    shm_name = f"lmcache_test_flow_{os.getpid()}"
    addr = _create_shm_segment(shm_name, 4096)
    slots = [
        {
            "offset": 0,
            "length": 16,
            "shape": [2, 2],
            "dtype": "float32",
        }
    ]

    req_client = MagicMock()

    req_client.prepare_store.return_value = _CompletedFuture(
        PrepareStoreResponse(context={"slots": slots, "chunk_indices": [0]})
    )
    req_client.commit_store.return_value = _CompletedFuture(True)
    req_client.prepare_retrieve.return_value = _CompletedFuture(
        PrepareRetrieveResponse(success=True, data=b"", context={"slots": slots})
    )
    req_client.commit_retrieve.return_value = _CompletedFuture(True)

    context = EngineDrivenContextShm(
        metadata=EngineDrivenContextMetadata(
            layout_desc=MemoryLayoutDesc(
                shapes=[torch.Size([2, 2])],
                dtypes=[torch.float32],
            ),
            block_size=1,
            use_mla=False,
        ),
        req_client=req_client,
        mq_timeout=1.0,
        shm_name=shm_name,
        pool_size=4096,
    )
    try:
        key = _default_key()
        store_result = context.prepare_store(key=key, instance_id=1)
        assert store_result is not None
        store_views, _ = store_result
        store_views[0].copy_(
            torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32)
        )
        assert context.commit_store(key, 1, store_views)
        req_client.commit_store.assert_called_once_with(key, 1, b"")

        retrieve_views = context.prepare_retrieve(
            key=key, instance_id=1, expected_count=1
        )
        assert retrieve_views is not None
        assert torch.equal(
            retrieve_views[0],
            torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32),
        )
        assert context.commit_retrieve(key, 1)
    finally:
        context.close()
        shm_munmap(addr, 4096)
        shm_unlink(shm_name)


def test_engine_driven_context_shm_init_raises_when_segment_missing() -> None:
    with pytest.raises(FileNotFoundError, match="No such file or directory"):
        EngineDrivenContextShm(
            metadata=EngineDrivenContextMetadata(
                layout_desc=MemoryLayoutDesc(
                    shapes=[torch.Size([2, 2])],
                    dtypes=[torch.float32],
                ),
                block_size=1,
                use_mla=False,
            ),
            req_client=MagicMock(),
            mq_timeout=1.0,
            shm_name="lmcache_missing_shm_segment",
            pool_size=4096,
        )


def test_create_engine_driven_context_uses_inline_without_shm_info() -> None:
    context = create_engine_driven_context(
        metadata=EngineDrivenContextMetadata(
            layout_desc=MemoryLayoutDesc(
                shapes=[torch.Size([2, 2])],
                dtypes=[torch.float32],
            ),
            block_size=1,
            use_mla=False,
        ),
        req_client=MagicMock(),
        mq_timeout=1.0,
        shm_name="",
        pool_size=0,
    )
    assert isinstance(context, EngineDrivenContextInline)


def test_engine_driven_context_shm_close_is_idempotent() -> None:
    shm_name = f"lmcache_test_close_{os.getpid()}"
    addr = _create_shm_segment(shm_name, 4096)
    try:
        context = EngineDrivenContextShm(
            metadata=EngineDrivenContextMetadata(
                layout_desc=MemoryLayoutDesc(
                    shapes=[torch.Size([2, 2])],
                    dtypes=[torch.float32],
                ),
                block_size=1,
                use_mla=False,
            ),
            req_client=MagicMock(),
            mq_timeout=1.0,
            shm_name=shm_name,
            pool_size=4096,
        )
        context.close()
        context.close()
    finally:
        shm_munmap(addr, 4096)
        shm_unlink(shm_name)
