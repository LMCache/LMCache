# SPDX-License-Identifier: Apache-2.0
"""Shared Device-DAX mapping without an allocator interface."""

# Standard
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock
import gc
import mmap
import os

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.distributed.api import MemoryLayoutDesc
from lmcache.v1.distributed.config import L1MemoryManagerConfig
from lmcache.v1.distributed.memory_manager.shared_devdax_region import (
    SharedDevDaxRegion,
)
from lmcache.v1.memory_orchestrator.api import RegionContract
from lmcache.v1.platform import current_device_spec
from lmcache.v1.server_common.memory.allocators.devdax_memory_allocator import (
    DevDaxMemoryAllocator,
)
from tests.v1.distributed.shared_l1.utils import CAPACITY, region_file

ALIGN = OFFSET = 4096
LAYOUT = MemoryLayoutDesc([torch.Size([1024])], [torch.uint8])


@pytest.fixture
def region_config(tmp_path: Path) -> tuple[L1MemoryManagerConfig, RegionContract]:
    """A file-backed region with a nonzero device offset."""
    region = region_file(tmp_path / "region", OFFSET + CAPACITY)
    contract = RegionContract(
        region_id="region",
        region_epoch=1,
        capacity_bytes=CAPACITY,
        alignment_bytes=ALIGN,
        layout_fingerprint=b"",
        visibility_mode="coherent",
        max_batch_entries=0,
        reset_required=False,
    )
    config = L1MemoryManagerConfig(
        CAPACITY,
        use_lazy=False,
        shm_name="",
        devdax_path=str(region),
        devdax_offset_in_bytes=OFFSET,
    )
    return config, contract


@pytest.fixture
def opened_mappings(monkeypatch: pytest.MonkeyPatch) -> list[tuple[int, mmap.mmap]]:
    """Observe handles returned by the public mapping primitive."""
    opened: list[tuple[int, mmap.mmap]] = []
    open_mapping = DevDaxMemoryAllocator.open_devdax_mapping

    def record_mapping(
        path: str, size: int, offset: int
    ) -> tuple[int, mmap.mmap, object, torch.Tensor]:
        result = open_mapping(path, size, offset)
        opened.append((result[0], result[1]))
        return result

    monkeypatch.setattr(
        DevDaxMemoryAllocator, "open_devdax_mapping", staticmethod(record_mapping)
    )
    return opened


def test_views_alias_the_region_and_reject_invalid_extents(
    region_config: tuple[L1MemoryManagerConfig, RegionContract],
) -> None:
    config, contract = region_config
    assert config.devdax_path is not None
    region = Path(config.devdax_path)
    with closing(SharedDevDaxRegion(config, contract)) as mapping:
        for name in ("allocate", "free", "get_memory_usage", "memcheck"):
            assert not hasattr(mapping, name)
        first = mapping.view(ALIGN, ALIGN, LAYOUT)
        second = mapping.view(ALIGN, ALIGN, LAYOUT)
        assert first.tensor is not None and second.tensor is not None
        first.tensor.fill_(5)
        assert torch.all(second.tensor == 5)
        assert first.get_l1_manager() is None and first.parent() is None
        size = first.get_size()
        assert region.read_bytes()[OFFSET + ALIGN :][:size] == bytes([5]) * size
        assert mapping.owns_range(str(region), OFFSET, 1)
        assert not mapping.owns_range(str(region), 0, OFFSET)
        # Negative, misaligned, outside and short extents; LAYOUT needs 1024 bytes.
        for start, length in [(-ALIGN, ALIGN), (1, ALIGN), (CAPACITY, ALIGN), (0, 512)]:
            with pytest.raises(ValueError, match="does not fit"):
                mapping.view(start, length, LAYOUT)
        del first, second


def test_view_after_close_is_rejected(
    region_config: tuple[L1MemoryManagerConfig, RegionContract],
) -> None:
    region = SharedDevDaxRegion(*region_config)
    region.close()
    with pytest.raises(RuntimeError, match="closed"):
        region.view(0, ALIGN, LAYOUT)


def test_close_with_exported_tensor_can_be_retried(
    region_config: tuple[L1MemoryManagerConfig, RegionContract],
    opened_mappings: list[tuple[int, mmap.mmap]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config, contract = region_config
    unpin = Mock()
    monkeypatch.setattr(current_device_spec, "unpin_memory", unpin)
    region = SharedDevDaxRegion(config, contract)
    view = region.view(0, ALIGN, LAYOUT)
    assert view.raw_tensor is not None
    tensor = view.raw_tensor.detach()
    del view
    fd, mapped = opened_mappings[0]
    with pytest.raises(BufferError):
        region.close()
    assert not mapped.closed
    os.fstat(fd)
    assert config.devdax_path is not None
    assert region.owns_range(config.devdax_path, OFFSET, ALIGN)
    with pytest.raises(RuntimeError, match="closed"):
        region.view(0, ALIGN, LAYOUT)
    del tensor
    gc.collect()
    region.close()
    region.close()
    unpin.assert_called_once()
    assert mapped.closed
    with pytest.raises(OSError):
        os.fstat(fd)


@pytest.mark.parametrize("registration_succeeds", [False, True])
def test_registration_failure_and_close_release_resources(
    region_config: tuple[L1MemoryManagerConfig, RegionContract],
    registration_succeeds: bool,
    opened_mappings: list[tuple[int, mmap.mmap]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Failed registration and repeated close both release the opened handles."""
    config, contract = region_config
    monkeypatch.setattr(
        current_device_spec, "pin_memory", Mock(return_value=registration_succeeds)
    )
    unpin = Mock()
    monkeypatch.setattr(current_device_spec, "unpin_memory", unpin)
    if registration_succeeds:
        region = SharedDevDaxRegion(config, contract)
        region.close()
        region.close()
        unpin.assert_called_once()
    else:
        with pytest.raises(RuntimeError, match="must be GPU-registered"):
            SharedDevDaxRegion(config, contract)
        unpin.assert_not_called()
    assert len(opened_mappings) == 1
    fd, mapped = opened_mappings[0]
    assert mapped.closed
    with pytest.raises(OSError):
        os.fstat(fd)


@pytest.mark.parametrize(
    "offset,length",
    [
        (0, ALIGN + 1),
        (0, ALIGN - 1),
        (ALIGN, ALIGN + 512),
        (False, ALIGN),
        (0, False),
        (0.0, ALIGN),
        (0, float(ALIGN)),
    ],
)
def test_view_rejects_misaligned_length_and_non_integers(
    region_config: tuple[L1MemoryManagerConfig, RegionContract],
    offset: object,
    length: object,
) -> None:
    """Misaligned extent lengths and bool/float bounds must be rejected."""
    with closing(SharedDevDaxRegion(*region_config)) as mapping:
        with pytest.raises(ValueError):
            mapping.view(
                offset,  # type: ignore[arg-type]
                length,  # type: ignore[arg-type]
                LAYOUT,
            )


@pytest.mark.parametrize(
    "offset,size",
    [
        (OFFSET, 0),
        (OFFSET + ALIGN, 0),
        (OFFSET + ALIGN, -1),
        (OFFSET + CAPACITY - 1, -4096),
        (OFFSET + ALIGN, False),
    ],
)
def test_owns_range_returns_false_for_non_positive_or_bool_size(
    region_config: tuple[L1MemoryManagerConfig, RegionContract],
    offset: int,
    size: object,
) -> None:
    """Empty, negative, or bool-sized ranges do not overlap an open mapping."""
    config, contract = region_config
    assert config.devdax_path is not None
    with closing(SharedDevDaxRegion(config, contract)) as mapping:
        assert not mapping.owns_range(
            config.devdax_path,
            offset,
            size,  # type: ignore[arg-type]
        )
