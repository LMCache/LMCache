# SPDX-License-Identifier: Apache-2.0
"""Exercise eager DRAM L1 before any tensor operation can bind a context."""

# Standard
from concurrent.futures import ThreadPoolExecutor
import subprocess
import sys

# Third Party
import pytest
import torch

pytestmark = pytest.mark.npu


def _exercise(mode: str) -> None:
    # First Party
    from lmcache.v1.distributed.config import L1MemoryManagerConfig
    from lmcache.v1.distributed.memory_manager.l1_memory_manager import L1MemoryManager

    config = L1MemoryManagerConfig(
        size_in_bytes=64 << 20,
        init_size_in_bytes=64 << 20,
        use_lazy=mode == "lazy",
        shm_name="",
    )

    def allocate_twice() -> None:
        for _ in range(2):
            manager = L1MemoryManager(config)
            try:
                desc = manager.get_l1_memory_desc()
                assert desc.ptr and desc.size == config.size_in_bytes
                assert desc.stable_registration_size == config.size_in_bytes
            finally:
                manager.close()

    if mode == "worker":
        torch.npu.set_device(0)
        with ThreadPoolExecutor(max_workers=1) as pool:
            pool.submit(allocate_twice).result()
    elif mode in ("bound", "nonzero"):
        # Third Party
        import acl

        device = int(mode == "nonzero")
        torch.npu.set_device(device)
        torch.empty(1, device=f"npu:{device}")
        context, status = acl.rt.get_context()
        assert status == 0 and context
        allocate_twice()
        assert acl.rt.get_context() == (context, 0)
        assert torch.npu.current_device() == device
    else:
        allocate_twice()


@pytest.mark.parametrize("mode", ["cold", "bound", "nonzero", "worker", "lazy"])
def test_npu_l1_context(mode: str) -> None:
    """Exercise L1 initialization and cleanup in a fresh interpreter."""
    if not hasattr(torch, "npu") or not torch.npu.is_available():
        pytest.skip("requires NPU")
    if mode == "nonzero" and torch.npu.device_count() < 2:
        pytest.skip("requires two visible NPUs")
    # The pytest process may already have a current ACL context.
    subprocess.run([sys.executable, __file__, mode], check=True, timeout=120)


if __name__ == "__main__":
    _exercise(sys.argv[1])
