# SPDX-License-Identifier: Apache-2.0
"""Validate a ROCm wheel against the one AMD torch build it was built for.

Every expectation comes from the caller's environment (``EXPECTED_*``, and
``PYTORCH_ROCM_ARCH`` for the GPU check), so one script serves each wheel
variant.
"""

# Standard
from importlib.metadata import distribution
import argparse
import importlib.util
import os
import re
import sys

# Third Party
import torch


def _expected(name: str) -> str:
    """Return the caller's expectation for one ABI field.

    Args:
        name: Environment variable that carries the expected value.

    Returns:
        The expected value.

    Raises:
        KeyError: If ``name`` is not set. No variant is the default, so a
            missing expectation cannot pass as another build's.
    """
    return os.environ[name]


def _validate_runtime_abi() -> None:
    """Require the exact torch, ROCm, Python, and libstdc++ ABI tuple."""
    expected_torch = _expected("EXPECTED_TORCH_VERSION")
    expected_git = _expected("EXPECTED_TORCH_GIT_VERSION")
    expected_hip = _expected("EXPECTED_HIP_VERSION")
    expected_rocm = _expected("EXPECTED_ROCM_VERSION")
    expected_python_abi = _expected("EXPECTED_PYTHON_ABI")
    expected_cxx11_abi = _expected("EXPECTED_CXX11_ABI")

    actual_python_abi = f"cp{sys.version_info.major}{sys.version_info.minor}"
    actual_cxx11_abi = str(int(torch._C._GLIBCXX_USE_CXX11_ABI))
    assert torch.__version__ == expected_torch, (torch.__version__, expected_torch)
    assert torch.version.git_version == expected_git, (
        torch.version.git_version,
        expected_git,
    )
    assert torch.version.hip == expected_hip, (torch.version.hip, expected_hip)
    assert torch.version.rocm == expected_rocm, (torch.version.rocm, expected_rocm)
    assert actual_python_abi == expected_python_abi, (
        actual_python_abi,
        expected_python_abi,
    )
    assert actual_cxx11_abi == expected_cxx11_abi, (
        actual_cxx11_abi,
        expected_cxx11_abi,
    )

    print(
        "ROCm torch ABI:",
        "torch",
        torch.__version__,
        "torch_git",
        torch.version.git_version,
        "hip",
        torch.version.hip,
        "rocm",
        torch.version.rocm,
        "python_abi",
        actual_python_abi,
        "cxx11abi",
        actual_cxx11_abi,
    )


def _validate_installed_wheel_tag() -> None:
    """Require the installed wheel to advertise the supported Python/platform ABI."""
    expected_tag = _expected("EXPECTED_WHEEL_TAG")
    wheel_metadata = distribution("lmcache").read_text("WHEEL")
    assert wheel_metadata is not None, "installed lmcache has no WHEEL metadata"
    assert f"Tag: {expected_tag}" in wheel_metadata, wheel_metadata


def _validate_atom_integration() -> bool:
    """Validate ATOM adapters when the installed LMCache version provides them."""
    if importlib.util.find_spec("lmcache.integration.atom") is None:
        return False

    # First Party
    from lmcache.integration.atom import (  # noqa: PLC0415
        AtomMPSchedulerAdapter,
        AtomMPWorkerAdapter,
    )

    assert AtomMPSchedulerAdapter.__module__.startswith("lmcache.integration.atom")
    assert AtomMPWorkerAdapter.__module__.startswith("lmcache.integration.atom")
    return True


def _validate_gpu_kernels() -> None:
    """Run small LMCache D2H and H2D HIP kernel transfers."""
    # First Party
    from lmcache.v1.common.utils import make_page_buffer_shape_desc
    from lmcache.v1.platform import resolve_device_ops
    import lmcache.lmcache_native as native

    blocks, block_size, heads, head_size = 2, 16, 2, 8
    elements = 2 * blocks * block_size * heads * head_size
    pages = torch.arange(elements, dtype=torch.float32, device="cuda").reshape(
        2, blocks, block_size, heads, head_size
    )
    fmt = native.EngineKVFormat.NL_X_TWO_NB_BS_NH_HS
    desc = make_page_buffer_shape_desc([pages], fmt, 0, 1, blocks, block_size)
    host = torch.empty(
        (2, 1, block_size, heads, head_size), pin_memory=True, dtype=pages.dtype
    )
    ops = resolve_device_ops(pages.device.type)

    def transfer(
        pool: torch.Tensor, block: int, direction: native.TransferDirection
    ) -> None:
        ops.multi_layer_block_kv_transfer(
            [pool],
            [host],
            [block],
            pool.device,
            direction,
            desc,
            block_size,
            fmt,
            0,
        )
        torch.cuda.synchronize()

    transfer(pages, 1, native.TransferDirection.D2H)
    assert torch.equal(host[:, 0], pages[:, 1].cpu())
    restored = torch.zeros_like(pages)
    transfer(restored, 0, native.TransferDirection.H2D)
    assert torch.equal(restored[:, 0], pages[:, 1])
    assert torch.count_nonzero(restored[:, 1]).item() == 0


def main() -> None:
    """Validate native extension loading, adapters, and optional GPU access."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--runtime-only",
        action="store_true",
        help="validate the base environment before LMCache is installed",
    )
    args = parser.parse_args()

    _validate_runtime_abi()
    if args.runtime_only:
        return

    # First Party
    import lmcache.cuda_ops  # noqa: PLC0415
    import lmcache.lmcache_native  # noqa: PLC0415

    _validate_installed_wheel_tag()
    atom_available = _validate_atom_integration()

    if os.environ.get("LMCACHE_ROCM_REQUIRE_GPU", "0") == "1":
        assert torch.cuda.is_available(), "ROCm GPU is not available"
        properties = torch.cuda.get_device_properties(0)
        arch = getattr(properties, "gcnArchName", "unknown").split(":", 1)[0]
        built_arches = set(re.split("[;,]", _expected("PYTORCH_ROCM_ARCH")))
        assert arch in built_arches, (arch, built_arches)
        _validate_gpu_kernels()
        print("ROCm GPU and LMCache kernels:", properties.name, arch)

    print(
        "OK: ROCm torch wheel ABI;",
        "ATOM adapters",
        "available" if atom_available else "not in this release;",
        "torch",
        torch.__version__,
        "hip",
        torch.version.hip,
        "cuda_ops",
        lmcache.cuda_ops.__file__,
    )


if __name__ == "__main__":
    main()
