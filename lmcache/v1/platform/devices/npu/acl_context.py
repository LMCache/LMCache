# SPDX-License-Identifier: Apache-2.0
"""Borrow ACL contexts for HIXL calls without owning their lifetime.

Use the official CANN ``acl`` Python package, imported only when a helper is
called. These helpers do not depend on HIXL bindings or own ACL resources.
"""

# Standard
from collections.abc import Iterator
from contextlib import contextmanager
from types import ModuleType

# First Party
from lmcache.v1.common.logging import init_logger

logger = init_logger(__name__)

# acl.rt.get_context reports this when the calling thread has no context.
_ACL_ERROR_RT_CONTEXT_NULL = 107002


def _load_acl_runtime() -> ModuleType:
    """Load the optional ACL package only when an ACL operation is needed."""
    try:
        # Third Party
        from acl import rt
    except (ImportError, OSError) as exc:
        raise RuntimeError(
            "HIXL requires the official CANN acl Python package"
        ) from exc
    return rt


def _check_acl_status(code: int, operation: str) -> None:
    """Keep ACL errors distinct from native HIXL return-code failures."""
    if code != 0:
        raise RuntimeError(f"{operation} failed | ACL Error Code: {code}")


def _get_current_context(runtime: ModuleType) -> int | None:
    """Return a borrowed handle, treating only context-null as an empty thread."""
    context, code = runtime.get_context()
    if code == _ACL_ERROR_RT_CONTEXT_NULL:
        return None
    _check_acl_status(code, "acl.rt.get_context")
    return context or None


def prepare_acl_context(device_id: int) -> int:
    """Select a logical NPU device and return its nonempty ACL context.

    The initialization thread keeps the selected device. The caller must keep
    the borrowed context and runtime alive through HIXL cleanup.

    Args:
        device_id: Logical NPU device within this process's visible devices.

    Returns:
        A borrowed, nonempty ACL context handle.

    Raises:
        RuntimeError: Device selection fails, the device differs, or no context
            is available.
    """
    # Third Party
    import torch

    runtime = _load_acl_runtime()
    # torch_npu adds this namespace at runtime.
    torch.npu.set_device(device_id)  # type: ignore[attr-defined]
    actual_device, code = runtime.get_device()
    _check_acl_status(code, "acl.rt.get_device")
    if actual_device != device_id:
        raise RuntimeError(
            f"ACL device mismatch: requested {device_id}, current {actual_device}"
        )
    context = _get_current_context(runtime)
    if not context:
        raise RuntimeError(f"No current ACL context for device {device_id}")
    return context


@contextmanager
def use_acl_context(target_context: int) -> Iterator[None]:
    """Set the calling thread's context for one HIXL call, then restore it.

    Restore a nonempty previous context even if it equals the target: HIXL may
    change it during the call. If none existed, leave the target installed.
    Entry failures propagate; restoration failures are logged without replacing
    the call's result or exception. The caller manages Engine lifetime and locks.

    Args:
        target_context: Nonempty borrowed ACL context to install on this thread.

    Yields:
        None while the target context is installed.

    Raises:
        RuntimeError: Reading or setting the context on entry fails.
        Exception: An exception from the call body is propagated unchanged.
    """
    runtime = _load_acl_runtime()
    previous = _get_current_context(runtime)
    _check_acl_status(runtime.set_context(target_context), "acl.rt.set_context")
    try:
        yield
    finally:
        if previous:
            try:
                _check_acl_status(runtime.set_context(previous), "acl.rt.set_context")
            except RuntimeError:
                logger.warning("Failed to restore previous ACL context", exc_info=True)
