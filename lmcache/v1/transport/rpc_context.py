# SPDX-License-Identifier: Apache-2.0
"""Per-RPC fencing metadata carried across gRPC headers via contextvars.

Allows worker adapters to attach monotonic registration epochs, monotonic
block leases, and client call timeouts without altering protobuf schemas,
and lets gRPC servers propagate those headers into worker thread pools.
"""

# Future
from __future__ import annotations

# Standard
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any
import socket

REG_EPOCH_HEADER = "x-lmcache-reg-epoch"
LEASE_UNTIL_NS_HEADER = "x-lmcache-lease-until-ns"
CLOCK_BOOT_ID_HEADER = "x-lmcache-clock-boot-id"

_LINUX_BOOT_ID_PATH = Path("/proc/sys/kernel/random/boot_id")


def _sanitize_ascii_header_value(value: str) -> str:
    """Keep only printable ASCII bytes permitted in gRPC metadata values."""
    return "".join(ch for ch in value if 0x20 <= ord(ch) <= 0x7E)


@lru_cache(maxsize=1)
def get_clock_boot_id() -> str:
    """Return an identifier for the local kernel ``CLOCK_MONOTONIC`` domain.

    On Linux, ``/proc/sys/kernel/random/boot_id`` uniquely identifies the host
    boot and is shared by every process and container running on the same
    kernel (and therefore sharing the same ``CLOCK_MONOTONIC`` origin). On
    platforms without ``/proc``, fall back to the local hostname so same-host
    processes match while remote hosts do not.
    """
    try:
        boot_id = _LINUX_BOOT_ID_PATH.read_text(encoding="ascii").strip()
        sanitized = _sanitize_ascii_header_value(boot_id)
        if sanitized:
            return sanitized
    except OSError:
        pass
    return _sanitize_ascii_header_value(f"host:{socket.gethostname()}")


def is_same_clock_domain(clock_boot_id: str) -> bool:
    """Return whether ``clock_boot_id`` shares this host's monotonic clock.

    An empty ``clock_boot_id`` is treated as same-host for callers (such as
    in-process unit tests) that bind an :class:`RpcContext` directly without
    transport headers.
    """
    return not clock_boot_id or clock_boot_id == get_clock_boot_id()


@dataclass(frozen=True, slots=True)
class RpcContext:
    """Fencing metadata and client call options for a single RPC.

    Attributes:
        reg_epoch: Monotonic worker registration epoch (0 when unset).
        lease_until_ns: ``time.monotonic_ns()`` deadline until which the client
            guarantees referenced GPU blocks remain pinned (0 when unset).
        clock_boot_id: Identifier of the sender's ``CLOCK_MONOTONIC`` domain.
        timeout_s: Explicit client-side gRPC deadline in seconds, or ``None``
            to use the client's per-RPC default.
        wait_for_ready: Explicit gRPC ``wait_for_ready`` override, or ``None``
            to use the client's per-RPC default.
    """

    reg_epoch: int = 0
    lease_until_ns: int = 0
    clock_boot_id: str = ""
    timeout_s: float | None = None
    wait_for_ready: bool | None = None


_CURRENT_RPC_CONTEXT: ContextVar[RpcContext | None] = ContextVar(
    "lmcache_rpc_context", default=None
)


def get_rpc_context() -> RpcContext | None:
    """Return the active RPC context for the current task/thread, if any."""
    return _CURRENT_RPC_CONTEXT.get()


def set_rpc_context(ctx: RpcContext | None) -> Token[RpcContext | None]:
    """Bind ``ctx`` into the current contextvar scope."""
    return _CURRENT_RPC_CONTEXT.set(ctx)


def reset_rpc_context(token: Token[RpcContext | None]) -> None:
    """Restore the previous RPC context from ``token``."""
    _CURRENT_RPC_CONTEXT.reset(token)


@contextmanager
def rpc_context(
    *,
    reg_epoch: int = 0,
    lease_until_ns: int = 0,
    clock_boot_id: str = "",
    timeout_s: float | None = None,
    wait_for_ready: bool | None = None,
) -> Iterator[RpcContext]:
    """Context manager setting per-RPC fencing metadata and client options."""
    ctx = RpcContext(
        reg_epoch=reg_epoch,
        lease_until_ns=lease_until_ns,
        clock_boot_id=clock_boot_id,
        timeout_s=timeout_s,
        wait_for_ready=wait_for_ready,
    )
    token = _CURRENT_RPC_CONTEXT.set(ctx)
    try:
        yield ctx
    finally:
        _CURRENT_RPC_CONTEXT.reset(token)


def build_rpc_metadata(ctx: RpcContext | None) -> tuple[tuple[str, str], ...]:
    """Encode ``ctx`` into lowercase ASCII gRPC invocation metadata pairs."""
    if ctx is None:
        return ()
    pairs: list[tuple[str, str]] = []
    if ctx.reg_epoch > 0:
        pairs.append((REG_EPOCH_HEADER, str(ctx.reg_epoch)))
    if ctx.lease_until_ns > 0:
        pairs.append((LEASE_UNTIL_NS_HEADER, str(ctx.lease_until_ns)))
        boot_id = _sanitize_ascii_header_value(ctx.clock_boot_id or get_clock_boot_id())
        if boot_id:
            pairs.append((CLOCK_BOOT_ID_HEADER, boot_id))
    elif ctx.clock_boot_id:
        boot_id = _sanitize_ascii_header_value(ctx.clock_boot_id)
        if boot_id:
            pairs.append((CLOCK_BOOT_ID_HEADER, boot_id))
    return tuple(pairs)


def parse_rpc_metadata(metadata: Iterable[Any] | None) -> RpcContext | None:
    """Extract an :class:`RpcContext` from gRPC invocation metadata."""
    if not metadata:
        return None
    reg_epoch = 0
    lease_until_ns = 0
    clock_boot_id = ""
    for item in metadata:
        if isinstance(item, tuple) and len(item) == 2:
            key, val = item
        else:
            key = getattr(item, "key", None)
            val = getattr(item, "value", None)
        if not isinstance(key, str):
            continue
        if key == REG_EPOCH_HEADER:
            try:
                reg_epoch = max(0, int(val))
            except (TypeError, ValueError):
                pass
        elif key == LEASE_UNTIL_NS_HEADER:
            try:
                lease_until_ns = max(0, int(val))
            except (TypeError, ValueError):
                pass
        elif key == CLOCK_BOOT_ID_HEADER:
            if isinstance(val, str):
                clock_boot_id = val
            elif isinstance(val, bytes):
                clock_boot_id = val.decode("ascii", errors="ignore")
    if reg_epoch == 0 and lease_until_ns == 0 and not clock_boot_id:
        return None
    return RpcContext(
        reg_epoch=reg_epoch,
        lease_until_ns=lease_until_ns,
        clock_boot_id=clock_boot_id,
    )
