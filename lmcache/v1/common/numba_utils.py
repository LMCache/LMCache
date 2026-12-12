# SPDX-License-Identifier: Apache-2.0
"""Numba compilation for installations without writable disk caches."""

# Standard
from typing import Callable, ParamSpec, TypeVar
import inspect

# Third Party
from numba import njit

# First Party
from lmcache.v1.common.logging import init_logger

logger = init_logger(__name__)

P = ParamSpec("P")
R = TypeVar("R")


def njit_cached(func: Callable[P, R]) -> Callable[P, R]:
    """JIT-compile a function, retaining disk caching when Numba can locate it.

    Read-only installations with no writable user cache have no cache locator.
    In that case, keep nopython compilation but do not persist compiled code:
    each process compiles the function on first use. A writable
    ``NUMBA_CACHE_DIR`` restores disk caching without changing the function.

    Args:
        func: Python function to compile, without an explicit Numba signature.

    Returns:
        The Numba dispatcher, or the original function when Numba's own
        ``NUMBA_DISABLE_JIT`` setting is enabled.

    Raises:
        RuntimeError: If configuring Numba caching fails for any reason other
            than the absence of a cache locator. Compilation and execution
            errors on subsequent calls also propagate unchanged.
    """
    try:
        return njit(cache=True)(func)
    except RuntimeError as exc:
        expected = (
            f"cannot cache function {func.__qualname__!r}: "
            f"no locator available for file {inspect.getfile(func)!r}"
        )
        if str(exc) != expected:
            raise

    logger.warning(
        "Numba has no disk cache location for %s. Using nopython JIT without "
        "disk caching. Set NUMBA_CACHE_DIR to a writable directory to reuse "
        "compiled code across processes.",
        func.__qualname__,
    )
    return njit(cache=False)(func)
