# SPDX-License-Identifier: Apache-2.0
"""Shared fixtures for CLI tests.

The CLI arg-registration code transitively imports
``lmcache.lmcache_native`` (a compiled C extension). On CI runners
without a CUDA build the module is absent, so we insert a lightweight
stub into ``sys.modules`` for the duration of each CLI test only.
"""

# Standard
from collections.abc import Callable, Generator, Iterator, Sequence
from contextlib import AbstractContextManager, contextmanager
from importlib.machinery import ModuleSpec
from pathlib import Path
from types import ModuleType
from typing import Any
from unittest.mock import MagicMock
import importlib
import importlib.util
import sys
import types

# Third Party
import pytest

# First Party
from lmcache.cli.commands import base

# Local
# Re-exported so every test under tests/cli can request them.
from .lmcache_auth import auth_server, lmcache_logs  # noqa: F401

_MOD_NAME = "lmcache.lmcache_native"


@pytest.fixture
def source_checkout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Simulate a source installation independently of the imported package.

    Args:
        tmp_path: Isolated directory for the source-layout marker.
        monkeypatch: Restore the module's original location after the test.

    Note:
        Subprocess tests must also set the child's ``base.__file__`` to the
        patched value; the parent process's monkeypatch is not inherited.
    """
    requirements = tmp_path / "requirements"
    requirements.mkdir()
    (requirements / "proto.txt").touch()
    source = tmp_path / "lmcache" / "cli" / "commands" / "base.py"
    monkeypatch.setattr(base, "__file__", str(source))


class _FailingImportFinder:
    """Meta-path finder that fails the import of one module with an error."""

    def __init__(self, module: str, error: ImportError) -> None:
        self._module = module
        self._error = error

    def find_spec(
        self,
        fullname: str,
        path: Sequence[str] | None = None,
        target: ModuleType | None = None,
    ) -> ModuleSpec | None:
        if fullname == self._module:
            raise self._error
        return None


@pytest.fixture
def failing_import() -> Callable[[str, ImportError], AbstractContextManager[None]]:
    """Make ``import <module>`` raise the given error inside the block.

    The module is dropped from ``sys.modules`` so the import system consults
    the meta path again; both the entry and the finder are restored afterwards.
    """

    @contextmanager
    def fail(module: str, error: ImportError) -> Iterator[None]:
        finder = _FailingImportFinder(module, error)
        saved = sys.modules.pop(module, None)
        sys.meta_path.insert(0, finder)
        try:
            yield
        finally:
            sys.meta_path.remove(finder)
            if saved is not None:
                sys.modules[module] = saved

    return fail


@pytest.fixture(autouse=True)
def _stub_lmcache_native() -> Generator[None, None, None]:
    """Temporarily stub ``lmcache_native`` if the extension is not built.

    The stub is removed from ``sys.modules`` after the test so it does not
    interfere with other test suites that ``importorskip`` the real module.
    """
    if importlib.util.find_spec(_MOD_NAME) is not None:
        yield
        return

    stub: Any = types.ModuleType(_MOD_NAME)
    stub.PageBufferShapeDesc = type("PageBufferShapeDesc", (), {})
    stub.KernelGroupSpec = type(
        "KernelGroupSpec",
        (),
        {"__init__": lambda self, *args, **kwargs: None},
    )
    stub.TTLLock = MagicMock()
    stub.Bitmap = MagicMock()
    stub.PeriodicEventNotifier = MagicMock()
    stub.ParallelPatternMatcher = MagicMock()
    stub.RangePatternMatcher = MagicMock()
    sys.modules[_MOD_NAME] = stub
    try:
        yield
    finally:
        if sys.modules.get(_MOD_NAME) is stub:
            del sys.modules[_MOD_NAME]
