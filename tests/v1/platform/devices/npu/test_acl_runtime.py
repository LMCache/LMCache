# SPDX-License-Identifier: Apache-2.0
"""Exercise ACL context helpers and Host allocation discovery on CPU."""

# Standard
from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, call
import ctypes
import logging
import sys

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.platform.devices.npu import acl_runtime

_TARGET_CONTEXT = 0x2000
_OTHER_CONTEXT = 0x1000


@pytest.fixture
def acl(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Keep the helper real and replace only official ACL/PyTorch boundaries."""
    native = SimpleNamespace(
        get_device=Mock(return_value=(2, 0)),
        get_context=Mock(),
        set_context=Mock(),
    )
    npu = SimpleNamespace(set_device=Mock())
    boundary = SimpleNamespace(native=native, npu=npu, current_context=_OTHER_CONTEXT)

    def set_context(context: int) -> int:
        boundary.current_context = context
        return 0

    native.get_context.side_effect = lambda: (
        boundary.current_context or 0,
        107002 if boundary.current_context is None else 0,
    )
    native.set_context.side_effect = set_context
    monkeypatch.setitem(sys.modules, "acl", SimpleNamespace(rt=native))
    monkeypatch.setitem(sys.modules, "lmcache_ascend", None)
    monkeypatch.setitem(sys.modules, "hixl", None)
    monkeypatch.setattr(torch, "npu", npu, raising=False)

    boundary.runtime = acl_runtime
    return boundary


@pytest.mark.parametrize(
    "actual_device,context,error_match",
    [
        (2, _OTHER_CONTEXT, None),
        (3, _OTHER_CONTEXT, "device mismatch"),
        (2, None, "No current ACL context"),
        (2, 0, "No current ACL context"),
    ],
    ids=["borrow-context", "device-mismatch", "context-null-error", "null-handle"],
)
def test_prepare_acl_context(
    acl: SimpleNamespace,
    actual_device: int,
    context: int | None,
    error_match: str | None,
) -> None:
    """Borrow only a nonempty context on the explicitly selected device."""
    acl.native.get_device.return_value = actual_device, 0
    acl.current_context = context
    if error_match is None:
        assert acl.runtime.prepare_acl_context(2) == context
    else:
        with pytest.raises(RuntimeError, match=error_match):
            acl.runtime.prepare_acl_context(2)

    acl.npu.set_device.assert_called_once_with(2)
    acl.native.get_device.assert_called_once_with()
    if actual_device != 2:
        acl.native.get_context.assert_not_called()
    else:
        acl.native.get_context.assert_called_once_with()


@pytest.mark.parametrize(
    "previous,body_fails",
    [(None, False), (_TARGET_CONTEXT, False), (_OTHER_CONTEXT, True)],
    ids=["no-context", "same-context-changed-by-call", "other-context-call-fails"],
)
def test_use_acl_context_restores_thread_context(
    acl: SimpleNamespace, previous: int | None, body_fails: bool
) -> None:
    """Restore a borrowed context even when entry did not change its identity."""
    acl.current_context = previous
    error = ValueError("native call failed")
    expectation = pytest.raises(ValueError) if body_fails else nullcontext()
    with expectation as caught:
        with acl.runtime.use_acl_context(_TARGET_CONTEXT):
            assert acl.current_context == _TARGET_CONTEXT
            if previous == _TARGET_CONTEXT:
                # Simulate a native call switching the current thread's context.
                acl.current_context = _OTHER_CONTEXT
            if body_fails:
                raise error
    if body_fails:
        assert caught is not None and caught.value is error

    expected_calls = [call(_TARGET_CONTEXT)]
    if previous is not None:
        expected_calls.append(call(previous))
    assert acl.native.set_context.call_args_list == expected_calls
    assert acl.current_context == (previous or _TARGET_CONTEXT)


@pytest.mark.parametrize("body_fails", [False, True], ids=["success", "failure"])
def test_restore_failure_preserves_call_outcome(
    acl: SimpleNamespace,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
    body_fails: bool,
) -> None:
    """A restoration RuntimeError must not replace a result or the original error."""
    # LMCache loggers do not propagate to pytest's root log handler.
    monkeypatch.setattr(
        acl_runtime.logger, "handlers", [*acl_runtime.logger.handlers, caplog.handler]
    )
    body_error = ValueError("native call failed")
    result = object()
    acl.native.set_context.side_effect = [0, 107000]

    def invoke() -> object:
        with acl.runtime.use_acl_context(_TARGET_CONTEXT):
            if body_fails:
                raise body_error
            return result

    with caplog.at_level(logging.WARNING, logger=acl.runtime.logger.name):
        if body_fails:
            with pytest.raises(ValueError) as caught:
                invoke()
            assert caught.value is body_error
        else:
            assert invoke() is result

    assert acl.native.set_context.call_args_list == [
        call(_TARGET_CONTEXT),
        call(_OTHER_CONTEXT),
    ]
    assert any(
        record.name == acl.runtime.logger.name
        and record.levelno >= logging.WARNING
        and record.exc_info is not None
        and isinstance(record.exc_info[1], RuntimeError)
        and "107000" in str(record.exc_info[1])
        for record in caplog.records
    )


def test_scope_entry_failure_does_not_run_body_or_restore(acl: SimpleNamespace) -> None:
    """Failure to install the target propagates before acquiring the scope."""
    acl.native.set_context.side_effect = None
    acl.native.set_context.return_value = 107000
    body = Mock()
    with pytest.raises(RuntimeError) as caught:
        with acl.runtime.use_acl_context(_TARGET_CONTEXT):
            body()
    assert type(caught.value) is RuntimeError
    assert "107000" in str(caught.value)
    body.assert_not_called()
    acl.native.set_context.assert_called_once_with(_TARGET_CONTEXT)
    assert acl.current_context == _OTHER_CONTEXT


@pytest.mark.parametrize(
    "entry,getter",
    [("prepare", "get_device"), ("prepare", "get_context"), ("scope", "get_context")],
)
def test_acl_getter_error_propagates_before_context_switch(
    acl: SimpleNamespace, entry: str, getter: str
) -> None:
    """A non-null-context ACL error must not become an absent context."""
    method = getattr(acl.native, getter)
    method.side_effect = None
    method.return_value = (0, 107000)
    body = Mock()
    with pytest.raises(RuntimeError, match="107000"):
        if entry == "prepare":
            acl.runtime.prepare_acl_context(2)
        else:
            with acl.runtime.use_acl_context(_TARGET_CONTEXT):
                body()
    body.assert_not_called()
    acl.native.set_context.assert_not_called()


@pytest.mark.parametrize("partial", [False, True], ids=["missing-acl", "missing-free"])
def test_load_host_allocation_uses_ctypes_pair(
    monkeypatch: pytest.MonkeyPatch, partial: bool
) -> None:
    """Both operations use libascendcl if the official pair is incomplete."""
    python_malloc = Mock()
    acl = SimpleNamespace(rt=SimpleNamespace(malloc_host=python_malloc))
    monkeypatch.setitem(sys.modules, "acl", acl if partial else None)
    monkeypatch.setenv("ASCEND_HOME_PATH", "/opt/ascend/ascend-toolkit")

    def malloc(ptr: Any, size: int) -> int:
        ptr[0] = 0xCAFE0000
        return 0 if size == 4096 else 1

    malloc_fn = ctypes.CFUNCTYPE(
        ctypes.c_int32, ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t
    )(malloc)
    free_fn = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p)(
        lambda ptr: 0 if ptr == 0xCAFE0000 else 1
    )
    dlopen = Mock(
        return_value=SimpleNamespace(aclrtMallocHost=malloc_fn, aclrtFreeHost=free_fn)
    )
    monkeypatch.setattr(acl_runtime.ctypes, "CDLL", dlopen)

    ops = acl_runtime.load_host_allocation()
    ptr, code = ops.malloc_host(4096)
    assert (ptr, code) == (0xCAFE0000, 0)
    assert ops.free_host(ptr) == 0
    python_malloc.assert_not_called()
    dlopen.assert_called_once_with("/opt/ascend/ascend-toolkit/lib64/libascendcl.so")


def test_load_host_allocation_raises_without_acl_or_lib(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Host allocation cannot degrade gracefully when no ACL binding is available."""
    monkeypatch.setitem(sys.modules, "acl", None)
    monkeypatch.delenv("ASCEND_HOME_PATH", raising=False)
    monkeypatch.setattr(acl_runtime.glob, "glob", lambda pattern: [])
    monkeypatch.setattr(acl_runtime.ctypes.util, "find_library", lambda name: None)

    with pytest.raises(RuntimeError, match="aclrtMallocHost/aclrtFreeHost"):
        acl_runtime.load_host_allocation()
