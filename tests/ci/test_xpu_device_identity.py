# SPDX-License-Identifier: Apache-2.0
"""Tests for Buildkite's allocated XPU identity preflight."""

# Standard
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
import importlib.util
import sys

# Third Party
import pytest

# First Party
from tests.import_utils import repo_path

_SCRIPT = repo_path(".buildkite/k3_tests/xpu/unittests/record_device_identity.py")
_SPEC = importlib.util.spec_from_file_location("_xpu_device_identity", _SCRIPT)
assert _SPEC is not None and _SPEC.loader is not None
_IDENTITY = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_IDENTITY)
_DEADLINE = datetime(2026, 12, 29, 5, 34, tzinfo=timezone.utc)
_TEST_UUID = "01234567-89ab-cdef-0123-456789abcdef"


@pytest.fixture
def xpu(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    runtime = SimpleNamespace(
        is_available=lambda: True,
        device_count=lambda: 1,
        get_device_properties=lambda ordinal: SimpleNamespace(uuid=_TEST_UUID.upper()),
    )
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(xpu=runtime))
    monkeypatch.setenv("BUILDKITE_AGENT_META_DATA_QUEUE", "intel-xpu")
    monkeypatch.setattr(
        _IDENTITY,
        "datetime",
        SimpleNamespace(now=lambda tz: _DEADLINE - timedelta(seconds=1)),
    )
    return runtime


@pytest.mark.parametrize(
    ("queue", "seconds_from_deadline", "logs_uuid"),
    [
        ("intel-xpu", -1, True),
        ("intel-xpu", 0, False),
        ("intel-xpu", 1, False),
        ("other-queue", -1, False),
        (None, -1, False),
    ],
)
def test_uuid_logging_window(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    xpu: SimpleNamespace,
    queue: str | None,
    seconds_from_deadline: int,
    logs_uuid: bool,
) -> None:
    if queue is None:
        monkeypatch.delenv("BUILDKITE_AGENT_META_DATA_QUEUE")
    else:
        monkeypatch.setenv("BUILDKITE_AGENT_META_DATA_QUEUE", queue)
    now = _DEADLINE + timedelta(seconds=seconds_from_deadline)
    monkeypatch.setattr(_IDENTITY, "datetime", SimpleNamespace(now=lambda tz: now))

    _IDENTITY.main()

    captured = capsys.readouterr()
    expected = f"[intel-xpu-unit-tests] level_zero_uuid={_TEST_UUID}\n"
    assert captured.out == (expected if logs_uuid else "")
    assert captured.err == ""


def test_malformed_uuid_is_not_echoed(
    capsys: pytest.CaptureFixture[str], xpu: SimpleNamespace
) -> None:
    xpu.get_device_properties = lambda ordinal: SimpleNamespace(
        uuid="/sys/devices/private\ninternal-test-node"
    )

    _IDENTITY.main()

    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == (
        "[intel-xpu-unit-tests] WARNING: Unexpected UUID format; not logged\n"
    )


@pytest.mark.parametrize(
    "properties",
    [SimpleNamespace(), SimpleNamespace(uuid=None), SimpleNamespace(uuid=" ")],
)
def test_requires_runtime_uuid_after_deadline(
    monkeypatch: pytest.MonkeyPatch, xpu: SimpleNamespace, properties: SimpleNamespace
) -> None:
    monkeypatch.setattr(
        _IDENTITY, "datetime", SimpleNamespace(now=lambda tz: _DEADLINE)
    )
    xpu.get_device_properties = lambda ordinal: properties

    with pytest.raises(SystemExit, match="Level Zero UUID is unavailable"):
        _IDENTITY.main()


@pytest.mark.parametrize("error_type", [OSError, RuntimeError, AssertionError])
def test_uuid_read_error_does_not_expose_paths(
    xpu: SimpleNamespace, error_type: type[Exception]
) -> None:
    def fail(_: int) -> None:
        raise error_type("Device unavailable: /sys/devices/private")

    xpu.get_device_properties = fail

    with pytest.raises(SystemExit, match=r"Cannot read Level Zero UUID$") as error:
        _IDENTITY.main()

    assert error.value.__suppress_context__


def test_requires_xpu_availability(xpu: SimpleNamespace) -> None:
    xpu.is_available = lambda: False

    with pytest.raises(SystemExit, match="Intel XPU is not available"):
        _IDENTITY.main()


@pytest.mark.parametrize("count", [0, 2])
def test_requires_configured_xpu_count(xpu: SimpleNamespace, count: int) -> None:
    xpu.device_count = lambda: count

    with pytest.raises(
        SystemExit, match=f"Expected exactly one allocated XPU, found {count}"
    ):
        _IDENTITY.main()
