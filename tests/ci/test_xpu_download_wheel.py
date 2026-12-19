# SPDX-License-Identifier: Apache-2.0
"""Tests for the XPU nightly wheel downloader's per-interpreter wheel choice.

The nightly XPU artifact holds one wheel per CPython ABI, and both Buildkite XPU
pipelines install the one built for the CI image's interpreter.
"""

# Standard
from pathlib import Path
from types import ModuleType
import hashlib
import importlib.util
import io
import sys
import sysconfig
import tempfile
import zipfile

# Third Party
from packaging.tags import sys_tags
import pytest

# First Party
from tests.import_utils import repo_path

_SCRIPT = repo_path(".buildkite/k3_tests/xpu/download-wheel.py")
_VERSION = "0.5.10.dev3+xpu"
# auditwheel tags the wheels for both policies they satisfy.
_PLATFORM = "manylinux_2_27_x86_64.manylinux_2_28_x86_64"
# Free-threaded wheels keep the plain python tag: cp314-cp314t, not cp314t-cp314t.
_ARTIFACT = [
    f"lmcache-{_VERSION}-{python}-{abi}-{_PLATFORM}.whl"
    for python, abi in (
        ("cp310", "cp310"),
        ("cp311", "cp311"),
        ("cp312", "cp312"),
        ("cp313", "cp313"),
        ("cp314", "cp314"),
        ("cp314", "cp314t"),
        ("cp315", "cp315"),
        ("cp315", "cp315t"),
    )
]


class _Opener:
    """Serve one artifact archive the way urllib's opener returns a response."""

    def __init__(self, archive: bytes) -> None:
        self.archive = archive

    def open(self, request: object, timeout: float) -> io.BytesIO:
        return io.BytesIO(self.archive)


@pytest.fixture(scope="module")
def downloader() -> ModuleType:
    """Load the hyphenated script, which lives outside any package."""
    spec = importlib.util.spec_from_file_location(
        "_lmcache_xpu_download_wheel", _SCRIPT
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_interpreter_abi_tag_is_the_abi_pip_prefers_here(
    downloader: ModuleType,
) -> None:
    """The tag is the interpreter-specific ABI of this interpreter's best tag."""
    assert downloader.interpreter_abi_tag() == next(iter(sys_tags())).abi


def test_free_threaded_interpreters_use_the_t_abi(
    downloader: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A free-threaded build (``Py_GIL_DISABLED``) installs the ``cpXYt`` wheel."""
    config_var = sysconfig.get_config_var
    monkeypatch.setattr(
        sysconfig,
        "get_config_var",
        lambda name: 1 if name == "Py_GIL_DISABLED" else config_var(name),
    )
    major, minor = sys.version_info[:2]
    assert downloader.interpreter_abi_tag() == f"cp{major}{minor}t"


@pytest.mark.parametrize(
    ("abi_tag", "expected"),
    [("cp312", _ARTIFACT[2]), ("cp314", _ARTIFACT[4]), ("cp314t", _ARTIFACT[5])],
)
def test_select_wheel_returns_the_wheel_built_for_the_abi(
    downloader: ModuleType, abi_tag: str, expected: str
) -> None:
    """Each ABI selects its own wheel, keeping cp314 and cp314t apart."""
    assert downloader.select_wheel(_ARTIFACT, abi_tag) == expected


@pytest.mark.parametrize(
    "names",
    [
        [name for name in _ARTIFACT if "-cp314-cp314-" not in name],
        _ARTIFACT + [_ARTIFACT[4].replace(_VERSION, "0.5.10.dev4+xpu")],
        [f"dist/{_ARTIFACT[4]}"],
    ],
    ids=["missing", "ambiguous", "nested-path"],
)
def test_select_wheel_requires_exactly_one_wheel_for_the_abi(
    downloader: ModuleType, names: list[str]
) -> None:
    """Anything but one bare wheel name for the ABI fails and lists the artifact."""
    with pytest.raises(RuntimeError) as excinfo:
        downloader.select_wheel(names, "cp314")
    assert all(name in str(excinfo.value) for name in names)


def test_main_prints_the_wheel_written_for_this_interpreter(
    downloader: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """The Buildkite entry point extracts the artifact's wheel for its own Python."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as bundle:
        for name in _ARTIFACT:
            bundle.writestr(name, name)
    archive = buffer.getvalue()
    monkeypatch.setattr(downloader, "build_opener", lambda *_: _Opener(archive))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setenv("XPU_WHEEL_ARTIFACT_ID", "123")
    monkeypatch.setenv(
        "XPU_WHEEL_ARTIFACT_DIGEST", f"sha256:{hashlib.sha256(archive).hexdigest()}"
    )
    monkeypatch.setenv("GITHUB_TOKEN", "token")

    downloader.main()

    wheel = Path(capsys.readouterr().out.strip())
    abi = next(iter(sys_tags())).abi
    expected = next(
        name for name in _ARTIFACT if name.endswith(f"-{abi}-{_PLATFORM}.whl")
    )
    assert wheel.parent.parent == tmp_path
    assert wheel.name == expected
    assert wheel.read_text() == expected
