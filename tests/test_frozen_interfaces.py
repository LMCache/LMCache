# SPDX-License-Identifier: Apache-2.0
"""The frozen-interface check compares sources with tools/frozen_interfaces.lock."""

# Standard
from pathlib import Path
import importlib.util
import sys

# Third Party
import pytest

_REPO = Path(__file__).resolve().parents[1]
_CHECK_PATH = _REPO / "tools/check_frozen_interfaces.py"
_spec = importlib.util.spec_from_file_location("_lmcache_frozen_check", _CHECK_PATH)
if _spec is None or _spec.loader is None:
    raise ImportError(f"Cannot load frozen interface check from {_CHECK_PATH}")
_check = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = _check
_spec.loader.exec_module(_check)

_MODULE = "lmcache/v1/store.py"
_SOURCE = '''\
from dataclasses import dataclass

from lmcache.v1.common.frozen_interface import deprecated_interface, frozen_interface


@frozen_interface
class Store:
    """Stores objects."""

    LIMIT: int = 8

    def put(self, key: str, ttl: int = 30) -> bool:
        """Store one object."""
        return self._put(key, ttl)

    @deprecated_interface("put")
    def put_legacy(self, key: str) -> bool:
        """Old spelling of put."""
        return self.put(key)

    @property
    def size(self) -> int:
        """Number of stored objects."""
        return 0

    def _put(self, key: str, ttl: int) -> bool:
        return True


@frozen_interface
@dataclass(frozen=True)
class Key:
    """Identifies one object."""

    name: str
    shard: int = 0


class Helper:
    """Not part of the frozen surface."""

    def run(self) -> None:
        pass


def make_store() -> Store:
    return Store()


class _Private:
    pass
'''


def _write(root: Path, source: str, module: str = _MODULE) -> None:
    path = root / module
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source, encoding="utf-8")


def _run(root: Path, *args: str) -> int:
    return _check.main(["--root", str(root), *args])


@pytest.fixture
def tree(tmp_path: Path) -> Path:
    """A source tree with one frozen module and an up-to-date snapshot."""
    _write(tmp_path, _SOURCE)
    _write(tmp_path, "class Unrelated:\n    pass\n", "lmcache/v1/other.py")
    (tmp_path / "tools").mkdir()
    assert _run(tmp_path, "--update") == 0
    return tmp_path


def test_unchanged_tree_passes(tree: Path) -> None:
    assert _run(tree) == 0


def test_missing_snapshot_fails(tree: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (tree / _check.LOCK).unlink()
    assert _run(tree) == 1
    assert "Store" in capsys.readouterr().out


def test_snapshot_is_deterministic_and_lists_every_frozen_class(tree: Path) -> None:
    first = (tree / _check.LOCK).read_text(encoding="utf-8")
    assert _run(tree, "--update") == 0
    assert (tree / _check.LOCK).read_text(encoding="utf-8") == first
    assert "Store" in first and "Key" in first
    assert "put_legacy" in first and "deprecated_interface('put')" in first
    assert "_put" not in first.replace("put_legacy", "")
    assert "_Private" not in first and "Unrelated" not in first


@pytest.mark.parametrize(
    ("old", "new", "expected"),
    [
        pytest.param(
            "    @property\n",
            "    def drop(self, key: str) -> None:\n        pass\n\n    @property\n",
            "+    def drop(self, key: str) -> None",
            id="added-public-member",
        ),
        pytest.param(
            "    @property\n    def size(self) -> int:\n"
            '        """Number of stored objects."""\n        return 0\n',
            "",
            "-    @property def size(self) -> int",
            id="removed-member",
        ),
        pytest.param("ttl: int = 30", "ttl: int = 60", "ttl: int=60", id="default"),
        pytest.param(
            "ttl: int = 30) -> bool",
            "ttl: float = 30) -> bool",
            "ttl: float=30",
            id="arg",
        ),
        pytest.param(
            "ttl: int = 30) -> bool", "ttl: int = 30) -> int", "-> int", id="return"
        ),
        pytest.param("shard: int = 0", "shard: str = 0", "shard: str = 0", id="field"),
        pytest.param("LIMIT: int = 8", "LIMIT: int = 9", "LIMIT: int = 9", id="value"),
        pytest.param(
            "Store one object.", "Store one object, maybe.", "def put(", id="member-doc"
        ),
        pytest.param(
            "Stores objects.", "Stores things.", "frozen class Store", id="class-doc"
        ),
        pytest.param(
            "@frozen_interface\nclass Store:",
            "class Store:",
            "+  non-frozen class Store",
            id="removed-decorator",
        ),
        pytest.param(
            '    @deprecated_interface("put")\n',
            "",
            "deprecated_interface('put')",
            id="removed-deprecation",
        ),
        pytest.param(
            "class Store:", "class Store(dict):", "Store(dict)", id="changed-bases"
        ),
        pytest.param(
            "class _Private:",
            "class Extra:\n    pass\n\n\nclass _Private:",
            "new public class Extra",
            id="new-undecorated-class",
        ),
        pytest.param(
            "class _Private:",
            "def extra() -> None:\n    pass\n\n\nclass _Private:",
            "new public function extra",
            id="new-module-function",
        ),
    ],
)
def test_interface_change_is_detected(
    tree: Path,
    capsys: pytest.CaptureFixture[str],
    old: str,
    new: str,
    expected: str,
) -> None:
    assert old in _SOURCE
    _write(tree, _SOURCE.replace(old, new, 1))
    assert _run(tree) == 1
    out = capsys.readouterr().out
    assert expected in out
    assert _MODULE in out

    assert _run(tree, "--update") == 0
    assert _run(tree) == 0


@pytest.mark.parametrize(
    ("old", "new"),
    [
        pytest.param("return self._put(key, ttl)", "return True", id="body"),
        pytest.param(
            "    def _put(self, key: str, ttl: int) -> bool:",
            "    def _put(self, key: str) -> bool:",
            id="private-member",
        ),
        pytest.param(
            "class _Private:",
            "class _Other:\n    pass\n\n\nclass _Private:",
            id="private-class",
        ),
        pytest.param(
            '    """Store one object."""',
            '    """Store one object."""  # a comment',
            id="comment",
        ),
        pytest.param(
            "    def run(self)", "    def run(self, n: int = 1)", id="non-frozen"
        ),
    ],
)
def test_other_changes_pass(tree: Path, old: str, new: str) -> None:
    assert old in _SOURCE
    _write(tree, _SOURCE.replace(old, new, 1))
    assert _run(tree) == 0


def test_new_frozen_class_in_another_module_is_detected(
    tree: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _write(
        tree,
        "from lmcache.v1.common.frozen_interface import frozen_interface\n\n\n"
        "@frozen_interface\nclass Late:\n    pass\n",
        "lmcache/v1/other.py",
    )
    assert _run(tree) == 1
    assert "+  frozen class Late" in capsys.readouterr().out


def test_bare_deprecated_interface_is_rejected(
    tree: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _write(
        tree, _SOURCE.replace('@deprecated_interface("put")', "@deprecated_interface")
    )
    assert _run(tree, "--update") == 1
    assert "@deprecated_interface()" in capsys.readouterr().out


def test_lmcache_deprecate_in_frozen_class_is_rejected(
    tree: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = _SOURCE.replace(
        '    @deprecated_interface("put")\n',
        '    @lmcache_deprecate("use put")\n',
    )
    _write(tree, source)
    assert _run(tree, "--update") == 1
    out = capsys.readouterr().out
    assert f"{_MODULE}:" in out and "@deprecated_interface" in out

    _write(
        tree,
        _SOURCE
        + "\n\nclass Loose:\n"
        + '    @lmcache_deprecate("x")\n'
        + "    def f(self) -> None:\n"
        + "        pass\n",
    )
    assert _run(tree, "--update") == 0
