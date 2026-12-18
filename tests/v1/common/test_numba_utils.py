# SPDX-License-Identifier: Apache-2.0
"""Exercise Numba's real cache locators in independent Python processes."""

# Standard
from collections.abc import Iterator
from pathlib import Path
import json
import subprocess
import sys
import textwrap

# Third Party
import pytest

# First Party
from tests.import_utils import lmcache_subprocess_env

_WARNING = "Numba has no disk cache location"
_KERNEL = """
import json
import sys

if "--native" in sys.argv:
    from numba import njit
    decorate = njit(cache=True)
else:
    from lmcache.v1.common.numba_utils import njit_cached
    decorate = njit_cached

@decorate
def add_one(x):
    if x < 0:
        raise RuntimeError("kernel execution failed")
    return x + 1

if "--typing-error" in sys.argv:
    value = object()
elif "--negative" in sys.argv:
    value = -1
else:
    value = 41
answer = add_one(value)
print(json.dumps({
    "answer": answer,
    "compiled": bool(add_one.nopython_signatures),
    "cache_path": add_one.stats.cache_path,
    "cache_hits": sum(add_one.stats.cache_hits.values()),
}))
"""


@pytest.fixture
def kernel_env(tmp_path: Path) -> tuple[Path, dict[str, str]]:
    """Create a source file and an isolated cache environment for a subprocess."""
    source = tmp_path / "source"
    home = tmp_path / "home"
    source.mkdir()
    home.mkdir()
    script = source / "kernel.py"
    script.write_text(textwrap.dedent(_KERNEL))
    script.chmod(0o444)
    env = lmcache_subprocess_env()
    for name in ("NUMBA_CACHE_DIR", "NUMBA_CACHE_LOCATOR_CLASSES"):
        env.pop(name, None)
    env.update(
        HOME=str(home),
        XDG_CACHE_HOME=str(home),
        NUMBA_DISABLE_JIT="0",
        PYTHONDONTWRITEBYTECODE="1",
        LMCACHE_TRACK_USAGE="false",
    )
    return script, env


@pytest.fixture
def readonly_kernel(
    kernel_env: tuple[Path, dict[str, str]],
) -> Iterator[tuple[Path, dict[str, str]]]:
    """Make both source and user cache directories genuinely unwritable."""
    script, env = kernel_env
    source, home = script.parent, Path(env["HOME"])
    try:
        for directory in (source, home):
            directory.chmod(0o555)
            try:
                (directory / "write-probe").write_text("probe")
            except PermissionError:
                pass
            else:
                pytest.skip("This user can write to chmod(0555) directories")
        yield script, env
    finally:
        source.chmod(0o755)
        home.chmod(0o755)


def _run_kernel(
    script: Path, env: dict[str, str], *args: str
) -> subprocess.CompletedProcess[str]:
    """Run the fixture outside the checkout with the selected product package.

    Args:
        script: Source file to execute in a fresh interpreter.
        env: Environment selecting the product package and cache locations.
        *args: Arguments forwarded to the fixture script.

    Returns:
        Process result including its exit code and captured output.

    Raises:
        subprocess.TimeoutExpired: If the fixture takes longer than 60 seconds.
    """
    return subprocess.run(
        [sys.executable, str(script), *args],
        cwd=script.parent,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


def test_no_writable_cache_keeps_nopython_compilation(
    readonly_kernel: tuple[Path, dict[str, str]],
) -> None:
    """An actual permission failure loses disk persistence, not compiled code."""
    script, env = readonly_kernel
    original = _run_kernel(script, env, "--native")
    assert original.returncode != 0
    assert "no locator available" in original.stderr

    result = _run_kernel(script, env)
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout.splitlines()[-1])
    assert report["answer"] == 42
    assert report["compiled"] is True
    assert report["cache_path"] is None
    assert _WARNING in result.stderr


@pytest.mark.parametrize("location", ["user", "explicit"])
def test_writable_cache_is_reused_by_another_process(
    readonly_kernel: tuple[Path, dict[str, str]], tmp_path: Path, location: str
) -> None:
    """Respect both Numba's user cache and an explicit NUMBA_CACHE_DIR."""
    script, env = readonly_kernel
    if location == "user":
        cache_root = Path(env["HOME"])
        cache_root.chmod(0o755)
    else:
        cache_root = tmp_path / "numba-cache"
        env["NUMBA_CACHE_DIR"] = str(cache_root)

    first = _run_kernel(script, env)
    assert first.returncode == 0, first.stderr
    assert _WARNING not in first.stderr
    first_report = json.loads(first.stdout.splitlines()[-1])
    assert first_report["answer"] == 42
    assert first_report["compiled"] is True
    assert Path(first_report["cache_path"]).is_relative_to(cache_root)
    assert list(cache_root.rglob("*.nbi"))
    assert list(cache_root.rglob("*.nbc"))

    second = _run_kernel(script, env)
    assert second.returncode == 0, second.stderr
    assert _WARNING not in second.stderr
    report = json.loads(second.stdout.splitlines()[-1])
    assert report["answer"] == 42
    assert report["cache_hits"] > 0


def test_invalid_cache_locator_configuration_propagates(
    kernel_env: tuple[Path, dict[str, str]],
) -> None:
    """Do not hide an unrelated RuntimeError raised by Numba's cache setup."""
    script, env = kernel_env
    env["NUMBA_CACHE_LOCATOR_CLASSES"] = "NotARealCacheLocator"
    result = _run_kernel(script, env)
    assert result.returncode != 0
    assert "Unknown cache locator class" in result.stderr
    assert _WARNING not in result.stderr


@pytest.mark.parametrize(
    ("argument", "error"),
    [
        ("--negative", "RuntimeError: kernel execution failed"),
        ("--typing-error", "numba.core.errors.TypingError"),
    ],
)
def test_compilation_and_execution_errors_propagate(
    kernel_env: tuple[Path, dict[str, str]], argument: str, error: str
) -> None:
    """Using the decorator does not suppress compilation or kernel errors."""
    script, env = kernel_env
    result = _run_kernel(script, env, argument)
    assert result.returncode != 0
    assert error in result.stderr


def test_product_kernels_work_without_a_cache_locator(
    kernel_env: tuple[Path, dict[str, str]], tmp_path: Path
) -> None:
    """All hash and CacheGen entry points work even in a root-run container."""
    _, env = kernel_env
    blocked_cache = tmp_path / "not-a-directory"
    blocked_cache.write_text("A file cannot hold a cache directory, even as root.")
    env["NUMBA_CACHE_DIR"] = str(blocked_cache)
    env["NUMBA_CACHE_LOCATOR_CLASSES"] = "UserProvidedCacheLocator"
    script = tmp_path / "product.py"
    script.write_text(
        textwrap.dedent(
            """
            import numpy as np
            import torch
            from lmcache.v1.common.token_hasher import (
                rolling_hash_windows_numba,
                chunk_hash_windows_numba,
                update_table_id_numba,
            )
            from lmcache.v1.platform.torch_ops import cachegen_kernels as codec

            tokens = np.array([1, 2, 3, 4], dtype=np.uint64)
            base = np.uint64(31)
            np.testing.assert_array_equal(
                rolling_hash_windows_numba(tokens, 2, base), [33, 65, 97]
            )
            np.testing.assert_array_equal(
                chunk_hash_windows_numba(tokens, 2, base), [33, 97]
            )
            table = np.zeros(8, dtype=np.int64)
            update_table_id_numba(
                np.array([1, 3], dtype=np.uint64),
                table, np.array([7, 11], dtype=np.int64)
            )
            np.testing.assert_array_equal(table, [0, 7, 0, 11, 0, 0, 0, 0])
            assert rolling_hash_windows_numba.nopython_signatures
            assert rolling_hash_windows_numba.stats.cache_path is None

            symbols = torch.arange(96).reshape(2, 16, 3).remainder(8).to(torch.int8)
            cdf = codec.calculate_cdf(symbols, 8)
            encoded = torch.zeros((2, 3, 128), dtype=torch.uint8)
            lengths = torch.zeros((2, 3), dtype=torch.int32)
            codec.encode_fast_new(cdf, symbols, encoded, lengths)
            decoded = torch.empty_like(symbols, dtype=torch.uint8)
            codec.decode_fast_new(cdf, encoded, lengths, decoded)
            assert torch.equal(decoded, symbols.to(torch.uint8))
            print("hashes and CacheGen roundtrip passed without disk caching")
            """
        )
    )
    result = _run_kernel(script, env)
    assert result.returncode == 0, result.stderr
    assert "hashes and CacheGen roundtrip passed" in result.stdout
    assert _WARNING in result.stderr
