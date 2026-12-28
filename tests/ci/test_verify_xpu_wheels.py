# SPDX-License-Identifier: Apache-2.0
"""Tests for the post-repair checks that every XPU wheel must pass.

``xpu_ops`` ships JIT-compiled SPIR-V, so a missing device image only fails at
the first kernel launch on a GPU; and the SYCL build links every extension with
``-no-intel-lib``, so the Intel compiler runtime must be neither vendored nor
NEEDED. The fake extensions are copies of ``true``, or shared objects built
with ``cc``, with sections added by ``objcopy``.
"""

# Standard
from pathlib import Path
from typing import Any
import os
import shutil
import subprocess
import zipfile

# Third Party
import pytest

# First Party
from tests.import_utils import repo_path

SCRIPT = repo_path(".github/scripts/verify_xpu_wheels.sh")
_EXTENSION = "lmcache/xpu_ops.cpython-312-x86_64-linux-gnu.so"

pytestmark = pytest.mark.skipif(
    shutil.which("objcopy") is None or shutil.which("readelf") is None,
    reason="needs binutils (objcopy, readelf)",
)


def _elf(path: Path, device_image: bool, needs: str = "") -> Path:
    """Write an ELF file at ``path``, optionally with a SYCL offload bundle.

    With ``needs``, the file is a shared object with a NEEDED entry for a stub
    library of that name.
    """
    if needs:
        cc = shutil.which("cc")
        assert cc is not None
        compile_empty = [cc, "-shared", "-x", "c", os.devnull, "-o"]
        subprocess.run([*compile_empty, str(path.with_name(needs))], check=True)
        source = path.with_suffix(".linked")
        subprocess.run(
            [
                *compile_empty,
                str(source),
                f"-L{path.parent}",
                "-Wl,--no-as-needed",
                f"-l:{needs}",
            ],
            check=True,
        )
    else:
        true = shutil.which("true")
        assert true is not None
        source = Path(true)
    command = ["objcopy"]
    if device_image:
        payload = path.with_suffix(".spv")
        payload.write_bytes(b"spirv")
        command += ["--add-section", f"__CLANG_OFFLOAD_BUNDLE__sycl-spir64={payload}"]
    subprocess.run([*command, str(source), str(path)], check=True)
    return path


def _wheel(
    tmp_path: Path,
    abi: str,
    ops: bool = True,
    device_image: bool = True,
    vendored: str = "",
    needs: str = "",
) -> Path:
    """Build a repaired-wheel stand-in for ``abi``, by default a passing one."""
    wheel = tmp_path / f"lmcache-1.0+xpu-cp314-{abi}-manylinux_2_28_x86_64.whl"
    with zipfile.ZipFile(wheel, "w") as bundle:
        bundle.writestr("lmcache/__init__.py", "")
        if ops:
            extension = _elf(tmp_path / f"{abi}-ops.so", device_image, needs)
            bundle.write(extension, _EXTENSION)
        if vendored:
            library = _elf(tmp_path / f"{abi}-{vendored}", device_image=False)
            bundle.write(library, f"lmcache.libs/{vendored}")
    return wheel


def _verify(*wheels: Path) -> subprocess.CompletedProcess[str]:
    bash = shutil.which("bash")
    assert bash is not None
    return subprocess.run(
        [bash, str(SCRIPT), *map(str, wheels)],
        capture_output=True,
        text=True,
        check=False,
    )


def test_accepts_wheels_with_a_device_image_and_no_compiler_runtime(
    tmp_path: Path,
) -> None:
    """Every wheel passes; an unrelated vendored library is allowed."""
    result = _verify(
        _wheel(tmp_path, "cp314"),
        _wheel(tmp_path, "cp314t", vendored="libz-0123abcd.so.1"),
    )

    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    "broken",
    [
        {"ops": False},
        {"device_image": False},
        {"vendored": "libsvml-0123abcd.so"},
        pytest.param(
            {"needs": "libsvml.so"},
            marks=pytest.mark.skipif(
                shutil.which("cc") is None, reason="needs a C compiler"
            ),
        ),
    ],
    ids=["no-xpu-ops", "no-device-image", "vendored-svml", "links-svml"],
)
def test_rejects_any_wheel_that_fails_a_check(
    tmp_path: Path, broken: dict[str, Any]
) -> None:
    """A bad wheel after a good one fails the run and is named in the error."""
    good = _wheel(tmp_path, "cp314")
    bad = _wheel(tmp_path, "cp314t", **broken)

    result = _verify(good, bad)

    assert result.returncode != 0
    assert bad.name in result.stderr
    assert good.name not in result.stderr
