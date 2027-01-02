# SPDX-License-Identifier: Apache-2.0
"""Tests for selecting native extensions for each wheel distribution."""

# Standard
from types import ModuleType
import sys

# Third Party
from setuptools import Extension
from setuptools.command.build_ext import build_ext
import pytest

# First Party
from setup_extensions import BuildPolicy, BuildProfile
from setup_extensions.common_cpp import (
    COMMON_EXTENSIONS,
    CommonExtSpec,
    build_common_cpp,
)


class _Profile(BuildProfile):
    """A hardware profile with per-extension flags and a separate device extension."""

    def __init__(self) -> None:
        self.common_names: list[str] = []

    def detect(self) -> bool:
        return True

    def build(self) -> tuple[list[Extension], dict[str, type]]:
        return [Extension("lmcache.test_device", sources=[])], {}

    def extra_cxx_flags_for(self, spec: CommonExtSpec) -> list[str]:
        self.common_names.append(spec.name)
        return ["-DDEVICE_PROFILE"]

    def default_cxx_flags(self) -> list[str]:
        return ["-DSTORAGE_PROFILE"]

    def requirements_file(self) -> str:
        return "device_requirements.txt"


@pytest.fixture(autouse=True)
def extension_metadata(monkeypatch: pytest.MonkeyPatch) -> None:
    """Use real setuptools extension metadata without a Torch toolchain.

    Torch's CppExtension adds framework-specific flags and returns an Extension.
    Collection policy only needs the latter, so substitute that constructor at
    the dependency boundary to keep these tests independent of device SDKs.
    """
    cpp_extension = ModuleType("torch.utils.cpp_extension")
    cpp_extension.CppExtension = Extension  # type: ignore[attr-defined]
    cpp_extension.BuildExtension = build_ext  # type: ignore[attr-defined]
    torch_utils = ModuleType("torch.utils")
    torch_utils.cpp_extension = cpp_extension  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch.utils", torch_utils)
    monkeypatch.setitem(sys.modules, "torch.utils.cpp_extension", cpp_extension)


@pytest.fixture(autouse=True)
def clean_build_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise a regular build independently of the runner's build flags."""
    monkeypatch.setattr(sys, "argv", ["setup.py"])
    for flag in ("NO_NATIVE_EXT", "NO_CUDA_EXT", "NO_GPU_EXT"):
        monkeypatch.delenv(flag, raising=False)


def test_client_collects_only_native_spec(monkeypatch: pytest.MonkeyPatch) -> None:
    """Client builds never evaluate flags for discarded server extensions."""
    profile = _Profile()

    def unavailable_storage(flags: list[str]) -> list[Extension]:
        raise RuntimeError("Client build must not need a storage SDK")

    monkeypatch.setattr(BuildPolicy, "collect_storage_backends", unavailable_storage)
    extensions, cmdclass = BuildPolicy.collect_client_extensions(profile)

    assert [ext.name for ext in extensions] == ["lmcache.lmcache_native"]
    assert profile.common_names == ["lmcache_native"]
    assert extensions[0].extra_compile_args["cxx"] == ["-DDEVICE_PROFILE", "-O3"]
    assert cmdclass == {"build_ext": build_ext}


@pytest.mark.parametrize("gpu_disabled", [False, True])
def test_full_collects_common_device_and_storage_extensions(
    monkeypatch: pytest.MonkeyPatch, gpu_disabled: bool
) -> None:
    """Full builds retain common extensions, optional device modules and storage."""
    profile = _Profile()
    if gpu_disabled:
        monkeypatch.setenv("NO_GPU_EXT", "1")

    def collect_storage(flags: list[str]) -> list[Extension]:
        return [Extension("lmcache.test_storage", sources=[], extra_compile_args=flags)]

    monkeypatch.setattr(BuildPolicy, "collect_storage_backends", collect_storage)
    extensions, cmdclass, requirements = BuildPolicy.collect_extensions(profile)

    expected = ["lmcache.lmcache_native", "lmcache.lmcache_redis", "lmcache.lmcache_fs"]
    if not gpu_disabled:
        expected.append("lmcache.test_device")
    expected.append("lmcache.test_storage")
    assert [ext.name for ext in extensions] == expected
    assert profile.common_names == ["lmcache_native", "lmcache_redis", "lmcache_fs"]
    assert extensions[-1].extra_compile_args == ["-DSTORAGE_PROFILE"]
    assert requirements == "device_requirements.txt"
    assert cmdclass == {"build_ext": build_ext}


@pytest.mark.parametrize("mode", ["sdist", "NO_NATIVE_EXT", "NO_CUDA_EXT"])
def test_native_disabled_skips_both_distributions(
    monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    """No native extension metadata is collected when native builds are disabled."""
    if mode == "sdist":
        monkeypatch.setattr(sys, "argv", ["setup.py", "sdist"])
    else:
        monkeypatch.setenv(mode, "1")
    profile = _Profile()

    assert BuildPolicy.collect_extensions(profile) == ([], {}, None)
    assert BuildPolicy.collect_client_extensions(profile) == ([], {})
    assert profile.common_names == []


@pytest.mark.parametrize(
    "names", [[], ["lmcache_fs"], ["lmcache_native", "lmcache_fs"]]
)
def test_common_builder_selects_requested_specs(names: list[str]) -> None:
    profile = _Profile()
    specs = [spec for spec in COMMON_EXTENSIONS if spec.name in names]

    extensions, cmdclass = build_common_cpp(profile, specs=specs)

    assert [ext.name for ext in extensions] == ["lmcache." + name for name in names]
    assert profile.common_names == names
    assert all(
        ext.extra_compile_args["cxx"] == ["-DDEVICE_PROFILE", "-O3"]
        for ext in extensions
    )
    assert cmdclass == {"build_ext": build_ext}


def test_common_builder_preserves_legacy_default() -> None:
    profile = _Profile()
    extensions, cmdclass = build_common_cpp(profile)
    assert [ext.name for ext in extensions] == [
        "lmcache." + spec.name for spec in COMMON_EXTENSIONS
    ]
    assert profile.common_names == [spec.name for spec in COMMON_EXTENSIONS]
    assert cmdclass == {"build_ext": build_ext}
