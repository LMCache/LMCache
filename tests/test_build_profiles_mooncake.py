# SPDX-License-Identifier: Apache-2.0
"""Mooncake source SDK builds must inherit their own headers and ABI macros."""

# Standard
from pathlib import Path
import json
import shlex

# Third Party
import pytest

# First Party
from setup_extensions import BuildPolicy
from setup_extensions.storage_backend_profiles.mooncake import MooncakeStorageBackend


@pytest.fixture(autouse=True)
def clean_mooncake_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep build-profile inputs independent of the developer's SDK setup."""
    for name in (
        "MOONCAKE_INCLUDE_DIR",
        "MOONCAKE_LIB_DIR",
        "BUILD_MOONCAKE",
        "BUILD_WITH_MOONCAKE",
    ):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def sdk_build(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Model the configured SDK tree that owns the selected shared library."""
    build = tmp_path / "sdk build"
    lib = build / "mooncake-store" / "src"
    lib.mkdir(parents=True)
    (lib / "libmooncake_store.so").touch()
    (build / "CMakeCache.txt").write_text("CMAKE_BUILD_TYPE:STRING=Release\n")
    monkeypatch.setenv("MOONCAKE_LIB_DIR", str(lib))
    monkeypatch.setenv("BUILD_MOONCAKE", "1")
    return build


@pytest.mark.parametrize("representation", ["command", "arguments"])
def test_selected_sdk_supplies_headers_and_macros(
    sdk_build: Path, representation: str
) -> None:
    """BuildPolicy must produce a usable extension without copied SDK flags."""
    tokens = [
        "c++",
        "-I../sdk/include",
        "-isystem",
        "generated headers",
        "-DWITH_METRICS",
        "-DUSE_URING=1",
        "-Dmooncake_store_EXPORTS",
        "-c",
        "../sdk/mooncake-store/src/real_client.cpp",
    ]
    entry = {
        "directory": str(sdk_build),
        "file": "../sdk/mooncake-store/src/real_client.cpp",
        representation: shlex.join(tokens) if representation == "command" else tokens,
    }
    (sdk_build / "compile_commands.json").write_text(json.dumps([entry]))

    extensions = BuildPolicy.collect_storage_backends([])
    extension = next(
        ext for ext in extensions if ext.name == "lmcache.lmcache_mooncake"
    )

    assert str((sdk_build / "../sdk/include").resolve()) in extension.include_dirs
    assert str(sdk_build / "generated headers") in extension.include_dirs
    flags = extension.extra_compile_args["cxx"]
    assert "-DWITH_METRICS" in flags
    assert "-DUSE_URING=1" in flags
    assert "-Dmooncake_store_EXPORTS" not in flags
    assert "-DYLT_ENABLE_IBV" not in flags


def test_legacy_sdk_paths_remain_supported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An installed SDK without CMake metadata still accepts explicit paths."""
    includes = [str(tmp_path / "include"), str(tmp_path / "generated")]
    libraries = [str(tmp_path / "lib"), str(tmp_path / "dependencies")]
    monkeypatch.setenv("MOONCAKE_INCLUDE_DIR", ";".join(includes))
    monkeypatch.setenv("MOONCAKE_LIB_DIR", ";".join(libraries))

    extension = MooncakeStorageBackend().build(["-DPLATFORM_SETTING"])[0]

    assert all(path in extension.include_dirs for path in includes)
    assert all(path in extension.library_dirs for path in libraries)
    assert all(path in extension.runtime_library_dirs for path in libraries)
    assert "-DPLATFORM_SETTING" in extension.extra_compile_args["cxx"]
    assert "-DYLT_ENABLE_IBV" in extension.extra_compile_args["cxx"]


def test_inconsistent_sdk_definitions_fail_before_compiling(sdk_build: Path) -> None:
    """Ambiguous compile contexts must not silently choose an ABI."""
    commands = [
        {
            "directory": str(sdk_build),
            "file": "real_client.cpp",
            "arguments": ["c++", f"-DWITH_METRICS={value}", "-c", "real_client.cpp"],
        }
        for value in [0, 1]
    ]
    (sdk_build / "compile_commands.json").write_text(json.dumps(commands))

    with pytest.raises(ValueError, match="(?i)(conflict|ambiguous|inconsistent)"):
        MooncakeStorageBackend().build([])


def test_broken_sdk_metadata_names_the_file(sdk_build: Path) -> None:
    """A broken configured SDK database should produce an actionable error."""
    database = sdk_build / "compile_commands.json"
    database.write_text("[not valid JSON")

    with pytest.raises(ValueError, match="compile_commands.json"):
        MooncakeStorageBackend().build([])


def test_macro_redefinitions_preserve_compiler_order(sdk_build: Path) -> None:
    """A define/undefine/redefine sequence must retain its final meaning."""
    flags = ["-DWITH_METRICS=1", "-UWITH_METRICS", "-DWITH_METRICS=1"]
    entry = {
        "directory": str(sdk_build),
        "file": "real_client.cpp",
        "arguments": ["c++", *flags, "-c", "real_client.cpp"],
    }
    (sdk_build / "compile_commands.json").write_text(json.dumps([entry]))

    extension = MooncakeStorageBackend().build([])[0]

    assert extension.extra_compile_args["cxx"][-3:] == flags
