# SPDX-License-Identifier: Apache-2.0
"""Mooncake L2 storage backend profile.

Builds the ``lmcache.lmcache_mooncake`` extension when the Mooncake SDK
is available.  Enabled via ``BUILD_WITH_MOONCAKE=1`` or auto-detected
through ``MOONCAKE_INCLUDE_DIR`` / ``BUILD_MOONCAKE`` env vars.
"""

# Standard
from pathlib import Path
from typing import TYPE_CHECKING, cast
import json
import os
import shlex

if TYPE_CHECKING:
    # Third Party
    from setuptools.extension import Extension

# First Party
from setup_extensions.storage_backend_profiles import StorageBackendProfile


def _compile_options(entry: dict[str, object]) -> tuple[list[str], list[str]]:
    """Read header paths and ABI definitions without executing the SDK command.

    Args:
        entry: A CMake compilation database record for the SDK client.

    Returns:
        Absolute include paths and ordered macro definitions/undefinitions.

    Raises:
        ValueError: If the argument representation is invalid.
        StopIteration: If a separated option has no following value.
    """
    directory = Path(cast(str, entry["directory"]))
    arguments = entry.get("arguments")
    if arguments is None:
        arguments = shlex.split(cast(str, entry["command"]))
    if not isinstance(arguments, list) or not all(
        isinstance(token, str) for token in arguments
    ):
        raise ValueError("compiler arguments must be a list of strings")
    includes: list[str] = []
    definitions: list[str] = []
    tokens = iter(cast(list[str], arguments))
    for token in tokens:
        if token in ("-I", "-isystem", "-D", "-U"):
            option, value = token, next(tokens)
        elif token.startswith("-isystem"):
            option, value = "-isystem", token[len("-isystem") :]
        elif token.startswith(("-I", "-D", "-U")):
            option, value = token[:2], token[2:]
        else:
            continue
        if option in ("-I", "-isystem"):
            includes.append(str((directory / value).resolve()))
        elif not value.split("=", 1)[0].endswith("_EXPORTS"):
            definitions.append(option + value)
    return list(dict.fromkeys(includes)), definitions


def _sdk_compile_context(library_dirs: list[str]) -> tuple[list[str], list[str]] | None:
    """Find the selected shared SDK's CMake compiler context, if available.

    Only inspect ancestors of an explicitly configured library directory. Installed
    SDKs without compilation metadata keep using the explicit include/flag path.
    Conflicting contexts fail rather than guessing an ABI.

    Args:
        library_dirs: Explicit SDK library search directories, in linker order.

    Returns:
        SDK includes and macro options, or None when no SDK context is found.

    Raises:
        ValueError: If the compilation database is malformed or has conflicting
            client contexts.
    """
    for library_dir in library_dirs:
        directory = Path(library_dir).resolve()
        if not (directory / "libmooncake_store.so").is_file():
            continue
        for parent in (directory, *directory.parents):
            database = parent / "compile_commands.json"
            if not database.is_file() or not (parent / "CMakeCache.txt").is_file():
                continue
            try:
                entries = cast(
                    list[dict[str, object]], json.loads(database.read_text())
                )
                contexts = [
                    _compile_options(entry)
                    for entry in entries
                    if Path(cast(str, entry["file"])).name == "real_client.cpp"
                ]
            except (ValueError, KeyError, TypeError, StopIteration) as error:
                raise ValueError(
                    f"Invalid Mooncake build metadata {database}: {error}"
                ) from error
            if contexts:
                if any(context != contexts[0] for context in contexts[1:]):
                    raise ValueError(
                        f"Conflicting Mooncake compile contexts in {database}"
                    )
                return contexts[0]
            break
    return None


class MooncakeStorageBackend(StorageBackendProfile):
    """Mooncake distributed KV-cache storage backend."""

    name = "mooncake"
    env_var = "BUILD_WITH_MOONCAKE"

    def detect(self) -> bool:
        """Detect Mooncake SDK via legacy env vars."""
        mc_env = os.environ.get("BUILD_MOONCAKE")
        if mc_env is not None:
            return mc_env == "1"
        return os.environ.get("MOONCAKE_INCLUDE_DIR", "") != ""

    def build(self, extra_cxx_flags: list[str]) -> list["Extension"]:
        """Build against the selected SDK, inheriting its CMake compiler context.

        Args:
            extra_cxx_flags: Compiler flags supplied by the platform build profile.

        Returns:
            The native Mooncake extension definition.

        Raises:
            ValueError: If discovered SDK compilation metadata is invalid or
                contains conflicting compiler contexts.
        """
        # Third Party
        from torch.utils import cpp_extension

        mc_include = os.environ.get("MOONCAKE_INCLUDE_DIR", "")
        mc_lib = os.environ.get("MOONCAKE_LIB_DIR", "")
        mc_include_dirs = [
            "csrc/storage_backends",
            "csrc/storage_backends/mooncake",
        ]
        if mc_include:
            mc_include_dirs.extend(mc_include.split(";"))
        mc_library_dirs: list[str] = []
        if mc_lib:
            mc_library_dirs.extend(mc_lib.split(";"))
        context = _sdk_compile_context(mc_library_dirs)
        sdk_flags = ["-DYLT_ENABLE_IBV"]
        if context is not None:
            sdk_includes, sdk_flags = context
            mc_include_dirs.extend(sdk_includes)
        return [
            cpp_extension.CppExtension(
                "lmcache.lmcache_mooncake",
                sources=[
                    "csrc/storage_backends/mooncake/pybind.cpp",
                    "csrc/storage_backends/mooncake/connector.cpp",
                ],
                include_dirs=mc_include_dirs,
                library_dirs=mc_library_dirs,
                libraries=["mooncake_store"],
                runtime_library_dirs=mc_library_dirs,
                extra_compile_args={
                    "cxx": extra_cxx_flags + ["-O3", "-std=c++20"] + sdk_flags,
                },
            ),
        ]
