# SPDX-License-Identifier: Apache-2.0
"""Common C++ extension builders shared by all backends.

The full distribution builds these extensions (lmcache_native, Redis,
filesystem) regardless of hardware backend. The client distribution builds
only lmcache_native.
"""

# Standard
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

ROOT_DIR = Path(__file__).parent.parent

if TYPE_CHECKING:
    # Third Party
    from setuptools.extension import Extension

    # First Party
    from setup_extensions.build_profiles import BuildProfile


@dataclass(frozen=True)
class CommonExtSpec:
    """Declarative spec for a common C++ extension."""

    name: str
    sources: list[str]
    include_dirs: list[str]


COMMON_EXTENSIONS: list[CommonExtSpec] = [
    CommonExtSpec(
        name="lmcache_native",
        sources=[
            "csrc/lmcache_native/bitmap.cpp",
            "csrc/lmcache_native/cache_flush.cpp",
            "csrc/lmcache_native/fold.cpp",
            "csrc/lmcache_native/periodic_event_notifier.cpp",
            "csrc/lmcache_native/pybind.cpp",
            "csrc/lmcache_native/ttl_lock.cpp",
            "csrc/lmcache_native/utils.cpp",
        ],
        include_dirs=["csrc/lmcache_native", "csrc"],
    ),
    CommonExtSpec(
        name="lmcache_redis",
        sources=[
            "csrc/storage_backends/redis/pybind.cpp",
            "csrc/storage_backends/redis/connector.cpp",
        ],
        include_dirs=[
            "csrc/storage_backends",
            "csrc/storage_backends/redis",
        ],
    ),
    CommonExtSpec(
        name="lmcache_fs",
        sources=[
            "csrc/storage_backends/fs/pybind.cpp",
            "csrc/storage_backends/fs/connector.cpp",
        ],
        include_dirs=[
            "csrc/storage_backends",
            "csrc/storage_backends/fs",
        ],
    ),
]


def build_common_cpp(
    profile: "BuildProfile | None" = None,
) -> tuple[list["Extension"], dict]:
    """Build pure C++ extensions that do not depend on any backend.

    Args:
        profile: Resolved backend profile (or ``None``).  Each spec in
            :data:`COMMON_EXTENSIONS` queries ``profile.extra_cxx_flags_for``
            to obtain its per-extension extra flags.

    Returns:
        ``(ext_modules, cmdclass)`` tuple.
    """
    return _build_common_cpp(profile, COMMON_EXTENSIONS)


def _build_common_cpp(
    profile: "BuildProfile | None",
    specs: list[CommonExtSpec],
) -> tuple[list["Extension"], dict[str, type]]:
    """Build the selected common extension specifications.

    Args:
        profile: Resolved hardware profile, or ``None``.
        specs: Specifications to materialize as extensions.

    Returns:
        ``(ext_modules, cmdclass)`` tuple.
    """
    # Third Party
    from torch.utils import cpp_extension

    ext_modules = [
        cpp_extension.CppExtension(
            "lmcache." + spec.name,
            sources=spec.sources,
            include_dirs=[str(ROOT_DIR / d) for d in spec.include_dirs],
            extra_compile_args={
                "cxx": (
                    (profile.extra_cxx_flags_for(spec) if profile else []) + ["-O3"]
                ),
            },
        )
        for spec in specs
    ]
    cmdclass = {"build_ext": cpp_extension.BuildExtension}
    return ext_modules, cmdclass
