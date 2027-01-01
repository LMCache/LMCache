# SPDX-License-Identifier: Apache-2.0
"""LMCache setup script — policy-driven extension build.

Uses the strategy pattern so that each platform lives in its own file
under ``setup_extensions/build_profiles/``.  Adding a new platform requires
zero changes to this file.
"""

# Standard
from pathlib import Path
from types import ModuleType
import importlib.util
import os
import re
import sys

ROOT_DIR = Path(__file__).parent
# Ensure the project root is importable when ``setup.py`` runs inside a
# PEP 517 build subprocess (where CWD is not added to ``sys.path``).
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

# Third Party
from setuptools import find_packages, setup  # noqa: E402
from setuptools.command.build_py import build_py as _build_py  # noqa: E402
from setuptools.command.egg_info import egg_info as _egg_info  # noqa: E402

# First Party
from setup_extensions import BuildPolicy, BuildProfile  # noqa: E402
from setup_extensions.ext_api_headers import EXT_API_HEADERS  # noqa: E402


def _read_requirements(path: Path) -> list[str]:
    if not path.exists():
        return []
    reqs: list[str] = []
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if line and not line.startswith("#"):
            reqs.append(line)
    return reqs


def _load_proto_generator() -> ModuleType:
    """Load the proto generator without importing the LMCache package."""
    generator_path = (
        ROOT_DIR
        / "lmcache"
        / "v1"
        / "transport"
        / "grpc"
        / "_proto_gen"
        / "_generate.py"
    )
    spec = importlib.util.spec_from_file_location(
        "_lmcache_proto_generate", generator_path
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load gRPC proto generator: {generator_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _BuildPyWithGrpcStubs(_build_py):
    """Generate ignored gRPC bindings before packaging LMCache, and ship the
    native extension API headers with it."""

    def run(self) -> None:
        distribution_name = self.distribution.get_name().replace("_", "-").lower()
        if distribution_name != "lmcache-cli":
            generator = _load_proto_generator()
            for package in generator.GENERATED_PACKAGES:
                generator.generate(package)
        super().run()
        if distribution_name != "lmcache-cli":
            self._copy_ext_api_headers()

    def _copy_ext_api_headers(self) -> None:
        """Copy csrc/<rel> to lmcache/include/<rel> (see lmcache.get_include)."""
        include_dir = Path(self.build_lib) / "lmcache" / "include"
        for rel in EXT_API_HEADERS:
            dst = include_dir / rel
            self.mkpath(str(dst.parent))
            self.copy_file(str(ROOT_DIR / "csrc" / rel), str(dst))


class _EggInfoWithNixlConnector(_egg_info):
    """Add the native NIXL connector, at this version, to the nixl extra."""

    def run(self) -> None:
        nixl_extra = self.distribution.extras_require.get("nixl")
        version = self.distribution.get_version()
        # lmcache-nixl is published only at release versions, so dev builds
        # keep the extra to the nixl runtime. The release-version pattern is
        # also in stamp_nixl_version.sh. egg_info can run more than once in a
        # process, so append only once.
        if (
            nixl_extra is not None
            and re.fullmatch(r"\d+\.\d+\.\d+((a|b|rc)\d+)?(\.post\d+)?", version)
            and not any(req.startswith("lmcache-nixl") for req in nixl_extra)
        ):
            nixl_extra.append(f"lmcache-nixl=={version}")
        super().run()


if __name__ == "__main__":
    policy = BuildPolicy()
    profile = policy.resolve_profile()
    client_build = os.environ.get("LMCACHE_CLIENT_BUILD") == "1"
    if client_build:
        ext_modules, cmdclass = policy.collect_client_extensions(profile)
        req_file = None
    else:
        ext_modules, cmdclass, req_file = policy.collect_extensions(profile)
    cmdclass["build_py"] = _BuildPyWithGrpcStubs
    cmdclass["egg_info"] = _EggInfoWithNixlConnector

    install_requires = _read_requirements(ROOT_DIR / "requirements" / "common.txt")
    # Platform-neutral extras; the build profile adds its own below.
    extras_require: dict[str, list[str]] = {
        "kafka": _read_requirements(ROOT_DIR / "requirements" / "kafka.txt"),
        "raw-block": ["lmcache-rust-raw-block-io"],
        "grpc-native": _read_requirements(
            ROOT_DIR / "requirements" / "grpc_native.txt"
        ),
    }
    if (
        not BuildProfile.is_gpu_ext_disabled()
        and req_file is not None
        and profile is not None
    ):
        install_requires += _read_requirements(ROOT_DIR / "requirements" / req_file)
        for extra_name, extra_req_file in profile.extras_requirements().items():
            extras_require[extra_name] = _read_requirements(
                ROOT_DIR / "requirements" / extra_req_file
            )

    rust_options = {}
    if (
        os.environ.get("LMCACHE_BUILD_RUST_CORE") == "1"
        and not client_build
        and not BuildProfile.is_native_ext_disabled()
        and not BuildProfile.is_building_sdist()
    ):
        # CLI and client builds use separate pyprojects without this dependency.
        # Third Party
        from setuptools_rust import Binding, RustExtension

        # Wheel test dependencies still need the builder's default Cargo.
        rust_bin = os.environ.get("LMCACHE_RUST_CORE_BIN")
        rust_env = None
        if rust_bin:
            rust_env = os.environ.copy()
            rust_env["PATH"] = os.pathsep.join(
                (rust_bin, rust_env.get("PATH", os.defpath))
            )
        rust_options["rust_extensions"] = [
            RustExtension(
                "lmcache.v1.distributed._rust_core",
                path="rust/core/Cargo.toml",
                binding=Binding.PyO3,
                cargo_manifest_args=["--locked"],
                env=rust_env,
            )
        ]

    setup(
        packages=find_packages(exclude=("csrc",)),
        ext_modules=ext_modules,
        cmdclass=cmdclass,
        include_package_data=True,
        install_requires=install_requires,
        # Separate the wheel staging trees so the default build cannot pick up
        # a previously compiled Rust extension.
        options={"build": {"build_base": "build/rust-core"}} if rust_options else {},
        **rust_options,
        extras_require=extras_require,
    )
