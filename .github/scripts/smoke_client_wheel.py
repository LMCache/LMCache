# SPDX-License-Identifier: Apache-2.0
"""Check the installed lmcache-client wheel; run with -I outside the checkout."""

# Standard
from importlib import metadata
from pathlib import Path, PurePosixPath

# Third Party
import torch  # noqa: F401 -- the native extension needs torch loaded first

# First Party
# vLLM's in-tree lmcache_mp_connector imports these at module level; vLLM loads
# it whenever it resolves LMCacheMPConnector by name (e.g. MultiConnector stats).
from lmcache.integration.vllm.utils import mla_enabled  # noqa: F401
from lmcache.utils import init_logger
from lmcache.v1.client.transport.factory import RequestClientFactory
from lmcache.v1.common.custom_types import BlockAllocationRecord
from lmcache.v1.common.logging import init_logger as common_init_logger
from lmcache.v1.multiprocess.custom_types import (
    BlockAllocationRecord as OldPathBlockAllocationRecord,
)
import lmcache
import lmcache.lmcache_native  # noqa: F401 -- lmcache/__init__.py hides a failed load
import lmcache.sdk  # noqa: F401 -- the SDK ships too, with its own imports

# Server paths that the full lmcache wheel keeps.
FULL_WHEEL_ONLY = (
    "lmcache/cli/",
    "lmcache/v1/multiprocess/",
)
# Re-export modules under those paths that the client ships for the old import
# paths the built-in LMCacheMPConnector in vLLM v0.34.0 imports.
COMPAT_MODULES = (
    "lmcache/v1/multiprocess/__init__",
    "lmcache/v1/multiprocess/custom_types",
)


def is_compat_module(path: str) -> bool:
    """Whether a RECORD path is a COMPAT_MODULES source or its compiled bytecode.

    Args:
        path: A file path from the distribution's RECORD.

    Returns:
        True for ``<module>.py`` and ``__pycache__/<module>.<tag>.pyc`` entries.
    """
    p = PurePosixPath(path)
    if p.parent.name == "__pycache__":
        p = p.parent.parent / p.name.split(".", 1)[0]
    else:
        p = p.with_suffix("")
    return str(p) in COMPAT_MODULES


def main() -> None:
    """Check file ownership and exclusions, then create request clients."""
    distribution = metadata.distribution("lmcache-client")
    init = distribution.locate_file("lmcache/__init__.py")
    assert Path(lmcache.__file__).samefile(str(init)), lmcache.__file__
    leaked = [
        str(f)
        for f in distribution.files or ()
        if str(f).startswith(FULL_WHEEL_ONLY) and not is_compat_module(str(f))
    ]
    assert not leaked, leaked
    assert init_logger is common_init_logger
    assert OldPathBlockAllocationRecord is BlockAllocationRecord
    for url in ("grpc://127.0.0.1:1", "tcp://127.0.0.1:1"):
        RequestClientFactory.create(url).close()
    print("Client wheel smoke passed:", distribution.version, lmcache.__file__)


if __name__ == "__main__":
    main()
