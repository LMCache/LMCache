# SPDX-License-Identifier: Apache-2.0
"""Internal prefetch request variants."""

# First Party
from lmcache.v1.distributed.api import PrefetchLockMode, PrefetchTaskSpec


class DeferredL2PrefetchTaskSpec(PrefetchTaskSpec):
    """Plan a prefix and retain L1 locks while leaving L2 loads to MP retrieve."""

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.fetching_policy != "prefix" or self.lock_mode != PrefetchLockMode.LOCK:
            raise ValueError("deferred L2 load requires prefix fetching and read locks")
