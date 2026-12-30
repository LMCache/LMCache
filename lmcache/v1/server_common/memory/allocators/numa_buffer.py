# SPDX-License-Identifier: Apache-2.0
"""Build a single NUMA-bound CPU buffer for a lazy DRAM pool."""

# Third Party
import torch

# First Party
from lmcache.v1.server_common.memory.allocators.constants import PIN_CHUNK_BYTES

_MAX_RUN_BYTES = 1 << 30


def alloc_numa_buffer(sizes: dict[int, int], alignment: int) -> torch.Tensor:
    """Reserve a contiguous anonymous tensor with per-node Linux memory policies.

    Args:
        sizes: Allowed node IDs and positive whole registration-chunk quotas.
        alignment: Required power-of-two alignment of the tensor base.

    Returns:
        A flat CPU byte tensor owning the backing mapping.

    Raises:
        ValueError: Invalid alignment, node ID or quota size.
        RuntimeError: The platform lacks NUMA policy support.
        OSError: Mapping or binding a subrange failed.
    """
    if alignment <= 0 or alignment & (alignment - 1):
        raise ValueError("Expected power-of-two alignment")
    if not sizes or any(
        node < 0 or size <= 0 or size % PIN_CHUNK_BYTES for node, size in sizes.items()
    ):
        raise ValueError("Expected positive whole pin chunks per NUMA node")
    # Load the native entry only when a pool explicitly requests placement.
    # First Party
    from lmcache.lmcache_native import alloc_numa_ptr_multi

    # Alternate bounded runs in proportion to each quota. Each policy
    # boundary falls between pin chunks, including in the initial prefix.
    rounds = 1
    if len(sizes) > 1:
        rounds = (max(sizes.values()) + _MAX_RUN_BYTES - 1) // _MAX_RUN_BYTES
    runs = []
    for step in range(rounds):
        for node, size in sizes.items():
            chunks = size // PIN_CHUNK_BYTES
            start = step * chunks // rounds
            end = (step + 1) * chunks // rounds
            if end > start:
                runs.append((node, (end - start) * PIN_CHUNK_BYTES))

    # Tensor views retain the native buffer until the last storage reference.
    return torch.frombuffer(alloc_numa_ptr_multi(runs, alignment), dtype=torch.uint8)
