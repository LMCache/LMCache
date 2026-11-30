# SPDX-License-Identifier: Apache-2.0
"""NUMA topology discovery and MemFree water-filling planner for L1 memory."""

# Future
from __future__ import annotations

# Standard
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
import os
import re

# First Party
from lmcache.v1.common.logging import init_logger

logger = init_logger(__name__)

_SYSFS_NODE_ROOT = Path("/sys/devices/system/node")
_THREAD_STATUS = Path("/proc/thread-self/status")
_MEMINFO_LINE_RE = re.compile(r"^Node\s+(\d+)\s+(\w+):\s+(\d+)\s+kB$")
# 64 KiB aligns with both 4 KiB and 64 KiB OS page sizes while keeping block
# counts small on multi-hundred-GiB L1 pools.
_MIN_SHARD_BLOCK_BYTES = 65536


@dataclass(frozen=True)
class NumaNodeInfo:
    """Process-usable NUMA node descriptor."""

    node_id: int
    cpus: frozenset[int]
    mem_total_bytes: int


@dataclass(frozen=True)
class ShardPlan:
    """Planned pinned-memory shard assigned to one NUMA node."""

    node_id: int
    size_bytes: int
    cpus: frozenset[int]


def parse_cpu_or_node_list(spec: str) -> list[int]:
    """Parse a Linux sysfs cpulist/nodelist string such as ``'0-3,8,10-11'``.

    Args:
        spec: Comma-separated integers or inclusive ranges.

    Returns:
        Sorted list of unique node or CPU IDs.

    Raises:
        ValueError: If an integer token or range is malformed.
    """
    result: list[int] = []
    for part in spec.strip().split(","):
        token = part.strip()
        if not token:
            continue
        if "-" in token:
            start_s, end_s = token.split("-", 1)
            start, end = int(start_s), int(end_s)
            if end < start:
                raise ValueError(f"Invalid range {token!r} in list {spec!r}")
            result.extend(range(start, end + 1))
        else:
            result.append(int(token))
    return sorted(set(result))


def align_up(size: int, align_bytes: int) -> int:
    """Round ``size`` up to a multiple of power-of-two ``align_bytes``.

    Args:
        size: Byte size to align.
        align_bytes: Power-of-two alignment boundary.

    Returns:
        Aligned byte size.
    """
    if size <= 0:
        return 0
    return (size + align_bytes - 1) & (~(align_bytes - 1))


def _parse_node_meminfo(meminfo_path: Path) -> dict[str, int]:
    values: dict[str, int] = {}
    try:
        content = meminfo_path.read_text(encoding="utf-8")
    except OSError as exc:
        logger.warning("Failed to read NUMA meminfo at %s: %s", meminfo_path, exc)
        return values
    for line in content.splitlines():
        m = _MEMINFO_LINE_RE.match(line.strip())
        if m:
            values[m.group(2)] = int(m.group(3)) * 1024
    return values


def read_numa_memfree_bytes(
    node_ids: Sequence[int],
    *,
    sysfs_root: Path = _SYSFS_NODE_ROOT,
) -> dict[int, int]:
    """Read current ``MemFree`` in bytes for each requested NUMA node.

    Args:
        node_ids: NUMA node IDs to inspect.
        sysfs_root: Sysfs node root directory.

    Returns:
        Mapping of node ID to free bytes.
    """
    result: dict[int, int] = {}
    for nid in node_ids:
        info = _parse_node_meminfo(sysfs_root / f"node{nid}" / "meminfo")
        if "MemFree" in info:
            result[nid] = info["MemFree"]
    return result


def discover_process_numa_nodes(
    *,
    sysfs_root: Path = _SYSFS_NODE_ROOT,
    allowed_cpus: frozenset[int] | None = None,
    status_path: Path = _THREAD_STATUS,
) -> list[NumaNodeInfo]:
    """Intersect sysfs online NUMA nodes with process CPU and memory masks.

    Args:
        sysfs_root: Sysfs NUMA node root directory.
        allowed_cpus: Optional override for thread CPU affinity.
        status_path: Thread status file exposing ``Mems_allowed_list``.

    Returns:
        Accessible NUMA nodes ordered by node ID.

    Raises:
        ValueError: If no online NUMA node has both permitted CPUs and memory.
    """
    if allowed_cpus is None:
        allowed_cpus = (
            frozenset(os.sched_getaffinity(0))
            if hasattr(os, "sched_getaffinity")
            else frozenset()
        )

    allowed_mems = None
    if status_path.is_file():
        for line in status_path.read_text(encoding="utf-8").splitlines():
            if line.startswith("Mems_allowed_list:"):
                allowed_mems = set(parse_cpu_or_node_list(line.split(":", 1)[1]))
                break

    online_path = sysfs_root / "online"
    if not online_path.is_file():
        return [NumaNodeInfo(node_id=0, cpus=allowed_cpus, mem_total_bytes=0)]

    discovered: list[NumaNodeInfo] = []
    for nid in parse_cpu_or_node_list(online_path.read_text(encoding="utf-8")):
        if allowed_mems is not None and nid not in allowed_mems:
            continue
        node_dir = sysfs_root / f"node{nid}"
        mem_total = _parse_node_meminfo(node_dir / "meminfo").get("MemTotal", 0)
        if mem_total <= 0:
            continue
        cpulist_path = node_dir / "cpulist"
        node_cpus = (
            frozenset(parse_cpu_or_node_list(cpulist_path.read_text(encoding="utf-8")))
            if cpulist_path.is_file()
            else frozenset()
        )
        usable_cpus = (
            node_cpus & allowed_cpus if (allowed_cpus and node_cpus) else node_cpus
        )
        if allowed_cpus and not usable_cpus:
            continue
        discovered.append(
            NumaNodeInfo(node_id=nid, cpus=usable_cpus, mem_total_bytes=mem_total)
        )

    if not discovered:
        raise ValueError("No online NUMA node has both permitted CPUs and memory")
    return discovered


def _split_even(
    total_bytes: int, nodes: Sequence[NumaNodeInfo], align_bytes: int
) -> list[ShardPlan]:
    # Distribute remainder blocks one-per-node across the leading nodes so
    # planned shard sizes sum to total_bytes without exceeding 1 block skew.
    base_blocks, remainder = divmod(total_bytes // align_bytes, len(nodes))
    return [
        ShardPlan(
            node_id=node.node_id,
            size_bytes=(base_blocks + int(idx < remainder)) * align_bytes,
            cpus=node.cpus,
        )
        for idx, node in enumerate(nodes)
        if base_blocks + int(idx < remainder) > 0
    ]


def plan_numa_shards(
    total_bytes: int,
    align_bytes: int,
    nodes: Sequence[NumaNodeInfo],
    memfree_by_node: Mapping[int, int] | None = None,
) -> list[ShardPlan]:
    """Equalize planned post-allocation ``MemFree`` across accessible NUMA nodes.

    Args:
        total_bytes: Total L1 pool size in bytes.
        align_bytes: Power-of-two byte alignment; shard quotas are planned in
            blocks of ``max(align_bytes, 65536)`` bytes.
        nodes: Candidate NUMA nodes accessible to the process.
        memfree_by_node: Current per-node ``MemFree`` in bytes, if available.

    Returns:
        Non-empty list of aligned per-node shard plans.

    Raises:
        ValueError: If ``nodes`` is empty or ``total_bytes`` is not positive.
    """
    if not nodes:
        raise ValueError("Cannot plan NUMA shards with an empty node list")
    effective_align = max(align_bytes, _MIN_SHARD_BLOCK_BYTES)
    aligned_total = align_up(total_bytes, effective_align)
    if aligned_total <= 0:
        raise ValueError(f"total_bytes must be positive, got {total_bytes}")
    if len(nodes) == 1:
        return [ShardPlan(nodes[0].node_id, aligned_total, nodes[0].cpus)]
    if not memfree_by_node:
        return _split_even(aligned_total, nodes, effective_align)

    need_blocks = aligned_total // effective_align
    avail_blocks = {
        n.node_id: max(0, int(memfree_by_node.get(n.node_id, 0))) // effective_align
        for n in nodes
    }
    if sum(avail_blocks.values()) < need_blocks:
        logger.warning(
            "Total NUMA raw MemFree (%.2f GiB) is below requested L1 size "
            "(%.2f GiB); attempting even split across %d accessible nodes.",
            (sum(avail_blocks.values()) * effective_align) / (1 << 30),
            aligned_total / (1 << 30),
            len(nodes),
        )
        return _split_even(aligned_total, nodes, effective_align)

    active = list(nodes)
    while True:
        surplus = sum(avail_blocks[n.node_id] for n in active) - need_blocks
        floor_level, rem_surplus = divmod(surplus, len(active))
        next_active = [n for n in active if avail_blocks[n.node_id] > floor_level]
        if len(next_active) == len(active):
            break
        active = next_active

    split_idx = len(active) - rem_surplus
    return [
        ShardPlan(node.node_id, alloc_blocks * effective_align, node.cpus)
        for idx, node in enumerate(active)
        if (
            alloc_blocks := avail_blocks[node.node_id]
            - (floor_level + int(idx >= split_idx))
        )
        > 0
    ]
