# SPDX-License-Identifier: Apache-2.0
"""Shared system topology types and per-pool placement."""

# Standard
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

THREAD_STATUS = Path("/proc/thread-self/status")
PCI_DEVICES = Path("/sys/bus/pci/devices")
SYSTEM = Path("/sys/devices/system")
NumaSizes = Literal["auto"] | dict[int, int]
PIN_CHUNK_BYTES = 1 << 26


def _parse_list(value: str) -> set[int]:
    """Parse a Linux CPU or node list, allowing memory-only nodes."""
    result: set[int] = set()
    if value.strip():
        for item in value.strip().split(","):
            low, sep, high = item.partition("-")
            start = int(low)
            end = int(high) if sep else start
            if start < 0 or end < start:
                raise ValueError(f"Invalid Linux range {item}")
            result.update(range(start, end + 1))
    return result


def _allowed_nodes() -> set[int]:
    # Use the allocating thread's cpuset even when the server has no workers.
    for line in THREAD_STATUS.read_text().splitlines():
        if line.startswith("Mems_allowed_list:"):
            return _parse_list(line.split(":", 1)[1])
    raise RuntimeError("Missing Mems_allowed_list in thread status")


@dataclass
class NUMAMapping:
    """Map a GPU index to its NUMA node."""

    gpu_to_numa_mapping: dict[int, int]


def _node_file(node: int, name: str) -> str:
    return (SYSTEM / "node" / f"node{node}" / name).read_text()


def _cpu_node(affinity: str, online: list[int]) -> int:
    try:
        cpus = _parse_list(affinity)
        matches = [
            n for n in online if cpus and cpus <= _parse_list(_node_file(n, "cpulist"))
        ]
    except (OSError, ValueError) as exc:
        raise RuntimeError("Invalid CPU affinity. Set explicit numa_sizes_gb.") from exc
    if len(matches) != 1:
        raise RuntimeError("Ambiguous CPU affinity. Set explicit numa_sizes_gb.")
    return matches[0]


def _socket(node: int) -> int | None:
    cpus = _parse_list(_node_file(node, "cpulist"))
    if not cpus:
        return None
    cpu = SYSTEM / "cpu" / f"cpu{min(cpus)}"
    package = int((cpu / "topology" / "physical_package_id").read_text())
    return package if package >= 0 else None


def _budget(node: int, chunk: int) -> int:
    """Budget whole chunks from MemFree, withholding 5% of RAM up to 8 GiB."""
    memory = {}
    for line in _node_file(node, "meminfo").splitlines():
        fields = line.split()
        if (
            len(fields) == 5
            and fields[2] in ("MemTotal:", "MemFree:")
            and fields[4] == "kB"
        ):
            memory[fields[2]] = int(fields[3]) * 1024
    if len(memory) != 2 or not 0 <= memory["MemFree:"] <= memory["MemTotal:"]:
        raise ValueError(f"Invalid node {node} meminfo. Set explicit numa_sizes_gb.")
    reserve = min((memory["MemTotal:"] + 19) // 20, 8 << 30)
    return max(0, memory["MemFree:"] - reserve) // chunk


def _split(chunks: int, weights: dict[int, int]) -> dict[int, int]:
    """Allocate whole chunks by weight, breaking remainder ties by node ID."""
    count = sum(weights.values())
    shares = {}
    remainders = {}
    for node in sorted(weights):
        shares[node], remainders[node] = divmod(chunks * weights[node], count)
    extra = chunks - sum(shares.values())
    for node in sorted(shares, key=lambda n: -remainders[n])[:extra]:
        shares[node] += 1
    return shares


def _place(
    shares: dict[int, int], budgets: dict[int, int], online: list[int]
) -> dict[int, int]:
    """Protect feasible shares before lending any capacity to another node."""
    if sum(budgets.values()) < sum(shares.values()):
        raise ValueError("Insufficient allowed MemFree after NUMA reserves")
    spare = {n: max(0, cap - shares.get(n, 0)) for n, cap in budgets.items()}
    debt = {n: size - budgets[n] for n, size in shares.items() if size > budgets[n]}
    if debt:
        # A distance row includes all online nodes, even outside this cpuset.
        sockets = {n: _socket(n) for n in budgets if n in debt or spare[n]}
        routes: dict[tuple[bool, int, int], list[int]] = defaultdict(list)
        for src in debt:
            row = [int(x) for x in _node_file(src, "distance").split()]
            if len(row) != len(online) or min(row) <= 0:
                raise ValueError(
                    f"Invalid node {src} distances. Set explicit numa_sizes_gb."
                )
            for dst, distance in zip(online, row, strict=True):
                if spare.get(dst):
                    remote = sockets[src] is None or sockets[src] != sockets[dst]
                    routes[remote, distance, src].append(dst)
        # Finish every socket's local requests before considering remote ones.
        for (_, _, src), peers in sorted(routes.items()):
            # Split only this shortfall, never re-level the entire pool.
            available = {n: spare[n] for n in peers if spare[n]}
            take = min(debt[src], sum(available.values()))
            if take:
                for n, amount in _split(take, available).items():
                    spare[n] -= amount
                debt[src] -= take
    return {n: cap - spare[n] for n, cap in budgets.items() if cap != spare[n]}


def resolve_numa_sizes(
    sizes: NumaSizes,
    total: int,
    chunk: int,
    device_count: Callable[[], int],
    pci_bus_id: Callable[[int], str | None],
    cpu_affinity: Callable[[int], str] | None = None,
    *,
    uniform_affinity: bool = False,
) -> dict[int, int]:
    """Resolve placement for a single lazy pool before allocating its pages.

    Args:
        sizes: Exact byte quotas keyed by node or "auto" for device weighting.
        total: Pool size in bytes, rounded to whole registration chunks.
        chunk: Registration granularity in bytes.
        device_count: Number of visible accelerators.
        pci_bus_id: PCI domain, bus, device and function for a visible ordinal.
        cpu_affinity: Optional CPU list lookup for unknown PCI locality.
        uniform_affinity: All devices have equal affinity to all host nodes.

    Returns:
        Sorted, nonzero quotas on allowed nodes, in bytes.

    Raises:
        ValueError: Invalid quotas or insufficient allowed memory capacity.
        RuntimeError: PCI locality cannot be determined.
        OSError: Kernel topology information cannot be read.
    """
    allowed = _allowed_nodes()
    if sizes != "auto":
        if (
            not sizes
            or any(
                type(node) is not int
                or node not in allowed
                or type(size) is not int
                or size <= 0
                or size % chunk
                for node, size in sizes.items()
            )
            or sum(sizes.values()) != total
        ):
            raise ValueError(
                "Expected exact positive chunk quotas on allowed NUMA nodes"
            )
        return dict(sorted(sizes.items()))

    if total <= 0 or total % chunk:
        raise ValueError("Expected a positive whole number of registration chunks")
    online = sorted(_parse_list((SYSTEM / "node" / "online").read_text()))
    allowed.intersection_update(online)
    devices = device_count()
    if not devices or not allowed:
        raise ValueError("No visible device on an allowed NUMA node")
    if uniform_affinity:
        weights = Counter(allowed)
    else:
        weights = _device_weights(devices, allowed, online, pci_bus_id, cpu_affinity)
    shares = _split(total // chunk, weights)
    budgets = {n: _budget(n, chunk) for n in sorted(allowed)}
    placed = _place(shares, budgets, online)
    return {node: units * chunk for node, units in placed.items()}


def _device_weights(
    devices: int,
    allowed: set[int],
    online: list[int],
    pci_bus_id: Callable[[int], str | None],
    cpu_affinity: Callable[[int], str] | None,
) -> Counter[int]:
    """Count visible devices on allowed nodes only when locality is meaningful."""
    mapping = NUMAMapping({})
    for device in range(devices):
        bus = pci_bus_id(device)
        if not bus:
            raise RuntimeError(
                f"No PCI address for device {device}. Set explicit numa_sizes_gb."
            )
        try:
            node = int((PCI_DEVICES / bus.lower() / "numa_node").read_text())
        except (OSError, ValueError) as exc:
            raise RuntimeError(
                f"Cannot read PCI NUMA node for {bus}. Set explicit numa_sizes_gb."
            ) from exc
        if node == -1 and cpu_affinity is not None:
            node = _cpu_node(cpu_affinity(device), online)
        if node not in online:
            raise RuntimeError(
                f"Unknown PCI NUMA node for {bus}. Set explicit numa_sizes_gb."
            )
        if node in allowed:
            mapping.gpu_to_numa_mapping[device] = node

    if not mapping.gpu_to_numa_mapping:
        raise ValueError("No visible device on an allowed NUMA node")
    return Counter(mapping.gpu_to_numa_mapping.values())
