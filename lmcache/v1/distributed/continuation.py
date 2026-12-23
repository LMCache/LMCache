# SPDX-License-Identifier: Apache-2.0
"""Verify a complete engine-defined continuation independently of placement."""

# Standard
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from functools import cached_property
import hashlib
import json


class RestoreMiss(ValueError):
    """Fall back to a verified earlier boundary or recompute."""


@dataclass(frozen=True)
class Component:
    """One named state shard with its absolute range and representation."""

    group: str
    rank: int
    start: int
    stop: int
    layout: str


@dataclass(frozen=True)
class Boundary:
    """Trusted producer identity and complete required inventory at a hit."""

    namespace: str
    execution: str
    prefix: str
    tokens: int
    generation: str
    components: tuple[Component, ...]

    def __post_init__(self) -> None:
        if (
            type(self.tokens) is not int
            or self.tokens <= 0
            or not all(
                isinstance(v, str) and v
                for v in (self.namespace, self.execution, self.prefix, self.generation)
            )
        ):
            raise ValueError("Incomplete execution identity")
        if not isinstance(self.components, tuple) or not self.components:
            raise ValueError("Expected immutable component inventory")
        seen = set()
        for part in self.components:
            if (
                not isinstance(part, Component)
                or not isinstance(part.group, str)
                or not part.group
                or not isinstance(part.layout, str)
                or not part.layout
                or any(type(x) is not int for x in (part.rank, part.start, part.stop))
                or part.rank < 0
                or not 0 <= part.start < part.stop <= self.tokens
                or (part.group, part.rank) in seen
            ):
                raise ValueError("Invalid or duplicate continuation shard")
            seen.add((part.group, part.rank))


def _fingerprint(value: bytes) -> tuple[int, str]:
    if type(value) is not bytes or not value:
        raise RestoreMiss("Expected nonempty immutable state")
    return len(value), hashlib.sha256(value).hexdigest()


@dataclass(frozen=True)
class Checkpoint:
    """Immutable manifest kept separately from untrusted storage tiers."""

    boundary: Boundary
    fingerprints: tuple[tuple[int, str], ...]

    @classmethod
    def capture(
        cls, boundary: Boundary, data: Mapping[Component, bytes], *, provenance: str
    ) -> "Checkpoint":
        """Fingerprint complete immutable producer data or raise RestoreMiss."""
        if provenance != "exact" or set(data) != set(boundary.components):
            raise RestoreMiss("Expected all shards from an exact parent")
        return cls(boundary, tuple(_fingerprint(data[p]) for p in boundary.components))

    @cached_property
    def _identity(self) -> bytes:
        return hashlib.sha256(
            json.dumps(asdict(self), sort_keys=True, separators=(",", ":")).encode()
        ).digest()

    def key(self, component: Component) -> bytes:
        """Return the storage key for a required component or raise ValueError."""
        index = self.boundary.components.index(component)
        return hashlib.sha256(
            b"continuation-v1" + self._identity + index.to_bytes(8, "big")
        ).digest()

    def restore(
        self,
        expected: Boundary,
        fetched: Mapping[bytes, bytes],
        *,
        resident: Mapping[Component, bytes] | None = None,
        workers: ThreadPoolExecutor | None = None,
    ) -> dict[Component, bytes]:
        """Verify the union of retained and fetched state before returning it.

        Args:
            expected: Independently derived execution boundary.
            fetched: Immutable snapshots indexed by storage key.
            resident: Immutable snapshots of shards still in the engine.
            workers: Optional caller-owned pool for parallel verification.
                Call from outside that pool so verification can make progress.

        Returns:
            All verified shards in producer order.

        Raises:
            RestoreMiss: Stale, incomplete, ambiguous or corrupt state.
        """
        parts = expected.components
        if self.boundary != expected or len(self.fingerprints) != len(parts):
            raise RestoreMiss("Unexpected checkpoint identity")
        local = {} if resident is None else dict(resident)
        if local.keys() - set(parts):
            raise RestoreMiss("Unexpected resident shard")
        result: dict[Component, bytes] = {}
        for part in parts:
            key = self.key(part)
            if part in local and key in fetched:
                raise RestoreMiss("Ambiguous continuation shard")
            value = local[part] if part in local else fetched.get(key)
            if value is None:
                raise RestoreMiss(f"Missing shard {part.group} rank {part.rank}")
            result[part] = value

        # Hash the same immutable objects we return. A caller may release
        # or repopulate its storage mapping while these checks run.
        checks = (
            map(_fingerprint, result.values())
            if workers is None
            else workers.map(_fingerprint, result.values())
        )
        for part, actual, wanted in zip(parts, checks, self.fingerprints, strict=True):
            if actual != wanted:
                raise RestoreMiss(f"Corrupt shard {part.group} rank {part.rank}")
        return result
