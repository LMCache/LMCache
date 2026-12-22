# SPDX-License-Identifier: Apache-2.0
"""Verify a complete engine-defined continuation independently of placement."""

# Standard
from collections.abc import Mapping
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
        self, expected: Boundary, fetched: Mapping[bytes, bytes]
    ) -> dict[Component, bytes]:
        """Check fetched bytes against the expected boundary or raise RestoreMiss."""
        if self.boundary != expected or len(self.fingerprints) != len(
            expected.components
        ):
            raise RestoreMiss("Unexpected checkpoint identity")
        result = {}
        for part, fingerprint in zip(
            expected.components, self.fingerprints, strict=True
        ):
            value = fetched.get(self.key(part))
            if value is None or _fingerprint(value) != fingerprint:
                raise RestoreMiss(
                    f"Missing or corrupt shard {part.group} rank {part.rank}"
                )
            result[part] = value
        return result
