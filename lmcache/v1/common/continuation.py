# SPDX-License-Identifier: Apache-2.0
"""Verify a complete engine-defined continuation independently of placement."""

# Standard
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor, wait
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


# (request tokens, total batch tokens) for each executed prefill step.
Prefill = tuple[tuple[int, int], ...]


def _validate_prefill(steps: Prefill, tokens: int) -> None:
    """Cover the hit through the step that produced its last token."""
    if not isinstance(steps, tuple) or not steps:
        raise ValueError("Missing prefill history")
    covered = 0
    for step in steps:
        if not isinstance(step, tuple) or len(step) != 2:
            raise ValueError("Invalid prefill step")
        count, batch = step
        if (
            type(count) is not int
            or type(batch) is not int
            or not 0 < count <= batch < 2**63
            or covered >= tokens
        ):
            raise ValueError("Invalid prefill shape or extra step")
        covered += count
    if covered < tokens:
        raise ValueError("Incomplete prefill history")


@dataclass(frozen=True)
class Boundary:
    """Trusted producer identity and complete required inventory at a hit."""

    namespace: str
    execution: str
    prefix: str
    tokens: int
    generation: str
    components: tuple[Component, ...]
    prefill: Prefill = ()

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
        if self.prefill != ():
            _validate_prefill(self.prefill, self.tokens)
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
    return _digest(value)


def _digest(value: bytes | memoryview) -> tuple[int, str]:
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
        manifest = asdict(self)
        if not self.boundary.prefill:
            # Preserve keys for manifests captured without a schedule.
            del manifest["boundary"]["prefill"]
        return hashlib.sha256(
            json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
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
        local = {} if resident is None else dict(resident)
        if any(type(v) is not bytes for v in local.values()):
            raise RestoreMiss("Expected immutable resident state")
        missing = self.restore_missing(
            expected,
            fetched,
            pinned={p: memoryview(v) for p, v in local.items()},
            workers=workers,
        )
        return {p: local[p] if p in local else missing[p] for p in expected.components}

    def restore_missing(
        self,
        expected: Boundary,
        fetched: Mapping[bytes, bytes],
        *,
        pinned: Mapping[Component, memoryview],
        workers: ThreadPoolExecutor | None = None,
    ) -> dict[Component, bytes]:
        """Check the entire boundary and return only the shards to install.

        The engine must hold the resident blocks stable until installation
        completes. It must finish copying any device snapshots before entry
        and prevent writes to the snapshots until this call returns. A
        read-only view alone cannot enforce either lifetime. Use restore()
        with immutable copies if exclusive ownership is unavailable.

        No borrowed buffer escapes in the result. Wait for every submitted
        read before releasing the caller, even on a miss or pool failure.
        As with restore(), invoke this from outside the worker pool.
        """
        parts = expected.components
        if self.boundary != expected or len(self.fingerprints) != len(parts):
            raise RestoreMiss("Unexpected checkpoint identity")
        local = dict(pinned)
        if local.keys() - set(parts):
            raise RestoreMiss("Unexpected resident shard")
        result: dict[Component, bytes] = {}
        inputs: list[bytes | memoryview] = []
        for part in parts:
            key = self.key(part)
            if part in local:
                if key in fetched:
                    raise RestoreMiss("Ambiguous continuation shard")
                view = local[part]
                try:
                    if (
                        not isinstance(view, memoryview)
                        or not view.readonly
                        or not view.nbytes
                    ):
                        raise TypeError
                    inputs.append(view.cast("B"))
                except (TypeError, ValueError) as exc:
                    raise RestoreMiss("Invalid pinned snapshot") from exc
                continue
            value = fetched.get(key)
            if value is None:
                raise RestoreMiss(f"Missing shard {part.group} rank {part.rank}")
            if type(value) is not bytes or not value:
                raise RestoreMiss("Expected nonempty immutable state")
            result[part] = value
            inputs.append(value)

        if workers is None:
            checks = list(map(_digest, inputs))
        else:
            pending = []
            try:
                for buf in inputs:
                    pending.append(workers.submit(_digest, buf))
            finally:
                wait(pending)
            checks = [job.result() for job in pending]
        for part, actual, wanted in zip(parts, checks, self.fingerprints, strict=True):
            if actual != wanted:
                raise RestoreMiss(f"Corrupt shard {part.group} rank {part.rank}")
        return result
