# SPDX-License-Identifier: Apache-2.0
"""A global hit must not mask a stale, partial or damaged continuation."""

# Standard
from dataclasses import replace

# Third Party
import pytest

# First Party
from lmcache.v1.distributed.continuation import (
    Boundary,
    Checkpoint,
    Component,
    RestoreMiss,
)


def test_resume_after_eviction() -> None:
    """Reassemble independent state across two ranks before use."""
    parts = tuple(
        Component(kind, rank, start, 64, "fp16")
        for rank in (0, 1)
        for kind, start in (("global", 0), ("local", 49), ("conv", 0), ("recurrent", 0))
    )
    boundary = Boundary("tenant", "revision", "prefix", 64, "generation", parts)
    data = {part: bytes([i + 1]) * 16 for i, part in enumerate(parts)}
    cp = Checkpoint.capture(boundary, data, provenance="exact")
    fetched = {cp.key(part): buf for part, buf in data.items()}
    assert cp.restore(boundary, fetched) == data
    for part in parts:
        key = cp.key(part)
        incomplete = fetched.copy()
        del incomplete[key]
        with pytest.raises(RestoreMiss):
            cp.restore(boundary, incomplete)
        with pytest.raises(RestoreMiss):
            cp.restore(boundary, {**fetched, key: b"z" * 16})
    for changed in (
        dict(generation="old"),
        dict(execution="edited"),
        dict(namespace="other"),
        dict(prefix="other"),
        dict(components=parts[:-1]),
    ):
        with pytest.raises(RestoreMiss):
            cp.restore(replace(boundary, **changed), fetched)


def test_checkpoint_requires_trusted_complete_producer() -> None:
    """A partial producer cannot define completeness from the bytes it found."""
    part = Component("buffer", 0, 0, 8, "u8")
    boundary = Boundary("n", "exec", "prefix", 8, "v1", (part,))
    for provenance, data in (
        ("approximate", {part: b"a"}),
        ("exact", {}),
        ("exact", {part: b""}),
    ):
        with pytest.raises(RestoreMiss):
            Checkpoint.capture(boundary, data, provenance=provenance)
    with pytest.raises(ValueError):
        replace(boundary, components=(part, part))
    with pytest.raises(ValueError):
        replace(boundary, tokens=7)
