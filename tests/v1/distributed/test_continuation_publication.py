# SPDX-License-Identifier: Apache-2.0
"""Exercise real interprocess publication with a local transactional index."""

# Standard
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
import hashlib
import multiprocessing
import os
import sqlite3
import uuid

# Third Party
import pytest

# First Party
from lmcache.v1.distributed.continuation import (
    Boundary,
    Checkpoint,
    Component,
    RestoreMiss,
)


def _generation(name):
    parts = tuple(
        Component(kind, rank, start, 64, "fp16")
        for rank in range(2)
        for kind, start in (("full", 0), ("window", 48))
    )
    boundary = Boundary("ns", "exec", "prompt", 64, name, parts)
    data = {p: (name + p.group + str(p.rank)).encode() * 1024 for p in parts}
    return Checkpoint.capture(boundary, data, provenance="exact"), data


def _worker(path, ticket, rank, name, mode, pipe):
    cp, data = _generation(name)
    local = {p: buf for p, buf in data.items() if p.rank == rank}
    try:
        with _stage(path, ticket, cp, rank, local) as complete:
            if mode == "crash":
                assert complete
                pipe.send("prepared")
                assert pipe.recv() == "exit"
                os._exit(23)
        pipe.send(complete)
    except RestoreMiss:
        pipe.send("stale")


@contextmanager
def _process(*args):
    ctx = multiprocessing.get_context("spawn")
    parent, child = ctx.Pipe()
    proc = ctx.Process(target=_worker, args=(*args, child))
    proc.start()
    child.close()
    try:
        yield parent, proc
    finally:
        parent.close()
        proc.join(20)
        if proc.is_alive():
            proc.kill()
            proc.join()
            pytest.fail("publication worker stalled")
        proc.close()


def test_rank_crash_and_retry(tmp_path):
    path = tmp_path / "slot"
    first, old = _generation("first")
    second, new = _generation("second")
    a = _begin(path, first, None, None)
    for rank in (0, 1):
        with _process(path, a, rank, "first", "commit") as (pipe, _):
            assert pipe.poll(30) and pipe.recv() is bool(rank)
        if rank == 0:
            with pytest.raises(RestoreMiss):
                _read(path, first)
    b = _begin(path, second, a, None)
    with _process(path, b, 0, "second", "commit") as (pipe, _):
        assert pipe.poll(30) and pipe.recv() is False
    with _process(path, b, 1, "second", "crash") as (pipe, proc):
        assert pipe.poll(30) and pipe.recv() == "prepared"
        assert _read(path, first) == old
        with pytest.raises(RestoreMiss):
            _read(path, second)
        pipe.send("exit")
        proc.join(15)
        assert proc.exitcode == 23
    assert _read(path, first) == old
    c = _begin(path, second, a, b)
    with _process(path, b, 1, "second", "commit") as (pipe, _):
        assert pipe.poll(30) and pipe.recv() == "stale"
    with (
        _process(path, c, 0, "second", "commit") as (r0, _),
        _process(path, c, 1, "second", "commit") as (r1, _),
    ):
        assert r0.poll(30) and r1.poll(30)
        assert sorted([r0.recv(), r1.recv()]) == [False, True]
    assert _read(path, second) == new
    with pytest.raises(RestoreMiss):
        _read(path, first)


@contextmanager
def _transaction(path: Path, *, write: bool) -> Iterator[sqlite3.Connection]:
    db = sqlite3.connect(path, isolation_level=None)
    try:
        with db:
            db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            yield db
    finally:
        db.close()


def _begin(path: Path, cp: Checkpoint, head: str | None, pending: str | None) -> str:
    """Compare both tickets, discard superseded staging and issue a fresh ticket."""
    with _transaction(path, write=True) as db:
        db.execute(
            "CREATE TABLE IF NOT EXISTS slot "
            "(id INTEGER PRIMARY KEY, head, pending, manifest)"
        )
        db.execute(
            "CREATE TABLE IF NOT EXISTS shards "
            "(ticket, key, data, PRIMARY KEY(ticket,key))"
        )
        db.execute("INSERT OR IGNORE INTO slot VALUES(1,NULL,NULL,NULL)")
        ticket = uuid.uuid4().hex
        updated = db.execute(
            "UPDATE slot SET pending=?,manifest=? WHERE head IS ? AND pending IS ?",
            (ticket, cp.key(cp.boundary.components[0]), head, pending),
        )
        if updated.rowcount != 1:
            raise RestoreMiss("Slot changed")
        db.execute("DELETE FROM shards WHERE ticket=?", (pending,))
        return ticket


@contextmanager
def _stage(
    path: Path, ticket: str, cp: Checkpoint, rank: int, data: dict[Component, bytes]
) -> Iterator[bool]:
    """Stage one exact rank and yield completeness immediately before commit."""
    parts = cp.boundary.components
    expected = {p for p in parts if p.rank == rank}
    if not expected or data.keys() != expected:
        raise RestoreMiss("Wrong rank inventory")
    for part, digest in zip(parts, cp.fingerprints, strict=True):
        if (
            part in expected
            and (len(data[part]), hashlib.sha256(data[part]).hexdigest()) != digest
        ):
            raise RestoreMiss("Invalid contribution")
    with _transaction(path, write=True) as db:
        current = db.execute("SELECT pending,manifest FROM slot").fetchone()
        if current != (ticket, cp.key(parts[0])):
            raise RestoreMiss("Stale writer")
        try:
            db.executemany(
                "INSERT INTO shards VALUES (?,?,?)",
                [(ticket, cp.key(p), buf) for p, buf in data.items()],
            )
        except sqlite3.IntegrityError as exc:
            raise RestoreMiss("Duplicate writer") from exc
        (count,) = db.execute(
            "SELECT count(*) FROM shards WHERE ticket=?", (ticket,)
        ).fetchone()
        if count == len(parts):
            db.execute("UPDATE slot SET head=pending,pending=NULL,manifest=NULL")
            db.execute("DELETE FROM shards WHERE ticket<>?", (ticket,))
        yield count == len(parts)


def _read(path: Path, cp: Checkpoint) -> dict[Component, bytes]:
    """Read and verify one authoritative generation from a consistent snapshot."""
    with _transaction(path, write=False) as db:
        (head,) = db.execute("SELECT head FROM slot").fetchone()
        payload = dict(
            db.execute("SELECT key,data FROM shards WHERE ticket=?", (head,))
        )
    return cp.restore(cp.boundary, payload)


def test_wrong_or_duplicate_contribution(tmp_path):
    path = tmp_path / "slot"
    cp, data = _generation("test")
    ticket = _begin(path, cp, None, None)
    with pytest.raises(RestoreMiss):
        _begin(path, cp, None, None)
    rank = {p: buf for p, buf in data.items() if not p.rank}
    for wrong in (data, {}, dict.fromkeys(rank, b"wrong")):
        with pytest.raises(RestoreMiss), _stage(path, ticket, cp, 0, wrong):
            pytest.fail("invalid contribution")
    with _stage(path, ticket, cp, 0, rank) as complete:
        assert not complete
    with pytest.raises(RestoreMiss), _stage(path, ticket, cp, 0, rank):
        pytest.fail("duplicate contribution")
