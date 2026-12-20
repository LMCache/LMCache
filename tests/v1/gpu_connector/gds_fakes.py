# SPDX-License-Identifier: Apache-2.0
"""Fake GDS backend, slab and streams for tests without a GPU storage library."""

# Standard
from types import SimpleNamespace
from typing import Any
import ctypes
import os

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.gpu_connector import gds_context
from lmcache.v1.gpu_connector.gds_backends.base import GDSBackend, GDSHandle, Submission


class FakeSlab:
    """Bytes of a slab file; I/O completes as soon as it is submitted."""

    def __init__(self, size: int) -> None:
        self.data = bytearray(size)
        # A read or write moves this many bytes less; short_at limits that
        # to transfers at those slab offsets.
        self.short_by = 0
        self.short_at: set[int] = set()
        self.submitted: list[tuple[str, int, int, int, int]] = []

    def io(
        self, kind: str, buf_base: int, size: int, file_offset: int, buf_offset: int
    ) -> Submission:
        self.submitted.append((kind, buf_base, size, file_offset, buf_offset))
        sub = Submission(size, file_offset, buf_offset)
        short = not self.short_at or file_offset in self.short_at
        done = max(0, size - self.short_by) if short else size
        address = buf_base + buf_offset
        view = (ctypes.c_char * len(self.data)).from_buffer(self.data)
        if kind == "read":
            ctypes.memmove(address, ctypes.addressof(view) + file_offset, done)
        else:
            ctypes.memmove(ctypes.addressof(view) + file_offset, address, done)
        sub.result.value = done
        return sub


class FakeHandle(GDSHandle):
    def __init__(self, slab: FakeSlab) -> None:
        super().__init__("fake://slab")
        self._slab = slab

    def read_async(self, buf_base, size, file_offset, buf_offset, raw_stream):
        return self._slab.io("read", buf_base, size, file_offset, buf_offset)

    def write_async(self, buf_base, size, file_offset, buf_offset, raw_stream):
        return self._slab.io("write", buf_base, size, file_offset, buf_offset)

    def close(self) -> None:
        pass


class FakeBackend(GDSBackend):
    """A backend that can register aligned streams, like cuFile."""

    name = "fake"

    def __init__(self, aligned: bool = True) -> None:
        super().__init__()
        self.aligned = aligned
        self.slab = FakeSlab(1 << 26)
        self.calls: list[tuple[str, int]] = []
        # Registering one of these stream handles as aligned fails.
        self.failing_aligned: set[int] = set()

    def supports_aligned_streams(self) -> bool:
        return self.aligned

    def open_slab(self, location: str, size: int, direct_io: bool) -> GDSHandle:
        return FakeHandle(self.slab)

    def register_buffer(self, buf: torch.Tensor) -> None:
        self.calls.append(("buffer", buf.data_ptr()))

    def deregister_buffer(self, buf: torch.Tensor) -> None:
        self.calls.append(("deregister_buffer", buf.data_ptr()))

    def register_stream(self, raw_stream: int) -> None:
        self.calls.append(("stream", raw_stream))

    def register_aligned_stream(self, raw_stream: int) -> None:
        if raw_stream in self.failing_aligned:
            raise RuntimeError("stream registration failed")
        self.calls.append(("aligned_stream", raw_stream))

    def deregister_stream(self, raw_stream: int) -> None:
        self.calls.append(("deregister_stream", raw_stream))


class FileSlabHandle(GDSHandle):
    """A slab file read with plain file I/O into the registered buffer."""

    def __init__(self, path: str) -> None:
        super().__init__(path)
        self._fd = os.open(path, os.O_RDWR)

    def read_async(self, buf_base, size, file_offset, buf_offset, raw_stream):
        sub = Submission(size, file_offset, buf_offset)
        data = os.pread(self._fd, size, file_offset)
        ctypes.memmove(buf_base + buf_offset, data, len(data))
        sub.result.value = len(data)
        return sub

    def write_async(self, buf_base, size, file_offset, buf_offset, raw_stream):
        raise AssertionError("nothing writes this slab from a device buffer")

    def close(self) -> None:
        os.close(self._fd)


class FileSlabBackend(FakeBackend):
    """A fake backend whose slab is a real file, as cuFile's is."""

    def open_slab(self, location: str, size: int, direct_io: bool) -> GDSHandle:
        path = os.path.join(location, "slab.bin")
        with open(path, "wb") as slab:
            slab.truncate(size)
        return FileSlabHandle(path)


class Streams:
    """Fake platform streams: a current-stream stack and failing syncs."""

    def __init__(self) -> None:
        self.current: Any = SimpleNamespace(handle=1)
        self.failing: set[int] = set()
        self.synced: list[int] = []

    def synchronize(self, device: object, stream: SimpleNamespace) -> None:
        if stream.handle in self.failing:
            raise RuntimeError("synchronize failed")
        self.synced.append(stream.handle)


def use_fake_streams(monkeypatch: pytest.MonkeyPatch, fake: "Streams") -> None:
    """Route the platform stream functions to fake."""
    platform = gds_context.platform_stream
    monkeypatch.setattr(platform, "current_stream", lambda device: fake.current)
    monkeypatch.setattr(platform, "stream_handle", lambda device, s: s.handle)
    monkeypatch.setattr(platform, "synchronize_stream", fake.synchronize)
    monkeypatch.setattr(platform, "synchronize_device", lambda device: None)
