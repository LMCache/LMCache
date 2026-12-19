# SPDX-License-Identifier: Apache-2.0
"""Raw-block POSIX/io_uring benchmark with checksummed round trips.

Run from the repository root:

    python benchmarks/microbenchmark/raw_block_io_benchmark.py \
        --path /tmp/lmcache-raw-block.bin \
        --backend posix --objects 64 --rounds 3 --json

The POSIX backend measures ``pwrite_from_buffer`` / ``pread_into`` per object.
The io_uring backend measures ``batched_write`` / ``batched_read`` per batch;
``--batch-size`` controls the batch size and ``--queue-depth`` configures the
ring. Both backends verify every byte read back.
"""

# Standard
from pathlib import Path
import argparse
import json
import statistics
import sys
import time

# Third Party
from lmcache_rust_raw_block_io import RawBlockDevice

_ALIGNMENT = 4096


def _p99(samples: list[int]) -> int:
    if not samples:
        return 0
    ordered = sorted(samples)
    return ordered[min(len(ordered) - 1, int(len(ordered) * 0.99))]


def _prepare_file(path: Path, total_bytes: int) -> None:
    """Create or resize a regular file; never truncate a block/char device."""
    if path.exists() and not path.is_file():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        handle.truncate(total_bytes)


def _payload(round_index: int, index: int, offset: int, block_bytes: int) -> bytes:
    header = f"{round_index}:{index}:{offset}".encode()[:32].ljust(32, b"\0")
    fill = bytes([((index * 31 + round_index) % 251) + 1])
    return header + fill * (block_bytes - len(header))


def _run_posix(
    device: RawBlockDevice, args: argparse.Namespace
) -> tuple[list[int], list[int], int]:
    write_samples: list[int] = []
    read_samples: list[int] = []
    verified = 0
    for round_index in range(args.warmup + args.rounds):
        measured = round_index >= args.warmup
        for index in range(args.objects):
            offset = (index + 1) * args.block_bytes
            payload = _payload(round_index, index, offset, args.block_bytes)
            start = time.perf_counter_ns()
            device.pwrite_from_buffer(
                offset, payload, args.block_bytes, args.block_bytes
            )
            write_done = time.perf_counter_ns()
            if measured:
                write_samples.append(write_done - start)
            out = bytearray(args.block_bytes)
            start = time.perf_counter_ns()
            device.pread_into(offset, out, args.block_bytes, args.block_bytes)
            read_done = time.perf_counter_ns()
            if measured:
                read_samples.append(read_done - start)
            if bytes(out) != payload:
                raise RuntimeError(f"checksum mismatch at offset {offset}")
            if measured:
                verified += 1
    return write_samples, read_samples, verified


def _run_uring(
    device: RawBlockDevice, args: argparse.Namespace
) -> tuple[list[int], list[int], int]:
    write_samples: list[int] = []
    read_samples: list[int] = []
    verified = 0
    for round_index in range(args.warmup + args.rounds):
        measured = round_index >= args.warmup
        for batch_start in range(0, args.objects, args.batch_size):
            batch_end = min(batch_start + args.batch_size, args.objects)
            indexes = range(batch_start, batch_end)
            offsets = [(index + 1) * args.block_bytes for index in indexes]
            payloads = [
                _payload(
                    round_index, index, (index + 1) * args.block_bytes, args.block_bytes
                )
                for index in indexes
            ]
            lengths = [args.block_bytes] * len(offsets)

            start = time.perf_counter_ns()
            batch_id = device.batched_write(offsets, payloads, lengths)
            ok, errors = device.wait_iouring(batch_id)
            write_done = time.perf_counter_ns()
            if measured:
                write_samples.append(write_done - start)
            if errors or not all(ok):
                raise RuntimeError(f"io_uring write failed: {errors}")

            outputs = [bytearray(args.block_bytes) for _ in offsets]
            start = time.perf_counter_ns()
            batch_id = device.batched_read(offsets, outputs, lengths)
            ok, errors = device.wait_iouring(batch_id)
            read_done = time.perf_counter_ns()
            if measured:
                read_samples.append(read_done - start)
            if errors or not all(ok):
                raise RuntimeError(f"io_uring read failed: {errors}")
            for payload, out in zip(payloads, outputs, strict=True):
                if bytes(out) != payload:
                    raise RuntimeError("checksum mismatch in io_uring batch")
            if measured:
                verified += len(offsets)
    return write_samples, read_samples, verified


def run(args: argparse.Namespace) -> dict[str, object]:
    if args.block_bytes <= 0 or args.block_bytes % _ALIGNMENT:
        raise ValueError("--block-bytes must be a positive multiple of 4096")
    if args.objects <= 0 or args.rounds <= 0 or args.batch_size <= 0 or args.warmup < 0:
        raise ValueError(
            "--objects, --rounds, --batch-size must be positive; "
            "--warmup must be non-negative"
        )

    total_bytes = args.block_bytes * (args.objects + 1)
    path = Path(args.path)
    _prepare_file(path, total_bytes)

    device = RawBlockDevice(
        args.path,
        writable=True,
        use_odirect=args.odirect,
        alignment=_ALIGNMENT,
        io_engine=args.backend,
        iouring_queue_depth=args.queue_depth,
    )
    try:
        if device.size_bytes() < total_bytes:
            raise RuntimeError(
                f"device is too small: {device.size_bytes()} < {total_bytes} bytes"
            )
        if args.backend == "io_uring":
            write_samples, read_samples, verified = _run_uring(device, args)
            unit = "batch"
        else:
            write_samples, read_samples, verified = _run_posix(device, args)
            unit = "operation"
    finally:
        device.close()

    write_seconds = sum(write_samples) / 1e9
    read_seconds = sum(read_samples) / 1e9
    bytes_moved = verified * args.block_bytes
    return {
        "backend": args.backend,
        "path": args.path,
        "block_bytes": args.block_bytes,
        "objects": args.objects,
        "warmup_rounds": args.warmup,
        "rounds": args.rounds,
        "batch_size": args.batch_size if args.backend == "io_uring" else 1,
        "queue_depth": args.queue_depth,
        "odirect": args.odirect,
        "measurement_unit": unit,
        "verified_round_trips": verified,
        "write_p50_ns": int(statistics.median(write_samples)),
        "write_p99_ns": _p99(write_samples),
        "read_p50_ns": int(statistics.median(read_samples)),
        "read_p99_ns": _p99(read_samples),
        "write_mib_s": round(bytes_moved / write_seconds / (1024**2), 2),
        "read_mib_s": round(bytes_moved / read_seconds / (1024**2), 2),
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", required=True, help="regular file or block device")
    parser.add_argument("--backend", choices=("posix", "io_uring"), default="posix")
    parser.add_argument("--block-bytes", type=int, default=64 * 1024)
    parser.add_argument("--objects", type=int, default=64)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--queue-depth", type=int, default=64)
    parser.add_argument("--odirect", action="store_true")
    parser.add_argument("--json", action="store_true")
    return parser


def main() -> int:
    args = _parser().parse_args()
    try:
        result = run(args)
    except Exception as exc:  # noqa: BLE001 - CLI should print a clean error
        print(f"raw-block benchmark failed: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        for key, value in result.items():
            print(f"{key}: {value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
