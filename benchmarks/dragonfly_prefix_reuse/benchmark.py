# SPDX-License-Identifier: Apache-2.0
# Standard
from contextlib import closing
from pathlib import Path
import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
import os
import socket
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Third Party
import metrics
import workload

CHUNK_BYTES = 128 << 10
L2_TRIGGER = 1.0
L2_RATIO = 0.2
L1_SIZE_BYTES = 128 << 20
SEEDS = [0, 1, 2, 3, 4]
AUTHOR_SEEDS = [1, 2]
PRESSURES = ["low", "medium", "high"]
PRESSURE_RATIOS = {"low": 1.0, "medium": 0.75, "high": 0.55}
BACKENDS = ["dragonfly", "lmcache_lru"]
CALIBRATION_POINTS_MB = list(range(256, 513, 32)) + list(range(576, 897, 64))
DEFAULT_RATE = 40.0
DRAGONFLY_BIN = os.path.expanduser(os.environ.get("DRAGONFLY", "dragonfly-x86_64"))
MANAGED_DRAGONFLY_MAXMEMORY_MB = 2048


def free_port(host="127.0.0.1"):
    with socket.socket() as sock:
        sock.bind((host, 0))
        return sock.getsockname()[1]


def start_dragonfly(port, cache_mode, maxmemory_mb, directory):
    proc = subprocess.Popen(
        [
            DRAGONFLY_BIN,
            "--bind=127.0.0.1",
            "--admin_bind=127.0.0.1",
            f"--port={port}",
            f"--cache_mode={str(cache_mode).lower()}",
            f"--maxmemory={maxmemory_mb}mb",
            "--proactor_threads=1",
            "--version_check=false",
            "--keys_output_limit=1000000",
            "--dbfilename=",
            f"--dir={directory}",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return proc


def wait_ping(client, proc, timeout=20.0):
    # Third Party
    import redis

    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if proc.poll() is not None:
            raise RuntimeError(f"dragonfly exited early rc={proc.returncode}")
        try:
            if client.ping():
                info = client.info("server")
                if int(info["process_id"]) != proc.pid or client.dbsize():
                    raise RuntimeError("Unexpected process or nonempty database")
                if "2.2.1" not in info.get("dragonfly_version", ""):
                    raise RuntimeError("Expected Dragonfly 2.2.1")
                return
        except redis.ConnectionError:
            pass
        time.sleep(0.1)
    raise TimeoutError("dragonfly did not answer PING")


def stop_dragonfly(proc):
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=10)


def calibrate_point(maxmemory_mb, payload):
    # Third Party
    import redis

    port = free_port()
    with tempfile.TemporaryDirectory() as directory:
        proc = start_dragonfly(port, True, maxmemory_mb, directory)
        try:
            client = redis.Redis(host="127.0.0.1", port=port)
            wait_ping(client, proc)
            # Observe the first eviction, not an arbitrary short plateau.
            # Native wire names for ObjectKey(IntHash2Bytes(i), "m", 0).
            batch = 32
            for start in range(0, 24000, batch):
                pipe = client.pipeline(transaction=False)
                for i in range(start + 1, start + batch + 1):
                    pipe.set(f"m@00000000@0@{i:08x}", payload)
                if not all(pipe.execute()):
                    raise RuntimeError("a calibration write failed")
                sent = start + batch
                size = client.dbsize()
                if size < sent:
                    info = client.info()
                    if start == 0 or info["evicted_keys"] <= 0:
                        raise RuntimeError("invalid first eviction observation")
                    return {
                        "maxmemory_mb": maxmemory_mb,
                        "status": "ok",
                        "keys_sent": sent,
                        "dbsize": size,
                        "evicted_keys": info["evicted_keys"],
                        "effective_chunks": start,
                        "effective_capacity_bytes": start * CHUNK_BYTES,
                        "used_memory_bytes": info["used_memory"],
                    }
            raise RuntimeError("calibration failed to observe an eviction")
        finally:
            stop_dragonfly(proc)


def run_calibration(calibration_path):
    payload = bytes(CHUNK_BYTES)
    points = []
    for mb in CALIBRATION_POINTS_MB:
        try:
            point = calibrate_point(mb, payload)
        except Exception as exc:
            raise RuntimeError(f"calibration failed at {mb} MiB") from exc
        points.append(point)
        print(f"calibrated {mb}mb -> {point['effective_chunks']} chunks", flush=True)
    data = {
        "method": "last_intact_batch_v1",
        "chunk_bytes": CHUNK_BYTES,
        "points": points,
    }
    with open(calibration_path, "w") as f:
        json.dump(data, f, indent=2)
    return data


def load_calibration(calibration_path):
    if os.path.exists(calibration_path):
        with open(calibration_path) as f:
            data = json.load(f)
        if (
            data.get("method") != "last_intact_batch_v1"
            or data["chunk_bytes"] != CHUNK_BYTES
        ):
            raise ValueError("incompatible calibration, rerun --calibrate-only")
        return data
    return run_calibration(calibration_path)


def pick_maxmemory(calibration, target_chunks):
    ok_points = [p for p in calibration["points"] if p["status"] == "ok"]
    if not ok_points:
        raise RuntimeError("no successful calibration points")
    best = min(
        ok_points,
        key=lambda p: abs(p["effective_chunks"] - target_chunks),
    )
    return best


def wait_until(check, timeout=20.0):
    end = time.monotonic() + timeout
    while True:
        result = check()
        if result:
            return result
        if time.monotonic() > end:
            raise TimeoutError("wait_until timed out")
        time.sleep(0.001)


def run_one(backend, workload_name, seed, pressure, target_rate, calibration):
    # Third Party
    import redis
    import torch

    # First Party
    from lmcache.v1.distributed.api import (
        GroupedObjectKeys,
        MemoryLayoutDesc,
        ObjectKey,
        PrefetchTaskSpec,
    )
    from lmcache.v1.distributed.config import (
        EvictionConfig,
        L1ManagerConfig,
        L1MemoryManagerConfig,
        StorageManagerConfig,
    )
    from lmcache.v1.distributed.internal_api import L2AdapterListener
    from lmcache.v1.distributed.key_codec import encode_storage_key
    from lmcache.v1.distributed.l2_adapters.config import (
        parse_args_to_l2_adapters_config,
    )
    from lmcache.v1.distributed.storage_manager import StorageManager

    trace = workload.generate(workload_name, seed)
    working_set = workload.trace_stats(trace)["distinct_chunks"]
    target_chunks = int(working_set * PRESSURE_RATIOS[pressure])
    point = pick_maxmemory(calibration, target_chunks)
    effective_bytes = point["effective_capacity_bytes"]
    if len(
        {
            pick_maxmemory(calibration, int(working_set * ratio))["maxmemory_mb"]
            for ratio in PRESSURE_RATIOS.values()
        }
    ) != len(PRESSURES):
        raise RuntimeError("pressure levels alias, recalibrate with more points")

    if backend == "dragonfly":
        cache_mode = True
        maxmemory_mb = point["maxmemory_mb"]
        adapter_cfg = {"type": "resp", "num_workers": 2}
    elif backend == "lmcache_lru":
        cache_mode = False
        maxmemory_mb = MANAGED_DRAGONFLY_MAXMEMORY_MB
        adapter_cfg = {
            "type": "resp",
            "num_workers": 2,
            "max_capacity_gb": effective_bytes / float(1 << 30),
            "eviction": {
                "eviction_policy": "LRU",
                "trigger_watermark": L2_TRIGGER,
                "eviction_ratio": L2_RATIO,
            },
        }
    else:
        raise ValueError(f"unknown backend {backend}")

    port = free_port()
    adapter_cfg["host"] = "127.0.0.1"
    adapter_cfg["port"] = port
    adapters = parse_args_to_l2_adapters_config(
        argparse.Namespace(l2_adapter=[json.dumps(adapter_cfg)])
    )
    mem = L1MemoryManagerConfig(size_in_bytes=L1_SIZE_BYTES, use_lazy=False)
    config = StorageManagerConfig(L1ManagerConfig(mem), EvictionConfig("LRU"), adapters)
    layout = MemoryLayoutDesc(
        shapes=[torch.Size([CHUNK_BYTES // 4])], dtypes=[torch.float32]
    )

    class Stores(L2AdapterListener):
        def __init__(self):
            self.count = 0
            self.distinct = set()

        def on_l2_keys_stored(self, keys, sizes):
            for key in keys:
                self.distinct.add(encode_storage_key(key))
            self.count += len(keys)

        def on_l2_keys_accessed(self, keys):
            pass

        def on_l2_keys_deleted(self, keys):
            pass

    keys = {}
    records = []
    peak_memory = peak_l1 = 0
    lag_max = 0.0
    observed_sizes = []
    with tempfile.TemporaryDirectory() as directory:
        proc = start_dragonfly(port, cache_mode, maxmemory_mb, directory)
        try:
            client = redis.Redis(host="127.0.0.1", port=port)
            wait_ping(client, proc)
            assert client.dbsize() == 0
            with closing(StorageManager(config)) as sm:
                adapter = sm.l2_adapters()[0][1]
                stores = Stores()
                adapter.register_listener(stores)
                replay_start = time.monotonic()
                for idx, request in enumerate(trace):
                    scheduled = replay_start + idx / target_rate
                    delay = scheduled - time.monotonic()
                    if delay > 0:
                        time.sleep(delay)
                    lag_max = max(lag_max, time.monotonic() - scheduled)
                    for ref in request:
                        if ref.key not in keys:
                            keys[ref.key] = ObjectKey(
                                ObjectKey.IntHash2Bytes(len(keys) + 1), "m", 0
                            )
                    row = [keys[ref.key] for ref in request]
                    group = GroupedObjectKeys(row, 0, layout)
                    handle = sm.submit_prefetch_task(PrefetchTaskSpec([group]))
                    result = wait_until(
                        lambda handle=handle: sm.query_prefetch_status(handle)
                    )
                    hit = result.hit_cells[0].count_leading_ones()
                    if (
                        result.found_cells is None
                        or hit != result.l1_hit_count + result.l2_hit_count
                    ):
                        raise RuntimeError(
                            f"incomplete or non-prefix result at request {idx}"
                        )
                    found = result.found_cells[0]
                    found_leading = found.count_leading_ones()
                    found_total = found.popcount()
                    seen_count = sum(1 for ref in request if not ref.first_time)
                    records.append(
                        metrics.record_request(
                            len(row), seen_count, found_leading, found_total, hit
                        )
                    )
                    sm.finish_read(row[:hit])
                    reserved, owners = sm.reserve_write(row[hit:], layout)
                    if len(reserved) != len(row) - hit:
                        raise RuntimeError(
                            f"reserve_write returned {len(reserved)} of "
                            f"{len(row) - hit} at request {idx}"
                        )
                    for obj in reserved.values():
                        obj.tensor.zero_()
                    target = stores.count + len(reserved)
                    sm.finish_write(list(reserved), owners)
                    wait_until(lambda target=target: stores.count == target)
                    sm.touch_cached_keys(row)
                    wait_until(lambda: sm.get_l1_usage()[0] < 0.8 * L1_SIZE_BYTES)
                    wait_until(lambda: adapter.get_usage().usage_fraction < L2_TRIGGER)
                    observed_sizes.append(client.dbsize())
                    peak_l1 = max(peak_l1, sm.get_l1_usage()[0])
                    if idx % 10 == 0:
                        info = client.info("memory")
                        peak_memory = max(peak_memory, info["used_memory"])
                replay_elapsed = time.monotonic() - replay_start
                time.sleep(1)
                info = client.info("memory")
                peak_memory = max(peak_memory, info["used_memory"])
                final_dbsize = client.dbsize()
                live = {k.decode() for k in client.keys("*")}
                if len(live) != final_dbsize or not live <= stores.distinct:
                    raise RuntimeError("unexpected key set at end of replay")
                if backend == "lmcache_lru" and client.info()["evicted_keys"]:
                    raise RuntimeError(
                        "unexpected server-side eviction under managed LRU"
                    )
        finally:
            stop_dragonfly(proc)

    absent = len(stores.distinct) - final_dbsize
    achieved = len(trace) / replay_elapsed if replay_elapsed > 0 else 0.0
    base = {
        "backend": backend,
        "workload": workload_name,
        "seed": seed,
        "pressure": pressure,
        "effective_capacity_bytes": effective_bytes,
        "request_rate": target_rate,
        "achieved_rate": round(achieved, 3),
    }
    extra = {
        "distinct_stored_absent_at_end": absent,
        "peak_memory_bytes": peak_memory,
        "distinct_chunks": working_set,
        "target_ratio": PRESSURE_RATIOS[pressure],
        "capacity_ratio": round(point["effective_chunks"] / working_set, 5),
        "chunk_bytes": CHUNK_BYTES,
        "maxmemory_mb": maxmemory_mb,
        "peak_dbsize": max(observed_sizes),
        "final_dbsize": final_dbsize,
        "mean_dbsize_second_half": round(
            sum(observed_sizes[len(trace) // 2 :]) / (len(trace) - len(trace) // 2), 2
        ),
        "peak_l1_bytes": peak_l1,
        "max_schedule_lag_ms": round(lag_max * 1000, 2),
    }
    return metrics.finalize_row(base, records, extra)


def append_row(csv_path, row):
    exists = os.path.exists(csv_path)
    with open(csv_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=metrics.CSV_FIELDS)
        if not exists:
            writer.writeheader()
        writer.writerow({k: row.get(k) for k in metrics.CSV_FIELDS})
        f.flush()


def run_matrix(args, calibration):
    csv_path = os.path.join(args.output_dir, "matrix_results.csv")
    if args.fresh and os.path.exists(csv_path):
        os.remove(csv_path)
    # First Party
    from lmcache.v1.distributed import storage_manager

    digest = hashlib.sha256(Path(storage_manager.__file__).read_bytes()).hexdigest()
    if digest != "d659326b54d9e857ab79bc1e4a375c2bb6b279377f478928704f3900ce7f8774":
        raise RuntimeError("expected the #7927 StorageManager source, see README")
    manifest = {
        "rate": args.rate,
        "calibration": calibration,
        "lmcache_reference": "4c44b71963f527236c76f498d2192ecfd47e0e28",
        "storage_manager_sha256": digest,
        "torch": importlib.metadata.version("torch"),
        "python": sys.version,
        "dragonfly": "2.2.1",
        "code": {
            f: hashlib.sha256(Path(__file__).with_name(f).read_bytes()).hexdigest()
            for f in ("benchmark.py", "workload.py", "metrics.py")
        },
    }
    manifest_path = Path(args.output_dir) / "manifest.json"
    if os.path.exists(csv_path):
        if (
            not manifest_path.exists()
            or json.loads(manifest_path.read_text()) != manifest
        ):
            raise ValueError(
                "matrix configuration changed, use a new --output-dir or --fresh"
            )
    else:
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    done = set()
    if os.path.exists(csv_path) and not args.fresh:
        with open(csv_path) as f:
            for row in csv.DictReader(f):
                if set(row) != set(metrics.CSV_FIELDS) or None in row.values():
                    raise ValueError("invalid or incomplete matrix CSV")
                done.add(
                    (row["backend"], row["workload"], int(row["seed"]), row["pressure"])
                )
    total = (
        len(args.backends) * len(args.workloads) * len(args.seeds) * len(args.pressures)
    )
    count = 0
    for workload_name in args.workloads:
        for pressure in args.pressures:
            for seed in args.seeds:
                for backend in args.backends:
                    count += 1
                    tag = (backend, workload_name, seed, pressure)
                    if tag in done:
                        print(f"[{count}/{total}] skip {tag}", flush=True)
                        continue
                    started = time.monotonic()
                    try:
                        row = run_one(
                            backend,
                            workload_name,
                            seed,
                            pressure,
                            args.rate,
                            calibration,
                        )
                    except Exception as exc:
                        print(
                            f"[{count}/{total}] FAILED {tag}: "
                            f"{type(exc).__name__}: {exc}",
                            flush=True,
                        )
                        raise
                    append_row(csv_path, row)
                    done.add(tag)
                    print(
                        f"[{count}/{total}] {tag} "
                        f"reuse_rate={row['reuse_rate']} "
                        f"seen_misses={row['seen_misses']} "
                        f"elapsed={time.monotonic() - started:.1f}s",
                        flush=True,
                    )
    return csv_path


def run_author_rerun(args):
    script = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "author_replay.py"
    )
    log_path = os.path.join(args.output_dir, "author_rerun.log")
    csv_path = os.path.join(args.output_dir, "author_rerun.csv")
    fields = [
        "arm",
        "seed",
        "previously_seen_chunks",
        "misses",
        "l2_hits",
        "skipped",
        "final_l2_keys",
        "past_gap_keys",
    ]
    env = dict(os.environ)
    env["DRAGONFLY"] = DRAGONFLY_BIN
    env.setdefault("OMP_NUM_THREADS", "4")
    env.setdefault("LMCACHE_LOG_LEVEL", "ERROR")
    env.setdefault("DO_NOT_TRACK", "1")
    env.setdefault("LMCACHE_TRACK_USAGE", "false")
    with open(log_path, "w") as log, open(csv_path, "w", newline="") as cf:
        writer = csv.DictWriter(cf, fieldnames=fields)
        writer.writeheader()
        for seed in AUTHOR_SEEDS:
            for arm in ("cache", "managed"):
                print(f"author rerun arm={arm} seed={seed}", flush=True)
                proc = subprocess.run(
                    [sys.executable, script, arm, str(seed)],
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    timeout=1800,
                )
                log.write(proc.stdout)
                log.write("\n")
                log.flush()
                lines = [
                    ln
                    for ln in proc.stdout.splitlines()
                    if ln.startswith(f"{arm} {seed} ")
                ]
                if proc.returncode != 0 or not lines:
                    raise RuntimeError(
                        f"author rerun failed arm={arm} seed={seed} "
                        f"rc={proc.returncode}; see {log_path}"
                    )
                parts = lines[-1].split()
                writer.writerow(dict(zip(fields, parts, strict=True)))
                cf.flush()
                print(f"author rerun done: {lines[-1]}", flush=True)
    return csv_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--backends", nargs="+", default=BACKENDS)
    parser.add_argument("--workloads", nargs="+", default=list(workload.GENERATORS))
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--pressures", nargs="+", default=PRESSURES)
    parser.add_argument("--rate", type=float, default=DEFAULT_RATE)
    parser.add_argument("--calibrate-only", action="store_true")
    parser.add_argument("--author-rerun", action="store_true")
    parser.add_argument("--fresh", action="store_true")
    args = parser.parse_args()

    if not math.isfinite(args.rate) or args.rate <= 0:
        parser.error("--rate must be positive and finite")
    os.makedirs(args.output_dir, exist_ok=True)
    calibration_path = os.path.join(args.output_dir, "calibration.json")
    if args.calibrate_only:
        run_calibration(calibration_path)
        return 0
    if args.author_rerun:
        run_author_rerun(args)
        return 0
    calibration = load_calibration(calibration_path)
    run_matrix(args, calibration)
    return 0


if __name__ == "__main__":
    sys.exit(main())
