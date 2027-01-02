# SPDX-License-Identifier: Apache-2.0
# Standard
from contextlib import closing
import argparse
import csv
import json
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

CHUNK_BYTES = 131072
L1_SIZE_BYTES = 128 << 20
SEEDS = [0, 1, 2, 3, 4]
AUTHOR_SEEDS = [1, 2]
PRESSURES = ["low", "medium", "high"]
PRESSURE_RATIOS = {"low": 1.0, "medium": 0.75, "high": 0.55}
BACKENDS = ["dragonfly", "lmcache_lru"]
CALIBRATION_POINTS_MB = list(range(256, 897, 64))
DEFAULT_RATE = 40.0
DRAGONFLY_BIN = os.environ.get(
    "DRAGONFLY",
    os.path.expanduser("~/workspace/tools/dragonfly/dragonfly-x86_64"),
)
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
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if proc.poll() is not None:
            raise RuntimeError(f"dragonfly exited early rc={proc.returncode}")
        try:
            if client.ping():
                return
        except Exception:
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
            maxmemory_bytes = maxmemory_mb << 20
            sent = 0
            last_size = -1
            stall = 0
            used = 0
            rss = 0
            while sent < 24000:
                pipe = client.pipeline(transaction=False)
                for i in range(100):
                    pipe.set(f"cal:{sent + i}", payload)
                pipe.execute()
                sent += 100
                info = client.info("memory")
                used = info["used_memory"]
                rss = info.get("used_memory_rss", 0)
                size = client.dbsize()
                if size == last_size:
                    stall += 1
                else:
                    stall = 0
                last_size = size
                if used >= 0.995 * maxmemory_bytes and stall >= 1:
                    break
                if stall >= 2:
                    break
            return {
                "maxmemory_mb": maxmemory_mb,
                "status": "ok",
                "keys_sent": sent,
                "dbsize": last_size,
                "effective_chunks": last_size,
                "effective_capacity_bytes": last_size * CHUNK_BYTES,
                "used_memory_bytes": used,
                "used_memory_rss_bytes": rss,
            }
        finally:
            stop_dragonfly(proc)


def run_calibration(calibration_path):
    payload = os.urandom(CHUNK_BYTES)
    points = []
    for mb in CALIBRATION_POINTS_MB:
        try:
            point = calibrate_point(mb, payload)
        except Exception as exc:
            point = {
                "maxmemory_mb": mb,
                "status": f"failed: {type(exc).__name__}: {exc}",
            }
            points.append(point)
            break
        points.append(point)
        print(f"calibrated {mb}mb -> {point['effective_chunks']} chunks", flush=True)
    data = {"chunk_bytes": CHUNK_BYTES, "points": points}
    with open(calibration_path, "w") as f:
        json.dump(data, f, indent=2)
    return data


def calibration_complete(data):
    if data.get("chunk_bytes") != CHUNK_BYTES:
        return False
    points = data.get("points", [])
    if [pt.get("maxmemory_mb") for pt in points] != CALIBRATION_POINTS_MB:
        return False
    for pt in points:
        if pt.get("status") != "ok":
            return False
        chunks = pt.get("effective_chunks")
        capacity = pt.get("effective_capacity_bytes")
        if not isinstance(chunks, int) or not isinstance(capacity, int):
            return False
        if chunks <= 0 or capacity <= 0:
            return False
        if capacity != chunks * CHUNK_BYTES:
            return False
    return True


def load_calibration(calibration_path):
    if os.path.exists(calibration_path):
        with open(calibration_path) as f:
            data = json.load(f)
        if calibration_complete(data):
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
                "trigger_watermark": 1.0,
                "eviction_ratio": 0.2,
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
            self.count += len(keys)
            for key in keys:
                self.distinct.add(encode_storage_key(key))

        def on_l2_keys_accessed(self, keys):
            pass

        def on_l2_keys_deleted(self, keys):
            pass

    keys = {}
    records = []
    peak_memory = 0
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
                    target = stores.count + len(reserved)
                    sm.finish_write(list(reserved), owners)
                    wait_until(lambda target=target: stores.count == target)
                    sm.touch_cached_keys(row)
                    wait_until(lambda: sm.get_l1_usage()[0] < 0.8 * L1_SIZE_BYTES)
                    wait_until(lambda: adapter.get_usage().usage_fraction < 1.0)
                    if idx % 10 == 0:
                        info = client.info("memory")
                        peak_memory = max(peak_memory, info["used_memory"])
                replay_elapsed = time.monotonic() - replay_start
                time.sleep(1)
                info = client.info("memory")
                peak_memory = max(peak_memory, info["used_memory"])
                final_dbsize = client.dbsize()
        finally:
            stop_dragonfly(proc)

    evicted = max(0, len(stores.distinct) - final_dbsize)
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
    extra = {"evicted_chunks": evicted, "peak_memory_bytes": peak_memory}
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
    done = set()
    if os.path.exists(csv_path) and not args.fresh:
        with open(csv_path) as f:
            reader = csv.DictReader(f)
            if reader.fieldnames != metrics.CSV_FIELDS:
                raise SystemExit(
                    f"existing results in {csv_path} have fields "
                    f"{reader.fieldnames}, expected {metrics.CSV_FIELDS}; "
                    "use a different --output-dir or pass --fresh"
                )
            existing = list(reader)
        for row in existing:
            trace = workload.generate(row["workload"], int(row["seed"]))
            working_set = workload.trace_stats(trace)["distinct_chunks"]
            target_chunks = int(working_set * PRESSURE_RATIOS[row["pressure"]])
            point = pick_maxmemory(calibration, target_chunks)
            if float(row["request_rate"]) != float(args.rate) or int(
                row["effective_capacity_bytes"]
            ) != int(point["effective_capacity_bytes"]):
                raise SystemExit(
                    "existing results in "
                    f"{csv_path} do not match the current request_rate or "
                    "calibration; use a different --output-dir or pass --fresh"
                )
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

    os.makedirs(args.output_dir, exist_ok=True)
    calibration_path = os.path.join(args.output_dir, "calibration.json")
    if args.calibrate_only:
        data = run_calibration(calibration_path)
        if not calibration_complete(data):
            print(
                "calibration incomplete; see calibration.json for failures",
                file=sys.stderr,
            )
            return 1
        return 0
    if args.author_rerun:
        run_author_rerun(args)
        return 0
    calibration = load_calibration(calibration_path)
    if not calibration_complete(calibration):
        print(
            "calibration incomplete; refusing to run the matrix",
            file=sys.stderr,
        )
        return 1
    run_matrix(args, calibration)
    return 0


if __name__ == "__main__":
    sys.exit(main())
