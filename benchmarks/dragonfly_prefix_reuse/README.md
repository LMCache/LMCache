# LMCache #7927 — Dragonfly prefix reuse

This reproducer runs a CPU StorageManager, native RESP adapter and isolated local
Dragonfly 2.2.1 server for each arm. It measures synthetic prefix reuse. It does
not evaluate a new eviction policy, model latency or production throughput.

## Two separate experiments

- **Issue replay.** `author_replay.py` uses the [reporter's settings](https://github.com/LMCache/LMCache/issues/7927)
  and logic. Seeds 1 and 2 each run in cache and managed mode. Both servers use
  320 MiB, managed L2 has a 240 MiB budget, chunks are 64 KiB, L1 is 128 MiB and
  measurement starts after 2.5 simulated hours. Keep the default LRU trigger.
- **Synthetic matrix.** Each workload has 1,200 requests. The plan is three
  workloads × five seeds × three pressure levels × two backends. The matrix
  uses 128 KiB chunks so that short traces can still encounter pressure above
  Dragonfly's 256 MiB minimum. Every arm starts cold, uses the same 128 MiB L1,
  and is paced against the same nominal schedule. Inspect the recorded row
  count in the generated `comparison.md` before drawing conclusions.

## Reproduce

Use Linux x86-64, Python 3.12, CPU PyTorch 2.14.0+cpu, redis 8.2.1 and
Dragonfly v2.2.1. The SHA-256 of the official dragonfly-x86_64.tar.gz used
here is `1a2aa305387a8797218a8824be7d3af9f77961479f41c1453bc16fbc5aa3c88b`.
Use the issue's [LMCache revision](https://github.com/LMCache/LMCache/tree/4c44b71963f527236c76f498d2192ecfd47e0e28)
with CPU extensions. The PyPI 0.6.0 release has a different read completion API
and a different return type for `reserve_write`.

With the matching build and runtime dependencies already installed, build
inside that LMCache checkout. A C++20 toolchain is required.

```bash
python lmcache/v1/transport/grpc/_proto_gen/_generate.py
NO_GPU_EXT=1 MAX_JOBS=2 python setup.py build_ext --inplace
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
```

From this benchmark directory point `DRAGONFLY` at your local executable.
Use a separate directory for each configuration.

```bash
export DRAGONFLY=/path/to/dragonfly-x86_64
export LMCACHE_LOG_LEVEL=ERROR DO_NOT_TRACK=1 LMCACHE_TRACK_USAGE=false
python -m pytest -q tests
out=results/local
OMP_NUM_THREADS=1 python benchmark.py --output-dir "$out" --calibrate-only
OMP_NUM_THREADS=1 python benchmark.py --output-dir "$out" --workloads middle_gap --pressures high --seeds 0 --rate 40
OMP_NUM_THREADS=1 python benchmark.py --output-dir "$out" --rate 40
OMP_NUM_THREADS=8 python benchmark.py --output-dir "$out" --author-rerun
python analyze.py --results-dir "$out"
```

The full matrix reuses compatible completed rows. Use separate directories
for different rates, source versions or calibrations. Never run concurrent
writers in one directory. The matrix stores a manifest, checks the reference
StorageManager digest and rejects mixed configurations on resume.
`--fresh` discards the matrix CSV and `--author-rerun` replaces the author CSV and log.
Analysis excludes unpaired arms and rejects duplicate rows or unequal budgets
within a pair. Regenerate the report with `python analyze.py --results-dir "$out"`.

## Capacity and pacing

The working set is the number of distinct keys actually requested by each
trace, including one-off scans. The low, medium and high targets are 100%,
75% and 55% of that count. For each Dragonfly memory setting, calibration
writes zeroed payloads under the same wire-key format in batches of 32. It
records the last intact batch before observing an eviction and verifies the
eviction counter. The closest calibration determines the target for both
arms. `effective_capacity_bytes` is the resulting **reference payload budget**.
It is an estimate. Values can vary with server timing and allocator behavior.

Dragonfly cache mode delegates eviction to the server. Managed mode sets a
2 GiB server ceiling with cache mode disabled, sets the same reference budget
on the RESP adapter and explicitly triggers LRU at 100% with a 20% batch.
The benchmark rejects unexpected server eviction on that arm. The common
budget does not imply identical occupancy. Compare `peak_dbsize`,
`final_dbsize`, `mean_dbsize_second_half` and `peak_l1_bytes`. These are
post-request samples. `peak_memory_bytes` samples server memory every ten
requests and at the end. L1 and L2 may duplicate keys.

Requests follow a fixed schedule and wait for storage and eviction to settle.
Delayed requests may catch up. Compare `achieved_rate` and
`max_schedule_lag_ms`. Re-run with a slower fixed schedule if needed.
Cold references are counted in `cache_misses` but excluded from both seen
miss metrics.

## Counters

- `loaded_seen_misses` subtracts the actual leading hits from previously
  seen references, matching the issue's accounting.
- `seen_misses` subtracts the leading found prefix. `reuse_rate` is the
  found prefix divided by seen references. `found_not_loaded_prefix_chunks`
  records the difference between the two prefixes.
- `stored_but_unusable_chunks` counts found references past the first gap.
  `stranded_ratio` divides that count by all found requested references.
  A zero denominator yields no ratio.
- `distinct_stored_absent_at_end` counts distinct stored keys absent at the
  final snapshot. Repeated evictions of one key do not accumulate here.
