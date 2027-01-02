# LMCache #7927 — real-backend prefix reuse benchmark

This suite re-runs the comparison behind LMCache issue #7927 with both real
backends in the loop: a real Dragonfly process doing its own eviction, and
LMCache's `StorageManager` managing an LRU budget over the same RESP
adapter. It replaces the first version's in-process cache simulators; the
simulator stays in `../lmcache7927/` as a supporting experiment.

## Layout

- `benchmark.py` — main driver: capacity calibration, the 90-run matrix,
  and the author-seed reruns.
- `workload.py` — trace generators for `full_prefix`, `middle_gap`,
  `shared_prefix`. Every chunk reference is tagged with whether it is the
  first appearance of that chunk in the trace or a repeat.
- `metrics.py` — per-run aggregation and the derived ratios.
- `analyze.py` — builds `results/comparison.md` from the CSVs.
- `author_replay.py` — the issue author's own replay script, reproduced
  from issue #7927, used only for the seed 1/2 reruns under the original
  settings.
- `tests/` — pytest unit tests for the metric formulas and the workload
  generators.
- `results/` — calibration data, CSVs, logs, and the comparison report.

## Experiment matrix

- Backend × Workload × Seed × Memory pressure
  = 2 × 3 × 5 × 3 = 90 runs.
- Backends: `dragonfly` (Dragonfly `--cache_mode=true`, RESP adapter
  `max_capacity_gb=0`, eviction delegated to Dragonfly) and `lmcache_lru`
  (adapter budget set from the calibrated effective capacity, eviction
  policy LRU, Dragonfly cache mode off).
- Seeds 0–4. Every run starts from an empty cache: a fresh Dragonfly
  process and a fresh `StorageManager`.
- Memory pressure is a target ratio of effective capacity to the
  workload's working set: low = 1.00, medium = 0.75, high = 0.55. The
  Dragonfly `--maxmemory` for a run is the calibration point whose
  measured effective capacity is closest to the target; the managed
  backend gets exactly that measured effective capacity as its budget.
  The recorded `effective_capacity_bytes` is always the measured value,
  never the nominal `--maxmemory`.
- Request pacing: requests are issued on a fixed schedule (default
  40 requests/second, `--rate`). The throttle only ever sleeps; if the
  backend falls behind, the run records the achieved rate
  (`achieved_rate` = requests / replay wall time) instead of the nominal
  one.

Independently of the matrix, the author's two seeds are rerun under the
original settings from the issue: seeds 1 and 2, Dragonfly v2.2.1 with
`--maxmemory=320mb`, 240 MiB LMCache budget for the managed arm, 128 MiB
L1, 64 KiB per chunk, counts taken after the 2.5-hour mark of the
compressed 10-hour trace. See `benchmark.py --author-rerun`.

## Metrics

Per request, the driver records how many chunks were previously seen
(first appearance tracked by the workload generator), the length of the
leading found prefix across L1+L2 (`found_cells`), and how many requested
chunks were found anywhere in the two tiers.

- `previously_seen_chunks` — references to chunks that appeared in an
  earlier request.
- `reusable_prefix_chunks` — sum of leading found prefix lengths.
- `stored_but_unusable_chunks` — found chunks sitting past the first gap.
- `resident_requested_chunks` — all found requested chunks.
- `cache_misses` — requested chunks minus the reusable prefix.
- `seen_misses = previously_seen_chunks - reusable_prefix_chunks`
- `loaded_seen_misses = previously_seen_chunks - loaded_prefix_chunks`,
  where the loaded prefix is the `hit_cells` count: chunks actually
  loaded, not just found.
- `found_not_loaded_prefix_chunks = loaded_seen_misses - seen_misses`:
  chunks that were found as a reusable prefix but never loaded.
- `reuse_rate = reusable_prefix_chunks / previously_seen_chunks`
  (`None` when the denominator is 0)
- `stranded_ratio = stored_but_unusable_chunks / resident_requested_chunks`
  (`None` when the denominator is 0)
- `evicted_chunks` — distinct keys the L2 listener saw stored, minus the
  final `DBSIZE`. Both backends are measured the same way.
- `peak_memory_bytes` — peak Dragonfly `used_memory` sampled during the
  replay (L1's fixed 128 MiB reservation is not included).

One deliberate difference from the issue author's accounting: the author
counts a miss from the loaded prefix (`hit_cells`), while this suite
counts reuse from the found prefix (`found_cells`), matching the first
version's simulator definition. The author reruns keep the author's own
accounting, so the two result sets stay comparable to their own
references.

## Environment

- Linux x86_64, Python 3.12, ~2 GiB of free RAM for the largest
  calibration point used here (896 MiB `--maxmemory` plus overhead).
- Dragonfly v2.2.1 binary at `~/workspace/tools/dragonfly/dragonfly-x86_64`
  by default; set the `DRAGONFLY` environment variable to use a binary
  elsewhere (both `benchmark.py` and `author_replay.py` honour it).
  (release tarball sha256
  `1a2aa305387a8797218a8824be7d3af9f77961479f41c1453bc16fbc5aa3c88b`,
  the same checksum the issue lists). Dragonfly refuses to start with
  `--maxmemory` below roughly 256 MiB per proactor thread, which sets
  the floor for the pressure range.
- A virtualenv with CPU PyTorch, `lmcache`, `redis`, and `pytest`:

```
python3 -m venv ../venv
TMPDIR=$PWD/../.tmp ../venv/bin/pip install "torch==2.14.0+cpu" \
    --index-url https://download.pytorch.org/whl/cpu
TMPDIR=$PWD/../.tmp ../venv/bin/pip install lmcache redis pytest
```

Point `TMPDIR` at a disk-backed directory: `/tmp` on this machine is a
512 MiB tmpfs and pip runs out of space unpacking wheels there.

## Capacity calibration

`maxmemory` is not the storable capacity: Dragonfly spends part of it on
its own tables. Calibration (`benchmark.py --calibrate-only`, cached in
`results/calibration.json`) starts Dragonfly in cache mode at each
candidate `--maxmemory`, writes 128 KiB values (the matrix chunk size)
with unique keys in pipelined batches of 100 until `DBSIZE` plateaus
while `used_memory` sits at the limit, and records:

- `effective_chunks` = plateau `DBSIZE`
- `effective_capacity_bytes` = plateau `DBSIZE` × 131072

The candidate points are 256 MiB to 896 MiB in 64 MiB steps (11 points),
wide enough that the three pressure targets land on distinct points for
every workload. A cached calibration is only reused when its chunk
size, point list, and per-point capacities all match the current
configuration; anything else recalibrates. Per-point measurements live
in `results/calibration.json`. The LMCache-managed backend
tracks value sizes itself, so its budget is set in payload bytes
directly and needs no such conversion; its end-of-run `DBSIZE` is still
recorded through `evicted_chunks` as a cross-check.

## Running

```
cd dragonfly_prefix_reuse
../venv/bin/python -m pytest tests/ -q
../venv/bin/python benchmark.py --calibrate-only
../venv/bin/python benchmark.py                 # full 90-run matrix
../venv/bin/python benchmark.py --author-rerun  # seeds 1 and 2, original settings
../venv/bin/python analyze.py
```

The matrix appends one CSV row per finished run and skips runs already
present in `results/matrix_results.csv`, so an interrupted matrix can be
resumed by rerunning the same command (`--fresh` deletes the existing
CSV and runs everything again). Subsets can be
selected with `--backends`, `--workloads`, `--seeds`, and `--pressures`.
