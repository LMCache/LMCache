# SPDX-License-Identifier: Apache-2.0
# Standard
import argparse
import csv
import os
import statistics
import sys

ISSUE_TABLE = [
    {
        "seed": 1,
        "arm": "cache",
        "misses": 43337,
        "seen": 574335,
        "skipped": 23952,
        "l2_hits": 3832,
        "past_gap": 5180,
        "stored": 5259,
    },
    {
        "seed": 1,
        "arm": "managed",
        "misses": 7478,
        "seen": 574335,
        "skipped": 0,
        "l2_hits": 39691,
        "past_gap": 0,
        "stored": 3063,
    },
    {
        "seed": 2,
        "arm": "cache",
        "misses": 19840,
        "seen": 509384,
        "skipped": 13301,
        "l2_hits": 9909,
        "past_gap": 5190,
        "stored": 5257,
    },
    {
        "seed": 2,
        "arm": "managed",
        "misses": 5108,
        "seen": 509384,
        "skipped": 0,
        "l2_hits": 24641,
        "past_gap": 0,
        "stored": 2714,
    },
]

ARM_LABEL = {"cache": "Dragonfly", "managed": "LMCache LRU"}


def read_csv(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return list(csv.DictReader(f))


def fnum(value):
    if value in (None, "", "None"):
        return None
    return float(value)


def fmt(value, digits=4):
    if value is None:
        return "n/a"
    return f"{value:.{digits}f}"


KNOWN_BACKENDS = ("dragonfly", "lmcache_lru")

PAIR_FIELDS = (
    "workload",
    "pressure",
    "backend",
    "seed",
    "effective_capacity_bytes",
    "request_rate",
    "total_requests",
    "previously_seen_chunks",
    "reusable_prefix_chunks",
    "stored_but_unusable_chunks",
    "resident_requested_chunks",
    "seen_misses",
    "loaded_seen_misses",
    "evicted_chunks",
)


def checked_pairs(rows):
    for row in rows:
        missing = [field for field in PAIR_FIELDS if field not in row]
        if missing:
            raise ValueError(f"record is missing fields {missing}: {row}")
    pairs = {}
    for row in rows:
        key = (row["workload"], row["pressure"], int(row["seed"]))
        backend = row["backend"]
        if backend not in KNOWN_BACKENDS:
            raise ValueError(f"unknown backend {backend!r} for {key}")
        slots = pairs.setdefault(key, {})
        if backend in slots:
            raise ValueError(f"duplicate record for {key} backend={backend}")
        slots[backend] = row
    checked = []
    for key in sorted(pairs):
        slots = pairs[key]
        if len(slots) != 2:
            continue
        capacities = {int(row["effective_capacity_bytes"]) for row in slots.values()}
        if len(capacities) != 1:
            raise ValueError(
                f"capacity mismatch within pair {key}: {sorted(capacities)}"
            )
        rates = {float(row["request_rate"]) for row in slots.values()}
        if len(rates) != 1:
            raise ValueError(f"request rate mismatch within pair {key}")
        totals = {int(row["total_requests"]) for row in slots.values()}
        if len(totals) != 1:
            raise ValueError(f"total requests mismatch within pair {key}")
        seen = {int(row["previously_seen_chunks"]) for row in slots.values()}
        if len(seen) != 1:
            raise ValueError(f"previously seen mismatch within pair {key}")
        checked.extend(slots[backend] for backend in sorted(slots))
    return checked


def matrix_section(rows):
    lines = []
    lines.append("## Matrix runs (real backends)")
    lines.append("")
    if not rows:
        lines.append("No matrix results yet.")
        lines.append("")
        return lines
    lines.append(
        "| workload | pressure | backend | runs | eff. capacity (MiB) "
        "| seen | reusable | seen misses | loaded seen misses "
        "| reuse rate | stranded ratio "
        "| evicted |"
    )
    lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    groups = {}
    for row in checked_pairs(rows):
        key = (row["workload"], row["pressure"], row["backend"])
        groups.setdefault(key, []).append(row)
    for key in sorted(groups):
        group = groups[key]
        seen = sum(int(r["previously_seen_chunks"]) for r in group)
        reusable = sum(int(r["reusable_prefix_chunks"]) for r in group)
        misses = sum(int(r["seen_misses"]) for r in group)
        loaded_misses = sum(int(r["loaded_seen_misses"]) for r in group)
        unusable = sum(int(r["stored_but_unusable_chunks"]) for r in group)
        resident = sum(int(r["resident_requested_chunks"]) for r in group)
        evicted = sum(int(r["evicted_chunks"]) for r in group)
        capacity = statistics.mean(int(r["effective_capacity_bytes"]) for r in group)
        reuse_rate = reusable / seen if seen else None
        stranded = unusable / resident if resident else None
        lines.append(
            f"| {key[0]} | {key[1]} | {key[2]} | {len(group)} "
            f"| {capacity / 1048576:.1f} | {seen} | {reusable} | {misses} "
            f"| {loaded_misses} "
            f"| {fmt(reuse_rate)} | {fmt(stranded)} | {evicted} |"
        )
    lines.append("")
    lines.append("Per-seed detail is in matrix_results.csv.")
    lines.append("")
    return lines


def author_section(rows):
    lines = []
    lines.append("## Author seed reruns (original settings, seeds 1 and 2)")
    lines.append("")
    if not rows:
        lines.append("Author reruns have not been executed in this checkout.")
        lines.append("")
        return lines
    lines.append(
        "| seed | arm | source | misses / seen | skipped | L2 hits "
        "| past gap / stored |"
    )
    lines.append("|---:|---|---|---:|---:|---:|---:|")
    rerun = {(int(r["seed"]), r["arm"]): r for r in rows}
    for entry in ISSUE_TABLE:
        key = (entry["seed"], "cache" if entry["arm"] == "cache" else "managed")
        lines.append(
            f"| {entry['seed']} | {ARM_LABEL[entry['arm']]} | issue #7927 "
            f"| {entry['misses']} / {entry['seen']} | {entry['skipped']} "
            f"| {entry['l2_hits']} | {entry['past_gap']} / {entry['stored']} |"
        )
        got = rerun.get(key)
        if got is not None:
            lines.append(
                f"| {entry['seed']} | {ARM_LABEL[entry['arm']]} | this rerun "
                f"| {got['misses']} / {got['previously_seen_chunks']} "
                f"| {got['skipped']} | {got['l2_hits']} "
                f"| {got['past_gap_keys']} / {got['final_l2_keys']} |"
            )
    lines.append("")
    lines.append("Exact counts may vary between runs; the issue says so as well.")
    lines.append("")
    return lines


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    matrix_rows = read_csv(os.path.join(args.results_dir, "matrix_results.csv"))
    author_rows = read_csv(os.path.join(args.results_dir, "author_rerun.csv"))
    lines = ["# LMCache #7927 real-backend benchmark — comparison", ""]
    lines += matrix_section(matrix_rows)
    lines += author_section(author_rows)
    text = "\n".join(lines)
    output = args.output or os.path.join(args.results_dir, "comparison.md")
    with open(output, "w") as f:
        f.write(text)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
