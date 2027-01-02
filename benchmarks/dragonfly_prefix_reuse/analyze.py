# SPDX-License-Identifier: Apache-2.0
# Standard
import argparse
import csv
import os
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


def checked_pairs(rows):
    by_case = {}
    for row in rows:
        key = (row["workload"], row["pressure"], int(row["seed"]))
        arms = by_case.setdefault(key, {})
        arm = row["backend"]
        if arm not in ARM_LABELS or arm in arms:
            raise ValueError(f"unexpected or duplicate backend for {key}")
        arms[arm] = row
    for key, arms in sorted(by_case.items()):
        if len(arms) < 2:
            yield key, None
            continue
        dragon, lru = arms["dragonfly"], arms["lmcache_lru"]
        for field in (
            "effective_capacity_bytes",
            "distinct_chunks",
            "total_requests",
            "previously_seen_chunks",
            "request_rate",
            "chunk_bytes",
        ):
            if dragon[field] != lru[field]:
                raise ValueError(f"mismatched {field} for {key}")
        yield key, (dragon, lru)


ARM_LABELS = {"dragonfly": "Dragonfly", "lmcache_lru": "LMCache LRU"}


def matrix_section(rows):
    pairs = list(checked_pairs(rows))
    complete = sum(pair is not None for _, pair in pairs)
    lines = [
        "## Matrix runs",
        "",
        f"Recorded runs {len(rows)}/90. Complete pairs {complete}/45. "
        f"Excluded unpaired cases {len(pairs) - complete}.",
        "",
        "Each pair uses the same generated trace and calibrated L2 target. "
        "Compare achieved rates and observed occupancy before attributing "
        "differences to eviction.",
        "",
        "| Workload | Pressure | Seed | Backend | Seen | Loaded misses | "
        "Found misses | Stranded | Target chunks | Mean L2 keys, "
        "second half | Actual req/s |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for (name, pressure, seed), pair in pairs:
        if pair is None:
            continue
        for row in pair:
            capacity = int(row["effective_capacity_bytes"]) // int(row["chunk_bytes"])
            lines.append(
                f"| {name} | {pressure} | {seed} | {ARM_LABELS[row['backend']]} "
                f"| {row['previously_seen_chunks']} | {row['loaded_seen_misses']} "
                f"| {row['seen_misses']} | {fmt(fnum(row['stranded_ratio']))} "
                f"| {capacity} | {row['mean_dbsize_second_half']} | "
                f"{row['achieved_rate']} |"
            )
    lines += [
        "",
        "Stranded is the share of found requested chunks past a gap. "
        "Loaded misses use the issue's hit-based definition. "
        "Found misses use the leading available prefix.",
        "",
    ]
    return lines


def author_section(rows):
    lines = []
    lines.append("## Author seed reruns (original settings, seeds 1 and 2)")
    lines.append("")
    if not rows:
        lines.append("No author rerun rows are included in this report.")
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
    lines.append("Counts may vary across reruns.")
    lines.append("")
    return lines


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="results/matrix")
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
