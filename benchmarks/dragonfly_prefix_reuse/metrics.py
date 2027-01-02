# SPDX-License-Identifier: Apache-2.0
def empty_record():
    return {
        "n_chunks": 0,
        "previously_seen": 0,
        "found_leading": 0,
        "found_total": 0,
        "hit": 0,
    }


def record_request(n_chunks, previously_seen, found_leading, found_total, hit=None):
    if hit is None:
        hit = found_leading
    if not 0 <= hit <= found_leading <= found_total <= previously_seen <= n_chunks:
        raise ValueError("inconsistent hit, found, seen or request counts")
    return {
        "n_chunks": n_chunks,
        "previously_seen": previously_seen,
        "found_leading": found_leading,
        "found_total": found_total,
        "hit": hit,
    }


def compute_run_metrics(records):
    total_requests = len(records)
    previously_seen = sum(r["previously_seen"] for r in records)
    reusable = sum(r["found_leading"] for r in records)
    unusable = sum(r["found_total"] - r["found_leading"] for r in records)
    resident_requested = sum(r["found_total"] for r in records)
    misses = sum(r["n_chunks"] - r["found_leading"] for r in records)
    seen_misses = previously_seen - reusable
    reuse_rate = None
    if previously_seen > 0:
        reuse_rate = reusable / previously_seen
    stranded_ratio = None
    if resident_requested > 0:
        stranded_ratio = unusable / resident_requested
    loaded = sum(r["hit"] for r in records)
    return {
        "loaded_prefix_chunks": loaded,
        "loaded_seen_misses": previously_seen - loaded,
        "found_not_loaded_prefix_chunks": reusable - loaded,
        "total_requests": total_requests,
        "previously_seen_chunks": previously_seen,
        "reusable_prefix_chunks": reusable,
        "stored_but_unusable_chunks": unusable,
        "resident_requested_chunks": resident_requested,
        "cache_misses": misses,
        "seen_misses": seen_misses,
        "reuse_rate": reuse_rate,
        "stranded_ratio": stranded_ratio,
    }


def finalize_row(base, records, extra):
    row = dict(base)
    row.update(compute_run_metrics(records))
    row.update(extra)
    return row


CSV_FIELDS = [
    "backend",
    "workload",
    "seed",
    "pressure",
    "effective_capacity_bytes",
    "request_rate",
    "achieved_rate",
    "total_requests",
    "previously_seen_chunks",
    "reusable_prefix_chunks",
    "stored_but_unusable_chunks",
    "resident_requested_chunks",
    "cache_misses",
    "seen_misses",
    "reuse_rate",
    "stranded_ratio",
    "loaded_prefix_chunks",
    "loaded_seen_misses",
    "found_not_loaded_prefix_chunks",
    "distinct_stored_absent_at_end",
    "distinct_chunks",
    "target_ratio",
    "capacity_ratio",
    "chunk_bytes",
    "maxmemory_mb",
    "peak_dbsize",
    "final_dbsize",
    "mean_dbsize_second_half",
    "peak_l1_bytes",
    "max_schedule_lag_ms",
    "peak_memory_bytes",
]
