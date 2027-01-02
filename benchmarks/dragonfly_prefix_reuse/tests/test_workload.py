# SPDX-License-Identifier: Apache-2.0
# Standard
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Third Party
import workload


def check_first_time_flags(trace):
    seen = set()
    for request in trace:
        assert request
        for ref in request:
            if ref.key in seen:
                assert not ref.first_time
            else:
                assert ref.first_time
                seen.add(ref.key)
    return seen


def test_all_workloads_generate():
    for name in workload.GENERATORS:
        trace = workload.generate(name, 0)
        assert len(trace) == 1200
        check_first_time_flags(trace)


def test_deterministic_per_seed():
    for name in workload.GENERATORS:
        a = workload.generate(name, 3)
        b = workload.generate(name, 3)
        assert [[(r.key, r.first_time) for r in req] for req in a] == [
            [(r.key, r.first_time) for r in req] for req in b
        ]


def test_different_seeds_differ():
    a = workload.generate("full_prefix", 0)
    b = workload.generate("full_prefix", 1)
    assert [r.key for r in a[0]] != [r.key for r in b[0]] or len(a) != len(b)


def test_full_prefix_requests_are_whole_docs():
    trace = workload.generate("full_prefix", 0)
    for request in trace:
        assert len(request) == workload.FULL_PREFIX_DOC_CHUNKS
        heads = {ref.key[0] for ref in request}
        assert len(heads) == 1
        assert [ref.key[1] for ref in request] == list(
            range(workload.FULL_PREFIX_DOC_CHUNKS)
        )


def test_shared_prefix_starts_with_system_chunks():
    trace = workload.generate("shared_prefix", 0)
    for request in trace:
        head = request[: workload.SHARED_PREFIX_CHUNKS]
        assert [ref.key for ref in head] == [
            ("sys", i) for i in range(workload.SHARED_PREFIX_CHUNKS)
        ]
        assert len(request) > workload.SHARED_PREFIX_CHUNKS


def test_middle_gap_scans_are_singletons():
    trace = workload.generate("middle_gap", 0)
    scans = [req for req in trace if req[0].key[0] == "scan"]
    assert scans
    for request in scans:
        assert len(request) == 1
        assert request[0].first_time


def test_trace_stats_consistency():
    for name in workload.GENERATORS:
        trace = workload.generate(name, 2)
        stats = workload.trace_stats(trace)
        assert stats["requests"] == len(trace)
        assert stats["first_time_refs"] == stats["distinct_chunks"]
        assert stats["repeat_refs"] == (stats["total_refs"] - stats["first_time_refs"])
        assert stats["distinct_chunks"] <= workload.working_set_chunks(name) + (
            stats["total_refs"] if name == "middle_gap" else 0
        )
