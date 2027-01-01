# NDS UAPI versions accepted by the libnds backend

The Ascend NDS backend declares eight kernel UAPI structs through `ctypes` in
`lmcache/v1/gpu_connector/gds_backends/_nds_libnds.py`. A field added, removed,
or reordered in the kernel header silently corrupts every later `nds_*` call,
so `driver_open` refuses a driver whose UAPI version is not listed in
`_KNOWN_NDS_UAPI_VERSIONS` (`_nds_libnds.py:115`, checked at `:290`).

`libnds` has no version of its own; it reports the driver's
`P2P_UAPI_VERSION`, which is `(MAJOR << 8) | MINOR`, back through
`nds_init_param.version`. On OLK-6.6 the library also rejects a driver mismatch
itself (`tools/lib/nds/file_p2p/nds_api.c:89`). The allow-list is therefore the
LMCache-side record of the versions whose `nds_api.h` was actually diffed
against the layouts this backend declares.

## Accepted versions

| Reported | Constant | Kernel branch shipping it | Driver UAPI header | `tools/lib/nds/file_p2p/nds_api.h` |
| --- | --- | --- | --- | --- |
| v0.1 | `0x0001` | openEuler 26.09 | [`include/uapi/linux/nds_p2p.h`](https://gitcode.com/openeuler/kernel/blob/openEuler-26.09/include/uapi/linux/nds_p2p.h) | matches |
| v0.10 | `0x000A` | OLK-6.6 (openEuler 24.03 SP5) | [`include/uapi/linux/p2p_dev_uapi.h`](https://gitcode.com/openeuler/kernel/blob/OLK-6.6/include/uapi/linux/p2p_dev_uapi.h) | matches |

`nds_api.h` lives at the same path in both branches — only the uapi header was
renamed — so the header-link column is what distinguishes the rows.

"Matches" above means identical declarations, not merely compatible ones: with
comments stripped, `nds_api.h` on `OLK-6.6` and on `openEuler-26.09` is the
same file byte for byte, and `TestStructLayout::test_struct_layouts`
(`tests/v1/gpu_connector/gds_backends/test_nds_libnds.py:683`) pins the
`sizeof` and field offsets of every struct the backend declares.

## Checking a new version

Diff the new branch's header against the last verified one, ignoring comments:

```bash
strip_comments() {
    python3 -c 'import re, sys
text = re.sub(r"/\*.*?\*/", "", sys.stdin.read(), flags=re.S)
text = re.sub(r"//[^\n]*", "", text)
print("\n".join(line.rstrip() for line in text.splitlines() if line.strip()))'
}

curl -s https://raw.githubusercontent.com/openeuler-mirror/kernel/OLK-6.6/tools/lib/nds/file_p2p/nds_api.h \
    | strip_comments > /tmp/verified_nds_api.h
curl -s https://raw.githubusercontent.com/openeuler-mirror/kernel/<branch>/tools/lib/nds/file_p2p/nds_api.h \
    | strip_comments > /tmp/candidate_nds_api.h
diff -u /tmp/verified_nds_api.h /tmp/candidate_nds_api.h
```

An empty diff means the constant can be appended to
`_KNOWN_NDS_UAPI_VERSIONS`: add a row to the table with the new header link and
an acceptance test next to `test_driver_open_accepts_sp5_uapi_v0_10`.

A non-empty diff means the layouts no longer agree. Extending the allow-list
alone would then pass the version check and corrupt transfers afterwards, so
the `ctypes` structs have to move behind a per-version table first.

## Scope

This table covers the open-time ABI agreement only. It says nothing about the
semantics of the completion event, which is tracked separately in #7436.
