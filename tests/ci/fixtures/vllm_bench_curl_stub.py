# SPDX-License-Identifier: Apache-2.0
"""Stand-in for the cache-hit requests made by the vllm_bench workload.

Warmup requests have no ``-o`` response file and are ignored. Replay requests
receive deterministic cache statistics and optionally append a retrieve log
line, allowing the replay state machine to be tested without a live server.
"""

# Standard
from pathlib import Path
import json
import os
import sys


def main() -> None:
    """Write a configured replay response and report HTTP 200."""
    args = sys.argv[1:]
    output = None
    for index, arg in enumerate(args):
        if arg == "-o" and index + 1 < len(args):
            output = Path(args[index + 1])
            break

    if output is not None and output.name in {
        "cold_response.json",
        "warm_response.json",
    }:
        side = output.name.removesuffix("_response.json")
        cold_tokens = int(os.environ.get("STUB_COLD_LMCACHE_TOKENS", "0"))
        warm_tokens = int(os.environ.get("STUB_WARM_LMCACHE_TOKENS", "10"))
        lmcache_tokens = cold_tokens if side == "cold" else warm_tokens
        stats = {
            "num_vllm_cached_tokens": 20,
            "num_lmcache_cached_tokens": lmcache_tokens,
            "num_lmcache_extra_cached_tokens": lmcache_tokens,
        }
        if os.environ.get("STUB_REPLAY_FAILURE_MODE") == "missing_stats":
            response = {"kv_transfer_params": {}}
        else:
            response = {"kv_transfer_params": {"cached_token_stats": stats}}
        output.write_text(json.dumps(response), encoding="utf-8")

        if (
            side == "warm"
            and os.environ.get("STUB_REPLAY_FAILURE_MODE") != "no_retrieve_log"
        ):
            log_path = os.environ.get("LMCACHE_LOG_FILE")
            if log_path:
                with open(log_path, "a", encoding="utf-8") as handle:
                    handle.write("Retrieved 10 tokens in 0.01 seconds\n")

    print(os.environ.get("STUB_CURL_HTTP_CODE", "200"), end="")


if __name__ == "__main__":
    main()
