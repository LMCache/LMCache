# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Finite document replay with separate priming and query reports."""

# Standard
from collections.abc import Callable
from contextlib import nullcontext
import argparse
import asyncio
import json
import random
import sys
import time

# Third Party
import pandas as pd

# First Party
from lmcache.cli.commands.bench.engine_bench.config import auto_detect_model
from lmcache.cli.commands.bench.engine_bench.request_sender import RequestSender
from lmcache.cli.commands.bench.engine_bench.runner import RequestRunner
from lmcache.cli.commands.bench.engine_bench.stats import RequestResult, StatsCollector


def _schedule(
    documents: list[str], args: argparse.Namespace
) -> tuple[list[str], list[bool]]:
    rng = random.Random(args.shuffle_seed)
    if args.repeat_mode == "interleave":
        prompts = [doc for doc in documents for _ in range(args.repeat_count)]
    else:
        prompts = documents * args.repeat_count
        if args.repeat_mode == "random":
            rng.shuffle(prompts)
        elif args.repeat_mode != "tile":
            raise ValueError("repeat mode must be random, tile, or interleave")
    mask = [False] * len(prompts)
    if args.hit_miss_ratio:
        hits, misses = map(int, args.hit_miss_ratio.split(":"))
        if min(hits, misses) < 0:
            raise ValueError("hit and miss counts must be nonnegative")
        for i, prompt in enumerate(prompts):
            if hits + misses and i % (hits + misses) >= hits:
                prompts[i] = f"{rng.randint(-10_000_000, 10_000_000)} {prompt}"
                mask[i] = True
    return prompts, mask


async def _phase(
    runner: RequestRunner,
    prompts: list[str],
    mask: list[bool],
    args: argparse.Namespace,
    write: Callable[[str], object],
) -> tuple[pd.DataFrame, float]:
    stats = StatsCollector()
    start = time.time()
    timer = time.monotonic()

    def record(result: RequestResult, text: str) -> None:
        index = int(result.request_id)
        if not result.successful:
            reason = result.error or "stream returned no content or output tokens"
            raise RuntimeError(f"Request {index} failed: {reason}")
        write(f"\nResponse of request {index}: {text}\n")
        stats.on_request_finished(result)

    await runner.batch(prompts, args.output_len, args.max_inflight_requests, record)
    duration = time.monotonic() - timer
    rows = [
        {
            "prompt_id": int(result.request_id),
            "request_start": result.submit_time - start,
            "ttft": result.ttft,
            "request_end": result.finish_time - start,
            "successful": result.successful,
            "ttft_time": result.submit_time - start + result.ttft,
            "is_miss": mask[int(result.request_id)],
        }
        for result in stats.get_all_results()
    ]
    return pd.DataFrame(rows).sort_values("prompt_id"), duration


def _visualize_results(warmup_df: pd.DataFrame, benchmark_df: pd.DataFrame) -> None:
    # Third Party
    import matplotlib.pyplot as plt

    def plot_bars(df: pd.DataFrame, title: str, filename: str) -> None:
        plt.figure(figsize=(12, 6))

        if "is_miss" in df.columns:
            is_miss = df["is_miss"]
        else:
            is_miss = pd.Series(False, index=df.index)

        hits = df[~is_miss]
        misses = df[is_miss]

        # Prefill: dark blue (hit), dark orange (miss)
        if not hits.empty:
            plt.barh(
                hits["prompt_id"],
                hits["ttft_time"] - hits["request_start"],
                left=hits["request_start"],
                color="darkblue",
                label="Loading",  # prefill hits
            )
        if not misses.empty:
            plt.barh(
                misses["prompt_id"],
                misses["ttft_time"] - misses["request_start"],
                left=misses["request_start"],
                color="darkorange",
                label="Compute",  # prefill misses
            )

        # Decode: light blue (hit), light orange (miss)
        if not hits.empty:
            plt.barh(
                hits["prompt_id"],
                hits["request_end"] - hits["ttft_time"],
                left=hits["ttft_time"],
                color="skyblue",
                label="Decoding after loading",
            )
        if not misses.empty:
            plt.barh(
                misses["prompt_id"],
                misses["request_end"] - misses["ttft_time"],
                left=misses["ttft_time"],
                color="pink",
                label="Decoding after compute",
            )

        plt.xlabel("Time (s)")
        plt.ylabel("Prompt ID")
        plt.legend()
        plt.tight_layout()
        plt.savefig(filename)
        plt.close()

    plot_bars(warmup_df, "Warmup Round", "warmup_round.png")
    plot_bars(benchmark_df, "Query Round", "query_round.png")


def _trimmed_mean(series: pd.Series, trim_fraction: float) -> float:
    """
    Exclude the smallest trim_fraction and largest trim_fraction and take mean
    of the rest. If trim_fraction <= 0, returns normal mean.
    """
    s = series.dropna()
    if len(s) == 0:
        return float("nan")
    if trim_fraction <= 0:
        return float(s.mean())

    if not (0.0 <= trim_fraction < 0.5):
        raise ValueError("--trim-fraction must be in [0, 0.5).")

    s = s.sort_values()
    n = len(s)
    k = int(n * trim_fraction)
    if n - 2 * k <= 0:
        return float(s.mean())
    return float(s.iloc[k : n - k].mean())


def _report(
    args: argparse.Namespace,
    warmup_df: pd.DataFrame,
    benchmark_df: pd.DataFrame,
    warmup_duration: float,
    query_duration: float,
) -> None:
    warmup_df.to_csv("warmup_round.csv", index=False)
    # The legacy query CSV places the miss flag before the TTFT timestamp.
    benchmark_df.to_csv(
        "query_round.csv",
        index=False,
        columns=[
            "prompt_id",
            "request_start",
            "ttft",
            "request_end",
            "successful",
            "is_miss",
            "ttft_time",
        ],
    )
    # Print results
    warmup_mean_ttft = _trimmed_mean(
        warmup_df.query("successful == True")["ttft"], args.trim_fraction
    )
    query_mean_ttft = _trimmed_mean(
        benchmark_df.query("successful == True")["ttft"], args.trim_fraction
    )
    warmup_success_count = warmup_df.query("successful == True").shape[0]
    query_success_count = benchmark_df.query("successful == True").shape[0]
    CSI = "\x1b["
    RESET = CSI + "0m"
    print(f"Warmup round mean TTFT: {warmup_mean_ttft:.3f}s")
    print(f"Warmup round time: {warmup_duration:.3f}s")
    print(f"Warmup round prompt count: {len(warmup_df)}")
    print(f"Warmup round successful prompt count: {warmup_success_count}")
    print(f"{CSI}36;1m\n=== BENCHMARK RESULTS ==={RESET}")
    print(f"{CSI}32mQuery round mean TTFT: {query_mean_ttft:.3f}s{RESET}")
    print(f"{CSI}33mQuery round time: {query_duration:.3f}s{RESET}")
    print(f"{CSI}35mQuery round prompt count: {len(benchmark_df)}{RESET}")
    print(f"{CSI}34mQuery round successful prompt count: {query_success_count}{RESET}")

    if args.visualize:
        _visualize_results(warmup_df, benchmark_df)

    if args.json_output:
        query_round_time_per_prompt = query_duration / len(benchmark_df)
        warmup_round_time_per_prompt = warmup_duration / len(warmup_df)
        summary = {
            "query_ttft_per_prompt": query_mean_ttft,
            "query_round_time_per_prompt": query_round_time_per_prompt,
            "warmup_round_time_per_prompt": warmup_round_time_per_prompt,
        }
        print(json.dumps(summary))


async def _replay(args: argparse.Namespace, sender: RequestSender) -> None:
    runner = RequestRunner(sender)
    try:
        documents = [
            f"{i} " + " ".join(["hi"] * args.document_length)
            for i in range(args.num_documents)
        ]
        prompts, mask = _schedule(documents, args)
        with (
            open(args.output, "a", encoding="utf-8")
            if args.output
            else nullcontext(sys.stdout)
        ) as stream:
            prewarm = [f"{i}xx" + " ".join(["hi"] * 1000) for i in range(5)]
            await _phase(runner, prewarm, [True] * 5, args, stream.write)
            stream.write("------warm up round------\n")
            warmup, warmup_duration = await _phase(
                runner, documents, [True] * len(documents), args, stream.write
            )
            stream.write("------query round------\n")
            await asyncio.sleep(max(0, args.sleep_time_after_warmup))
            query, query_duration = await _phase(
                runner, prompts, mask, args, stream.write
            )
        _report(args, warmup, query, warmup_duration, query_duration)
    finally:
        await sender.close()


def run(args: argparse.Namespace) -> None:
    """Replay parsed document options, writing per-round CSVs and the requested summary.

    Raises ValueError for invalid traffic settings and RuntimeError for failed requests.
    """
    if args.base_url and (args.host or args.port):
        raise ValueError("Cannot use --host/--port and --base-url together.")
    if (
        min(
            args.num_documents,
            args.repeat_count,
            args.max_inflight_requests,
            args.output_len,
        )
        < 1
    ):
        raise ValueError(
            "document, repeat, concurrency and output counts must be positive"
        )
    if not 0 <= args.trim_fraction < 0.5:
        raise ValueError("--trim-fraction must be in [0, 0.5).")
    url = args.base_url or f"http://{args.host or 'localhost'}:{args.port or 8000}/v1"
    model = auto_detect_model(url) if args.model == "auto" else args.model
    body: dict[str, object] = (
        {}
        if args.eos_token_id is None
        else {"logit_bias": {str(args.eos_token_id): -100}}
    )
    asyncio.run(
        _replay(
            args,
            RequestSender(
                url, model, completions_mode=args.completions, extra_body=body
            ),
        )
    )
