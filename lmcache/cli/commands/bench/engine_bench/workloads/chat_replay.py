# SPDX-License-Identifier: Apache-2.0
"""Synthetic and ShareGPT multi-user conversation replay."""

# Standard
from dataclasses import dataclass
from typing import Any
import argparse
import asyncio
import json
import logging
import time

# Third Party
import pandas as pd

# First Party
from lmcache.cli.commands.bench.engine_bench.request_sender import RequestSender
from lmcache.cli.commands.bench.engine_bench.runner import RequestRunner, run_schedule
from lmcache.cli.commands.bench.engine_bench.stats import RequestResult, StatsCollector
from lmcache.v1.common.logging import init_logger

logger = init_logger(__name__)


@dataclass
class WorkloadConfig:
    # Max number of users in the system concurrently
    num_users: int

    # Length of shared system prompt
    system_prompt_len: int

    # Length of the user-specific data
    user_info_len: int

    # Length of the answer in one round
    answer_len: int

    # Number of rounds in the conversation
    num_rounds: int

    # Overall QPS
    qps: float

    # Model name
    model: str

    # Whether to include user id in request header
    enable_user_id: bool

    # Whether strictly cap active sessions at num_users
    enforce_strict_concurrent_users: bool = False

    # Whether to disable ramp up during the uphill stage
    disable_ramp_up: bool = False


@dataclass
class UserConfig:
    # User id
    user_id: int

    # System prompt length
    system_prompt_len: int

    # Length of the user-specific data
    user_info_len: int

    # Answer length
    answer_len: int

    # Gap between two requests
    gap_between_requests: float

    # Num rounds
    num_rounds: int

    # Whether to include user id in request header
    enable_user_id: bool

    @staticmethod
    def new_user_config(user_id: int, workload_config: WorkloadConfig) -> "UserConfig":
        """Derive a user's turn interval and prompts from the workload config."""
        return UserConfig(
            user_id=user_id,
            system_prompt_len=workload_config.system_prompt_len,
            user_info_len=workload_config.user_info_len,
            answer_len=workload_config.answer_len,
            gap_between_requests=workload_config.num_users / workload_config.qps,
            num_rounds=workload_config.num_rounds,
            enable_user_id=workload_config.enable_user_id,
        )


class UserSession:
    def __init__(
        self,
        user_config: UserConfig,
        use_sharegpt: bool = False,
        sharegpt_data: dict[str, Any] | None = None,
    ) -> None:
        self.user_config = user_config
        self.last_request_time: float | None = None
        self.messages: list[dict[str, str]] = []
        self.question_id = 0
        self.use_sharegpt = use_sharegpt
        if self.use_sharegpt:
            assert sharegpt_data is not None
            turns = sharegpt_data["conversations"]
            # An odd transcript starts with an assistant message.
            self.turns = turns[len(turns) % 2 :]

        self.has_unfinished_request = False
        self.last_unfinished_log = 0.0

        self.stats = StatsCollector()
        self.finished = False

    def set_internal_state(self, offset: float, timestamp: float) -> None:
        """Tell the session is the 'offset' seconds after the start"""
        assert len(self.messages) == 0, (
            "Internal state should be set before the first request"
        )

        num_passed_questions = int(offset / self.user_config.gap_between_requests) + 1

        passed_time = (num_passed_questions - 1) * self.user_config.gap_between_requests

        self.last_request_time = timestamp - offset + passed_time
        self.question_id = num_passed_questions
        logger.debug(
            "Set internal state for user %d, question_id: %d, last_request_time: %s",
            self.user_config.user_id,
            self.question_id,
            self.last_request_time,
        )

    def step(self, timestamp: float, request_executor: RequestRunner | None) -> None:
        """Submit the next user turn when its interval and prior answer permit."""
        if (
            self.question_id >= self.user_config.num_rounds
            and not self.has_unfinished_request
        ):
            self.finished = True
            return

        if self.last_request_time is None:
            self._launch_new_request(timestamp, request_executor)
            return

        if timestamp - self.last_request_time >= self.user_config.gap_between_requests:
            if self.has_unfinished_request:
                if timestamp - self.last_unfinished_log > 10:
                    logger.warning(
                        "User %d has an unfinished request and unable to fit the QPS "
                        "requirement.",
                        self.user_config.user_id,
                    )
                    self.last_unfinished_log = timestamp
                return

            self._launch_new_request(timestamp, request_executor)
            return

    def summary(self) -> pd.DataFrame:
        """Return completed turns in submission order with token counts and timings."""
        df = pd.DataFrame()
        results = self.stats.get_all_results()
        df["prompt_tokens"] = [r.num_input_tokens for r in results]
        df["generation_tokens"] = [r.num_output_tokens for r in results]
        df["ttft"] = [r.ttft for r in results]
        df["generation_time"] = [r.finish_time - r.first_token_time for r in results]
        df["user_id"] = self.user_config.user_id
        df["question_id"] = range(1, len(results) + 1)
        df["launch_time"] = [r.submit_time for r in results]
        df["finish_time"] = [r.finish_time for r in results]
        return df

    def _build_system_prompt(self) -> str:
        def gen_dummy_text(length: int) -> str:
            return " ".join(["hi"] * length)

        dummy_text_sys = gen_dummy_text(self.user_config.system_prompt_len)
        dummy_text_user = gen_dummy_text(self.user_config.user_info_len)
        system_prompt = (
            f"Hi, here's some system prompt: {dummy_text_sys}."
            + f"For user {self.user_config.user_id}, "
            + f"here are some other context: {dummy_text_user}."
        )
        return system_prompt

    def _build_new_question(self) -> str:
        self.question_id += 1
        return (
            f"Here's question #{self.question_id}: can you tell me "
            + "a new long story with a happy ending?"
        )

    def _launch_new_request(
        self, timestamp: float, request_executor: RequestRunner | None
    ) -> None:
        max_tokens = self.user_config.answer_len
        if self.use_sharegpt:
            index = 2 * self.question_id
            prompt = self.turns[index]["value"]
            max_tokens = min(max_tokens, self.turns[index + 1]["num_tokens"])
            self.question_id += 1
        else:
            prompt = self._build_new_question()
        if len(self.messages) == 0:
            prompt = self._build_system_prompt() + prompt
        self.messages.append({"role": "user", "content": prompt})
        logger.debug(
            "User %d issues request %d", self.user_config.user_id, self.question_id
        )
        if request_executor is not None:
            request_executor.submit(
                f"user{self.user_config.user_id}_q{self.question_id}",
                self.messages,
                max_tokens,
                self._on_request_finished,
                headers={"x-user-id": str(self.user_config.user_id)}
                if self.user_config.enable_user_id
                else None,
            )
            self.has_unfinished_request = True
        else:  # dry-run
            self.messages.append({"role": "assistant", "content": ""})
            self.has_unfinished_request = False
        self.last_request_time = timestamp

    def _on_request_finished(self, response: RequestResult, text: str) -> None:
        if not response.successful:
            raise RuntimeError(
                f"Request {response.request_id} failed: {response.error}"
            )
        self.messages.append({"role": "assistant", "content": text})
        self.has_unfinished_request = False
        logger.debug(
            "User %d finished one request. Prompt tokens: %d, generation tokens: %d",
            self.user_config.user_id,
            response.num_input_tokens,
            response.num_output_tokens,
        )
        self.stats.on_request_finished(response)


class UserSessionManager:
    def __init__(
        self,
        workload_config: WorkloadConfig,
        init_user_id: int = 0,
        use_sharegpt: bool = False,
    ) -> None:
        self.workload_config = workload_config
        self.sessions: list[UserSession] = []

        gap_between_requests_per_user = workload_config.num_users / workload_config.qps
        session_alive_time = gap_between_requests_per_user * (
            workload_config.num_rounds - 1
        )
        # Each arriving session contributes all its turns, including its first.
        self.gap_between_users = workload_config.num_rounds / workload_config.qps
        self.ramp_up_time = workload_config.num_users * self.gap_between_users

        logger.info(
            "Gap between users: %s secs.\n"
            "Gap between user reqs: %s secs.\n"
            "Expected length of user session: %s secs.",
            self.gap_between_users,
            gap_between_requests_per_user,
            session_alive_time,
        )

        self.user_id = init_user_id
        self.last_user_join = 0.0
        self.session_summaries: list[pd.DataFrame] = []
        self.start_time: float | None = None

        self.need_ramp_up = not workload_config.disable_ramp_up

        self.use_sharegpt = use_sharegpt
        if self.use_sharegpt:
            self._load_sharegpt_data()

        self.enforce_strict_concurrent_users = (
            workload_config.enforce_strict_concurrent_users
        )

    def step(self, timestamp: float, executor: RequestRunner | None) -> None:
        """Advance session arrivals and submit due turns at the given timestamp."""
        if self.need_ramp_up:
            self._ramp_up(timestamp, self.ramp_up_time)

        if self.start_time is None:
            self.start_time = timestamp

        for session in self.sessions:
            session.step(timestamp, executor)
        self._remove_finished_sessions()

        if self._can_join_user(timestamp):
            session = self._create_user_session()
            self.last_user_join = timestamp
            session.step(timestamp, executor)
            logger.info(
                "Joined a new user %d, now active users: %d",
                self.user_id,
                len(self.sessions),
            )

    @staticmethod
    def process_summary(
        df: pd.DataFrame,
        start_time: float | None = None,
        end_time: float | None = None,
        pending_queries: int = 0,
        config_qps: float | None = None,
    ) -> pd.DataFrame:
        """Print rates for the time window and return its completed requests."""
        if start_time is not None and end_time is not None:
            launched_queries = (
                df["launch_time"].between(start_time, end_time, inclusive="left").sum()
            )
            df = df[df["finish_time"].between(start_time, end_time, inclusive="left")]
        else:
            launched_queries = len(df)

        logger.debug(
            "Launched queries: %d, pending queries: %d, finished queries: %d",
            launched_queries,
            pending_queries,
            len(df),
        )

        if config_qps is None:
            config_qps = 0.0

        if start_time is None:
            start_time = df["launch_time"].min()
        if end_time is None:
            end_time = df["finish_time"].max()
        total_time = end_time - start_time

        actual_qps = launched_queries / total_time

        total_finished_requests = len(df)
        finished_qps = total_finished_requests / total_time

        total_prompt_tokens = df["prompt_tokens"].sum()
        total_generation_tokens = df["generation_tokens"].sum()
        average_prefill_speed = total_prompt_tokens / total_time
        average_generation_speed = total_generation_tokens / total_time
        average_generation_speed_per_request = (
            df["generation_tokens"] / df["generation_time"]
        ).mean()
        average_ttft = df["ttft"].mean()
        logger.info("Calculating performance summary")
        print("\n")
        print("==================== Performance summary ======================")
        print(f"  \033[33mConfig QPS: \033[32m{config_qps:.4f} reqs/s\033[0m\n")
        print(f"  \033[33mActual QPS: \033[32m{actual_qps:.4f} reqs/s\033[0m\n")

        print(f"  \033[33mProcessing speed: \033[32m{finished_qps:.4f} reqs/s\033[0m\n")

        print(f"  \033[33mRequests on-the-fly: {pending_queries}\033[0m\n")

        print(
            "  \033[33mInput tokens per second: "
            f"\033[32m{average_prefill_speed:.4f} tokens/s\033[0m\n"
        )

        print(
            "  \033[33mOutput tokens per second: "
            f"\033[32m{average_generation_speed:.4f} tokens/s\033[0m\n"
        )

        print(
            "  \033[33mAverage generation throughput (per request): "
            f"\033[32m{average_generation_speed_per_request:.4f} "
            "tokens/req/s\033[0m\n"
        )

        print(f"  \033[33mAverage TTFT: \033[32m{average_ttft:.4f}s\033[0m\n")

        print(f"Time range: {start_time} - {end_time} ({total_time:.2f}s)")

        print("===============================================================")
        print("\n")
        return df

    def summary(self, start_time: float, end_time: float) -> pd.DataFrame:
        """Report turns completed between the two wall-clock timestamps in seconds."""
        if len(self.session_summaries) == 0 and len(self.sessions) == 0:
            return pd.DataFrame()

        frames = self.session_summaries + [s.summary() for s in self.sessions]
        # Include in-flight submissions in their launch window only. Missing
        # finish times exclude these rows from completion metrics and CSVs.
        pending = [
            s.last_request_time for s in self.sessions if s.has_unfinished_request
        ]
        if pending:
            frames.append(pd.DataFrame({"launch_time": pending}))
        df = pd.concat(frames)
        assert self.start_time is not None
        start_time = max(self.start_time, start_time)
        return self.process_summary(
            df, start_time, end_time, len(pending), self.workload_config.qps
        )

    def _load_sharegpt_data(self) -> None:
        with open("ShareGPT.json", "r", encoding="utf-8") as file:
            self.sharegpt_data = json.load(file)
        self.sharegpt_data = [
            session
            for session in self.sharegpt_data
            if session["num_round"] == len(session["conversations"])
            and session["num_round"] // 2 >= self.workload_config.num_rounds
        ]
        if len(self.sharegpt_data) < self.workload_config.num_users:
            raise ValueError(
                "Insufficient complete ShareGPT conversations. Reduce --num-users "
                "or --num-rounds, or regenerate ShareGPT.json."
            )

    def _ramp_up(self, timestamp: float, ramp_up_time: float) -> None:
        for i in range(self.workload_config.num_users):
            new_session = self._create_user_session()
            offset = ramp_up_time - i * self.gap_between_users
            if offset < 0:
                break
            new_session.set_internal_state(offset, timestamp)
        self.need_ramp_up = False

    def _create_user_session(self) -> UserSession:
        self.user_id += 1
        user_config = UserConfig.new_user_config(self.user_id, self.workload_config)
        if self.use_sharegpt:
            user_session = UserSession(
                user_config,
                self.use_sharegpt,
                self.sharegpt_data[self.user_id % len(self.sharegpt_data)],
            )
        else:
            user_session = UserSession(user_config, self.use_sharegpt)
        self.sessions.append(user_session)
        return user_session

    def _remove_finished_sessions(self) -> None:
        sessions_to_remove = [s for s in self.sessions if s.finished]
        if len(sessions_to_remove) > 0:
            logger.info(
                "Removing %d finished sessions, now active users: %d",
                len(sessions_to_remove),
                len(self.sessions) - len(sessions_to_remove),
            )
            for session in sessions_to_remove:
                self.session_summaries.append(session.summary())
        self.sessions = [s for s in self.sessions if not s.finished]

    def _can_join_user(self, timestamp: float) -> bool:
        if timestamp - self.last_user_join < self.gap_between_users:
            return False

        if (
            self.enforce_strict_concurrent_users
            and len(self.sessions) >= self.workload_config.num_users
        ):
            return False
        return True


def process_output(filename: str) -> None:
    """Print the existing performance summary for the request CSV at filename."""
    UserSessionManager.process_summary(pd.read_csv(filename), pending_queries=0)


async def _replay(args: argparse.Namespace, manager: UserSessionManager) -> None:
    sender = None if args.dry_run else RequestSender(args.base_url, args.model)
    runner = RequestRunner(sender) if sender is not None else None

    def check_warmup(result: RequestResult, text: str) -> None:
        if not result.successful:
            raise RuntimeError(f"Warmup request failed: {result.error}")

    last_summary_time: float

    async def step(elapsed: float) -> float:
        nonlocal last_summary_time
        now = time.time()
        if args.time is not None and elapsed >= args.time:
            return -1.0
        if runner is not None:
            runner.check_errors()
        manager.step(now, runner)
        if now - last_summary_time >= args.log_interval:
            manager.summary(last_summary_time, now)
            last_summary_time = now
        # Bound polling for blocked turns, but wake on time for new arrivals.
        interval = min(0.1, 1.0 / args.qps)
        next_arrival = manager.last_user_join + manager.gap_between_users
        if next_arrival > now:
            interval = min(interval, next_arrival - now)
        for session in manager.sessions:
            if session.has_unfinished_request:
                continue
            assert session.last_request_time is not None
            due = session.last_request_time + session.user_config.gap_between_requests
            interval = min(interval, max(0.0, due - now))
        deadline = elapsed + interval
        return min(deadline, args.time) if args.time is not None else deadline

    try:
        if runner is not None:
            prompts = (
                f"WARMUP: Hi, I'm user {i}. Here are some text: {'hi ' * 100}."
                for i in range(10)
            )
            await runner.batch(prompts, 100, 10, check_warmup)
        last_summary_time = time.time()
        try:
            await run_schedule(step)
        finally:
            if runner is not None:
                await runner.drain()
            manager.summary(0, time.time()).to_csv(args.output, index=False)
    finally:
        if sender is not None:
            await sender.close()


def run(args: argparse.Namespace) -> None:
    """Run parsed multi-user benchmark options and write its per-turn CSV.

    Raises ValueError for invalid traffic settings and RuntimeError on stream failure.
    """
    if args.verbose:
        logger.setLevel(logging.DEBUG)
    if min(args.num_users, args.num_rounds, args.qps, args.answer_len) <= 0:
        raise ValueError(
            "users, rounds, request rate and answer length must be positive"
        )
    config = WorkloadConfig(
        num_users=args.num_users,
        system_prompt_len=args.shared_system_prompt,
        user_info_len=args.user_history_prompt,
        answer_len=args.answer_len,
        num_rounds=args.num_rounds,
        qps=args.qps,
        model=args.model,
        enable_user_id=args.request_with_user_id,
        enforce_strict_concurrent_users=args.enforce_strict_concurrent_users,
        disable_ramp_up=args.disable_ramp_up,
    )
    manager = UserSessionManager(
        config, init_user_id=args.init_user_id, use_sharegpt=args.sharegpt
    )
    asyncio.run(_replay(args, manager))
