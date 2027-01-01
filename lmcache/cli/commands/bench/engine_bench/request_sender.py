# SPDX-License-Identifier: Apache-2.0
"""Async streaming request sender for ``lmcache bench engine``."""

# Standard
from collections.abc import Callable
import collections.abc
import os
import time

try:
    # Third Party
    from openai import AsyncOpenAI
except ModuleNotFoundError as exc:
    if exc.name != "openai":
        raise
    AsyncOpenAI = None  # type: ignore[assignment]

# First Party
from lmcache.cli.commands.bench.engine_bench.stats import RequestResult
from lmcache.v1.common.logging import init_logger

logger = init_logger(__name__)

# Callback signature: (result, response_text) -> None
OnFinishedCallback = Callable[[RequestResult, str], None]


def _normalize_url(engine_url: str) -> str:
    """Ensure *engine_url* has a scheme and ends with ``/v1``."""
    url = engine_url.rstrip("/")
    if not url.startswith(("http://", "https://")):
        url = f"http://{url}"
    if not url.endswith("/v1"):
        url += "/v1"
    return url


def _extract_content(chunk: object, completions_mode: bool) -> str:
    """Return non-empty text from a completion or chat streaming chunk.

    Chat chunks fall back to ``reasoning_content`` and then ``reasoning``
    when ``content`` is empty. Ported from Tensormesh-Benchmark
    ``streaming_utils.py``.

    Args:
        chunk: An OpenAI-compatible streaming response chunk.
        completions_mode: Whether the chunk uses the legacy completions API.

    Returns:
        The chunk's text, or an empty string when it contains no text.
    """
    choices = getattr(chunk, "choices", None)
    if not choices:
        return ""

    choice = choices[0]

    if completions_mode:
        text = getattr(choice, "text", None)
        return text if text is not None else ""

    # Chat mode: delta.content, with fallback for reasoning_content
    delta = getattr(choice, "delta", None)
    if delta is None:
        return ""
    content = getattr(delta, "content", None)
    if content:
        return content
    # Fallback for reasoning models
    for attr in ("reasoning_content", "reasoning"):
        fallback = getattr(delta, attr, None)
        if fallback:
            return fallback
    return ""


def _has_finish_reason(chunk: object) -> bool:
    """Return whether any choice in *chunk* carries a non-empty finish reason.

    Args:
        chunk: An OpenAI-compatible streaming response chunk.

    Returns:
        ``True`` if at least one choice reports a non-empty ``finish_reason``,
        ``False`` otherwise.
    """
    choices = getattr(chunk, "choices", None)
    return bool(choices) and any(
        bool(getattr(choice, "finish_reason", None)) for choice in choices
    )


class RequestSender:
    """Async streaming request sender for inference engines.

    Each ``send_request`` call is a self-contained coroutine.
    Concurrency is controlled externally by the workload module.
    """

    def __init__(
        self,
        engine_url: str,
        model: str,
        completions_mode: bool = False,
        on_finished: list[OnFinishedCallback] = [],  # noqa: B006
        ignore_eos: bool = False,
        extra_body: dict[str, object] = {},  # noqa: B006
    ) -> None:
        """Initialize the sender and its OpenAI client.

        Args:
            engine_url: Base URL of the inference engine.
            model: Model name sent with every request.
            completions_mode: Send legacy ``/completions`` requests instead
                of ``/chat/completions``.
            on_finished: Callbacks invoked when a request completes.  Copied,
                so later mutation of the caller's list has no effect.
            ignore_eos: Add vLLM's ``ignore_eos`` to every request body, so
                generation runs for the full ``max_tokens``.
            extra_body: Extra fields merged into every request body, for
                options the OpenAI client has no parameter for (notably
                ``chat_template_kwargs``).  Copied, and sent verbatim, so the
                caller owns their compatibility with the backend.

        Raises:
            RuntimeError: If the optional OpenAI dependency is unavailable.
        """
        self._model = model
        self._completions_mode = completions_mode
        self._on_finished = list(on_finished)
        self._ignore_eos = ignore_eos
        self._extra_body = dict(extra_body)

        if AsyncOpenAI is None:
            raise RuntimeError(
                "lmcache bench engine requires the optional 'openai' package. "
                "Install it with `pip install openai`."
            )

        base_url = _normalize_url(engine_url)
        api_key = os.getenv("OPENAI_API_KEY", "")
        if not api_key:
            api_key = "sk-dummy"
            logger.debug("API key source: default dummy key")
        else:
            logger.debug("API key source: OPENAI_API_KEY env var")

        self._client = AsyncOpenAI(
            base_url=base_url,
            api_key=api_key,
            timeout=None,
        )

    def add_on_finished_callback(self, callback: OnFinishedCallback) -> None:
        """Register a callback to be invoked when a request finishes."""
        self._on_finished.append(callback)

    async def send_request(
        self,
        request_id: str,
        messages: list[dict[str, str]],
        max_tokens: int = 128,
    ) -> RequestResult:
        """Send a single streaming request and return the result.

        Streams the response via SSE, measures TTFT from the first non-empty
        content or reasoning text, decode speed, and total latency. Extracts
        token counts from server usage reports, and marks the request as failed
        if the stream ends without a terminal ``finish_reason``.
        After collecting the result, invokes all registered
        ``on_finished`` callbacks.

        Args:
            request_id: Identifier included in the result and callbacks.
            messages: Chat messages, or the first message's content as the
                prompt in completions mode.
            max_tokens: Maximum number of output tokens requested.

        Returns:
            Token counts, timings, and success status for this request.
        """
        submit_time = time.time()
        first_token_time = 0.0
        first_chunk_time = 0.0
        tokens: list[str] = []
        num_input_tokens = 0
        num_output_tokens = 0
        saw_finish_reason = False

        try:
            response = await self._create_stream(messages, max_tokens)

            async for chunk in response:
                if not first_chunk_time:
                    first_chunk_time = time.time()

                # Extract usage from final chunk
                usage = getattr(chunk, "usage", None)
                if usage is not None:
                    pt = getattr(usage, "prompt_tokens", 0)
                    ct = getattr(usage, "completion_tokens", 0)
                    if pt:
                        num_input_tokens = pt
                    if ct:
                        num_output_tokens = ct

                if _has_finish_reason(chunk):
                    saw_finish_reason = True

                content = _extract_content(chunk, self._completions_mode)
                if content:
                    if not first_token_time:
                        first_token_time = time.time()
                    tokens.append(content)

            if not saw_finish_reason:
                raise RuntimeError(
                    "Stream ended before completion: no finish_reason received"
                )

            finish_time = time.time()
            if first_token_time == 0.0 and num_output_tokens > 0:
                # Empty-content stream (common with max_tokens=1, e.g. the
                # single token is EOS): use first chunk arrival as TTFT —
                # closer to engine prefill completion than finish_time.
                first_token_time = first_chunk_time or finish_time
            successful = first_token_time > 0.0
            ttft = (first_token_time - submit_time) if successful else -1.0
            request_latency = finish_time - submit_time
            decode_time = (finish_time - first_token_time) if successful else 0.0
            num_output = num_output_tokens if num_output_tokens > 0 else len(tokens)
            # decode_time starts at the first token, which prefill produced, so
            # it spans num_output - 1 tokens. One token has no decode phase.
            decode_speed = (
                (num_output - 1) / decode_time
                if num_output > 1 and decode_time > 0
                else 0.0
            )

            result = RequestResult(
                request_id=request_id,
                successful=successful,
                ttft=ttft,
                request_latency=request_latency,
                num_input_tokens=num_input_tokens,
                num_output_tokens=num_output,
                decode_speed=decode_speed,
                submit_time=submit_time,
                first_token_time=first_token_time,
                finish_time=finish_time,
                error="",
            )
            response_text = "".join(tokens)

        except Exception as e:
            finish_time = time.time()
            result = RequestResult(
                request_id=request_id,
                successful=False,
                ttft=-1.0,
                request_latency=finish_time - submit_time,
                num_input_tokens=0,
                num_output_tokens=0,
                decode_speed=0.0,
                submit_time=submit_time,
                first_token_time=0.0,
                finish_time=finish_time,
                error=str(e),
            )
            response_text = ""
            logger.debug(
                "Request %s failed: %s",
                request_id,
                e,
            )

        for cb in self._on_finished:
            cb(result, response_text)

        return result

    async def send_warmup_request(
        self,
        request_id: str,
        messages: list[dict[str, str]],
        max_tokens: int = 1,
    ) -> RequestResult:
        """Send a warmup request (``max_tokens=1`` by default)."""
        return await self.send_request(
            request_id,
            messages,
            max_tokens=max_tokens,
        )

    async def close(self) -> None:
        """Close the underlying HTTP client."""
        await self._client.close()

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    async def _create_stream(
        self,
        messages: list[dict[str, str]],
        max_tokens: int,
    ) -> collections.abc.AsyncIterator:
        """Dispatch the streaming API call (chat or completions).

        When ``ignore_eos`` is set on the sender, ``{"ignore_eos": true}`` is
        added to the request body (a vLLM sampling extension) so generation
        always runs for the full ``max_tokens`` instead of stopping at the
        model's EOS token. This makes decode-throughput numbers reproducible.

        The sender's ``extra_body`` fields are merged in alongside it, for
        request options the OpenAI client has no parameter for (notably
        ``chat_template_kwargs``).
        """
        # Attach extra_body only when something needs it; otherwise send the
        # plain request so no vLLM-specific field reaches non-vLLM backends.
        body: dict[str, object] = dict(self._extra_body)
        if self._ignore_eos:
            body["ignore_eos"] = True
        extra: dict[str, dict[str, object]] = {"extra_body": body} if body else {}
        if self._completions_mode:
            prompt = messages[0]["content"] if messages else ""
            return await self._client.completions.create(
                model=self._model,
                prompt=prompt,
                stream=True,
                max_tokens=max_tokens,
                temperature=0.0,
                stream_options={"include_usage": True},
                **extra,
            )
        return await self._client.chat.completions.create(
            model=self._model,
            messages=messages,
            stream=True,
            max_tokens=max_tokens,
            temperature=0.0,
            stream_options={"include_usage": True},
            **extra,
        )
