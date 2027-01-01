# SPDX-License-Identifier: Apache-2.0
"""Tests for bench engine request sender."""

# Standard
from collections.abc import AsyncIterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from unittest.mock import AsyncMock, MagicMock, patch
import json
import os

# Third Party
from openai.types import Completion, CompletionUsage
from openai.types.chat import ChatCompletionChunk
from openai.types.chat.chat_completion_chunk import Choice, ChoiceDelta
from openai.types.completion_choice import CompletionChoice
import pytest

# First Party
from lmcache.cli.commands.bench.engine_bench.request_sender import (
    RequestSender,
    _extract_content,
    _normalize_url,
)
from lmcache.cli.commands.bench.engine_bench.stats import RequestResult, StatsCollector

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_chat_chunk(
    content: str = "",
    usage: CompletionUsage | None = None,
    finish_reason: str | None = None,
) -> ChatCompletionChunk:
    """Build a minimal ``ChatCompletionChunk``."""
    choices = []
    if content or finish_reason is not None:
        choices.append(
            Choice.model_construct(
                delta=ChoiceDelta(content=content or None),
                index=0,
                finish_reason=finish_reason,
            )
        )
    return ChatCompletionChunk.model_construct(
        id="chunk-1",
        choices=choices,
        created=0,
        model="test-model",
        object="chat.completion.chunk",
        usage=usage,
    )


def _make_completions_chunk(
    text: str = "",
    usage: CompletionUsage | None = None,
    finish_reason: str | None = None,
) -> Completion:
    """Build a minimal ``Completion`` chunk."""
    choices = []
    if text or finish_reason is not None:
        choices.append(
            CompletionChoice.model_construct(
                text=text,
                index=0,
                finish_reason=finish_reason,
            )
        )
    return Completion.model_construct(
        id="cmpl-1",
        choices=choices,
        created=0,
        model="test-model",
        object="text_completion",
        usage=usage,
    )


async def _fake_stream(chunks):
    """Async generator yielding chunks."""
    for chunk in chunks:
        yield chunk


async def _timed_stream(
    chunks: list[ChatCompletionChunk], clock: MagicMock
) -> AsyncIterator[ChatCompletionChunk]:
    """Yield chunks one second apart, then end the response a second later."""
    for index, chunk in enumerate(chunks, start=1):
        clock.return_value = 10.0 + index
        yield chunk
    clock.return_value = 11.0 + len(chunks)


async def _error_stream(chunks, error_after: int = 1):
    """Async generator that raises after yielding some chunks."""
    for i, chunk in enumerate(chunks):
        if i >= error_after:
            raise RuntimeError("stream interrupted")
        yield chunk


def _usage(prompt: int = 100, completion: int = 2) -> CompletionUsage:
    return CompletionUsage(
        prompt_tokens=prompt,
        completion_tokens=completion,
        total_tokens=prompt + completion,
    )


# ---------------------------------------------------------------------------
# _extract_content
# ---------------------------------------------------------------------------


class TestExtractContent:
    def test_chat_content(self) -> None:
        chunk = _make_chat_chunk(content="hello")
        assert _extract_content(chunk, completions_mode=False) == "hello"

    def test_chat_no_choices(self) -> None:
        chunk = _make_chat_chunk()  # no content → empty choices
        assert _extract_content(chunk, completions_mode=False) == ""

    def test_chat_none_content(self) -> None:
        chunk = ChatCompletionChunk(
            id="c1",
            choices=[Choice(delta=ChoiceDelta(content=None), index=0)],
            created=0,
            model="m",
            object="chat.completion.chunk",
        )
        assert _extract_content(chunk, completions_mode=False) == ""

    def test_completions_text(self) -> None:
        chunk = _make_completions_chunk(text="world")
        assert _extract_content(chunk, completions_mode=True) == "world"

    def test_completions_no_choices(self) -> None:
        chunk = _make_completions_chunk()  # no text → empty choices
        assert _extract_content(chunk, completions_mode=True) == ""


# ---------------------------------------------------------------------------
# _normalize_url
# ---------------------------------------------------------------------------


class TestNormalizeUrl:
    def test_appends_v1(self) -> None:
        assert _normalize_url("http://localhost:8000") == ("http://localhost:8000/v1")

    def test_keeps_existing_v1(self) -> None:
        assert _normalize_url("http://localhost:8000/v1") == (
            "http://localhost:8000/v1"
        )

    def test_strips_trailing_slash(self) -> None:
        assert _normalize_url("http://localhost:8000/") == ("http://localhost:8000/v1")


# ---------------------------------------------------------------------------
# RequestSender — construction
# ---------------------------------------------------------------------------


class TestRequestSenderInit:
    @patch(
        "lmcache.cli.commands.bench.engine_bench.request_sender.AsyncOpenAI",
    )
    def test_default_api_key(self, mock_openai_cls) -> None:
        env = os.environ.copy()
        env.pop("OPENAI_API_KEY", None)
        with patch.dict(os.environ, env, clear=True):
            RequestSender("http://localhost:8000", "test-model")
        _, kwargs = mock_openai_cls.call_args
        assert kwargs["api_key"] == "sk-dummy"

    @patch(
        "lmcache.cli.commands.bench.engine_bench.request_sender.AsyncOpenAI",
    )
    def test_env_api_key(self, mock_openai_cls) -> None:
        with patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test"}):
            RequestSender("http://localhost:8000", "test-model")
        _, kwargs = mock_openai_cls.call_args
        assert kwargs["api_key"] == "sk-test"

    @patch(
        "lmcache.cli.commands.bench.engine_bench.request_sender.AsyncOpenAI",
    )
    def test_url_normalization(self, mock_openai_cls) -> None:
        RequestSender("http://localhost:8000", "test-model")
        _, kwargs = mock_openai_cls.call_args
        assert kwargs["base_url"] == "http://localhost:8000/v1"

    @patch(
        "lmcache.cli.commands.bench.engine_bench.request_sender.AsyncOpenAI",
        None,
    )
    def test_missing_openai_is_actionable(self) -> None:
        with pytest.raises(RuntimeError, match="pip install openai"):
            RequestSender("http://localhost:8000", "test-model")


# ---------------------------------------------------------------------------
# RequestSender — send_request (chat mode)
# ---------------------------------------------------------------------------


class TestRequestSenderSendRequest:
    @pytest.mark.asyncio
    @patch(
        "lmcache.cli.commands.bench.engine_bench.request_sender.AsyncOpenAI",
    )
    async def test_successful_chat_request(self, mock_openai_cls) -> None:
        chunks = [
            _make_chat_chunk(content="Hello"),
            _make_chat_chunk(content=" world", finish_reason="stop"),
            _make_chat_chunk(usage=_usage(prompt=100, completion=2)),
        ]
        mock_client = MagicMock()
        mock_openai_cls.return_value = mock_client
        mock_client.chat.completions.create = AsyncMock(
            return_value=_fake_stream(chunks)
        )

        sender = RequestSender("http://localhost:8000", "test-model")
        result = await sender.send_request("req_0", [{"role": "user", "content": "Hi"}])

        assert result.successful is True
        assert result.error == ""
        assert result.ttft > 0
        assert result.request_latency > 0
        assert result.num_input_tokens == 100
        assert result.num_output_tokens == 2
        assert result.decode_speed > 0
        assert result.submit_time < result.first_token_time < result.finish_time

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "delta",
        [
            {"content": "", "reasoning_content": "Thinking"},
            {"content": None, "reasoning_content": "Thinking"},
            {"content": "", "reasoning": "Thinking"},
            {"content": None, "reasoning": "Thinking"},
            {"content": None, "reasoning_content": "", "reasoning": "Thinking"},
        ],
    )
    @patch("lmcache.cli.commands.bench.engine_bench.request_sender.time.time")
    @patch("lmcache.cli.commands.bench.engine_bench.request_sender.AsyncOpenAI")
    async def test_reasoning_starts_ttft_and_reaches_callback(
        self,
        mock_openai_cls: MagicMock,
        clock: MagicMock,
        delta: dict[str, str | None],
    ) -> None:
        """Reasoning is generated output even when delta.content is empty."""
        chunks = [
            ChatCompletionChunk(
                id="c1",
                choices=[Choice(delta=ChoiceDelta(role="assistant"), index=0)],
                created=0,
                model="m",
                object="chat.completion.chunk",
            ),
            ChatCompletionChunk(
                id="c1",
                choices=[Choice(delta=ChoiceDelta(**delta), index=0)],
                created=0,
                model="m",
                object="chat.completion.chunk",
            ),
            _make_chat_chunk(content="Answer", finish_reason="stop"),
            _make_chat_chunk(usage=_usage(prompt=10, completion=2)),
        ]
        mock_client = MagicMock()
        mock_openai_cls.return_value = mock_client
        mock_client.chat.completions.create = AsyncMock(
            return_value=_timed_stream(chunks, clock)
        )
        callback = MagicMock()
        sender = RequestSender("http://localhost:8000", "m", on_finished=[callback])
        clock.return_value = 10.0

        result = await sender.send_request("r1", [{"role": "user", "content": "Hi"}])

        assert result.successful is True
        assert result.first_token_time == 12.0
        assert result.ttft == 2.0
        assert result.num_output_tokens == 2
        callback.assert_called_once_with(result, "ThinkingAnswer")

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("completion_tokens", "expected_speed"), [(1, 0.0), (3, 1.0)]
    )
    @patch(
        "lmcache.cli.commands.bench.engine_bench.request_sender.time.time",
    )
    @patch(
        "lmcache.cli.commands.bench.engine_bench.request_sender.AsyncOpenAI",
    )
    async def test_decode_speed_excludes_the_first_token(
        self,
        mock_openai_cls: MagicMock,
        clock: MagicMock,
        completion_tokens: int,
        expected_speed: float,
    ) -> None:
        """The first token is part of TTFT, so N tokens have N - 1 decode steps."""
        # First token at 11 s, stream finished at 13 s.
        chunks = [
            _make_chat_chunk(content="Hello", finish_reason="stop"),
            _make_chat_chunk(usage=_usage(prompt=10, completion=completion_tokens)),
        ]
        mock_client = MagicMock()
        mock_openai_cls.return_value = mock_client
        mock_client.chat.completions.create = AsyncMock(
            return_value=_timed_stream(chunks, clock)
        )
        sender = RequestSender("http://localhost:8000", "m")
        clock.return_value = 10.0

        result = await sender.send_request("r1", [{"role": "user", "content": "Hi"}])

        assert result.successful is True
        assert result.ttft == 1.0
        assert result.num_output_tokens == completion_tokens
        assert result.decode_speed == pytest.approx(expected_speed)

    @pytest.mark.asyncio
    @patch(
        "lmcache.cli.commands.bench.engine_bench.request_sender.AsyncOpenAI",
    )
    async def test_ignore_eos_adds_extra_body(self, mock_openai_cls) -> None:
        chunks = [
            _make_chat_chunk(finish_reason="stop"),
            _make_chat_chunk(usage=_usage(prompt=10, completion=1)),
        ]
        mock_client = MagicMock()
        mock_openai_cls.return_value = mock_client
        mock_client.chat.completions.create = AsyncMock(
            return_value=_fake_stream(chunks)
        )

        sender = RequestSender("http://localhost:8000", "test-model", ignore_eos=True)
        await sender.send_request("req_0", [{"role": "user", "content": "Hi"}])

        _, kwargs = mock_client.chat.completions.create.call_args
        assert kwargs["extra_body"] == {"ignore_eos": True}

    @pytest.mark.asyncio
    @patch(
        "lmcache.cli.commands.bench.engine_bench.request_sender.AsyncOpenAI",
    )
    async def test_default_omits_extra_body(self, mock_openai_cls) -> None:
        chunks = [
            _make_chat_chunk(finish_reason="stop"),
            _make_chat_chunk(usage=_usage(prompt=10, completion=1)),
        ]
        mock_client = MagicMock()
        mock_openai_cls.return_value = mock_client
        mock_client.chat.completions.create = AsyncMock(
            return_value=_fake_stream(chunks)
        )

        sender = RequestSender("http://localhost:8000", "test-model")
        await sender.send_request("req_0", [{"role": "user", "content": "Hi"}])

        _, kwargs = mock_client.chat.completions.create.call_args
        assert "extra_body" not in kwargs

    @pytest.mark.asyncio
    @patch(
        "lmcache.cli.commands.bench.engine_bench.request_sender.AsyncOpenAI",
    )
    async def test_extra_body_is_forwarded(self, mock_openai_cls) -> None:
        """Chat-template variables have no OpenAI client parameter."""
        chunks = [
            _make_chat_chunk(finish_reason="stop"),
            _make_chat_chunk(usage=_usage(prompt=10, completion=1)),
        ]
        mock_client = MagicMock()
        mock_openai_cls.return_value = mock_client
        mock_client.chat.completions.create = AsyncMock(
            return_value=_fake_stream(chunks)
        )

        sender = RequestSender(
            "http://localhost:8000",
            "test-model",
            extra_body={"chat_template_kwargs": {"reasoning_effort": "high"}},
        )
        await sender.send_request("req_0", [{"role": "user", "content": "Hi"}])

        _, kwargs = mock_client.chat.completions.create.call_args
        assert kwargs["extra_body"] == {
            "chat_template_kwargs": {"reasoning_effort": "high"}
        }

    @pytest.mark.asyncio
    @patch(
        "lmcache.cli.commands.bench.engine_bench.request_sender.AsyncOpenAI",
    )
    async def test_extra_body_merges_with_ignore_eos(self, mock_openai_cls) -> None:
        chunks = [
            _make_chat_chunk(finish_reason="stop"),
            _make_chat_chunk(usage=_usage(prompt=10, completion=1)),
        ]
        mock_client = MagicMock()
        mock_openai_cls.return_value = mock_client
        mock_client.chat.completions.create = AsyncMock(
            return_value=_fake_stream(chunks)
        )

        sender = RequestSender(
            "http://localhost:8000",
            "test-model",
            ignore_eos=True,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        await sender.send_request("req_0", [{"role": "user", "content": "Hi"}])

        _, kwargs = mock_client.chat.completions.create.call_args
        assert kwargs["extra_body"] == {
            "chat_template_kwargs": {"enable_thinking": False},
            "ignore_eos": True,
        }

    @pytest.mark.asyncio
    @patch(
        "lmcache.cli.commands.bench.engine_bench.request_sender.AsyncOpenAI",
    )
    async def test_extra_body_is_copied_at_construction(self, mock_openai_cls) -> None:
        """A later mutation of the caller's dict must not change requests."""
        chunks = [
            _make_chat_chunk(finish_reason="stop"),
            _make_chat_chunk(usage=_usage(prompt=10, completion=1)),
        ]
        mock_client = MagicMock()
        mock_openai_cls.return_value = mock_client
        mock_client.chat.completions.create = AsyncMock(
            return_value=_fake_stream(chunks)
        )

        body: dict[str, object] = {"a": 1}
        sender = RequestSender("http://localhost:8000", "test-model", extra_body=body)
        body["b"] = 2
        await sender.send_request("req_0", [{"role": "user", "content": "Hi"}])

        _, kwargs = mock_client.chat.completions.create.call_args
        assert kwargs["extra_body"] == {"a": 1}

    @pytest.mark.asyncio
    @patch(
        "lmcache.cli.commands.bench.engine_bench.request_sender.AsyncOpenAI",
    )
    async def test_usage_extraction(self, mock_openai_cls) -> None:
        chunks = [
            _make_chat_chunk(content="tok", finish_reason="stop"),
            _make_chat_chunk(usage=_usage(prompt=500, completion=20)),
        ]
        mock_client = MagicMock()
        mock_openai_cls.return_value = mock_client
        mock_client.chat.completions.create = AsyncMock(
            return_value=_fake_stream(chunks)
        )

        sender = RequestSender("http://localhost:8000", "test-model")
        result = await sender.send_request("req_0", [{"role": "user", "content": "Hi"}])

        assert result.num_input_tokens == 500
        assert result.num_output_tokens == 20

    @pytest.mark.asyncio
    @patch(
        "lmcache.cli.commands.bench.engine_bench.request_sender.AsyncOpenAI",
    )
    async def test_failed_request_on_exception(self, mock_openai_cls) -> None:
        mock_client = MagicMock()
        mock_openai_cls.return_value = mock_client
        mock_client.chat.completions.create = AsyncMock(
            side_effect=ConnectionError("refused")
        )

        sender = RequestSender("http://localhost:8000", "test-model")
        result = await sender.send_request("req_0", [{"role": "user", "content": "Hi"}])

        assert result.successful is False
        assert result.ttft == -1.0
        assert "refused" in result.error
        assert result.num_input_tokens == 0

    @pytest.mark.asyncio
    @patch(
        "lmcache.cli.commands.bench.engine_bench.request_sender.AsyncOpenAI",
    )
    async def test_exception_during_streaming(self, mock_openai_cls) -> None:
        chunks = [
            _make_chat_chunk(content="Hello"),
            _make_chat_chunk(content=" world"),  # won't be reached
        ]
        mock_client = MagicMock()
        mock_openai_cls.return_value = mock_client
        mock_client.chat.completions.create = AsyncMock(
            return_value=_error_stream(chunks, error_after=1)
        )

        sender = RequestSender("http://localhost:8000", "test-model")
        result = await sender.send_request("req_0", [{"role": "user", "content": "Hi"}])

        assert result.successful is False
        assert "stream interrupted" in result.error

    @pytest.mark.asyncio
    @patch(
        "lmcache.cli.commands.bench.engine_bench.request_sender.AsyncOpenAI",
    )
    async def test_no_content_chunks(self, mock_openai_cls) -> None:
        # Only usage chunk, no content
        chunks = [
            _make_chat_chunk(usage=_usage(prompt=100, completion=0)),
        ]
        mock_client = MagicMock()
        mock_openai_cls.return_value = mock_client
        mock_client.chat.completions.create = AsyncMock(
            return_value=_fake_stream(chunks)
        )

        sender = RequestSender("http://localhost:8000", "test-model")
        result = await sender.send_request("req_0", [{"role": "user", "content": "Hi"}])

        assert result.successful is False

    @pytest.mark.asyncio
    @patch(
        "lmcache.cli.commands.bench.engine_bench.request_sender.AsyncOpenAI",
    )
    async def test_callbacks_called_on_success(self, mock_openai_cls) -> None:
        chunks = [
            _make_chat_chunk(content="Hello"),
            _make_chat_chunk(content=" world", finish_reason="stop"),
            _make_chat_chunk(usage=_usage(prompt=100, completion=2)),
        ]
        mock_client = MagicMock()
        mock_openai_cls.return_value = mock_client
        mock_client.chat.completions.create = AsyncMock(
            return_value=_fake_stream(chunks)
        )

        callback_args: list[tuple] = []

        def on_finished(result, text):
            callback_args.append((result, text))

        sender = RequestSender(
            "http://localhost:8000",
            "test-model",
            on_finished=[on_finished],
        )
        result = await sender.send_request("req_0", [{"role": "user", "content": "Hi"}])

        assert len(callback_args) == 1
        cb_result, cb_text = callback_args[0]
        assert cb_result is result
        assert cb_result.successful is True
        assert cb_text == "Hello world"

    @pytest.mark.asyncio
    @patch(
        "lmcache.cli.commands.bench.engine_bench.request_sender.AsyncOpenAI",
    )
    async def test_callbacks_called_on_failure(self, mock_openai_cls) -> None:
        mock_client = MagicMock()
        mock_openai_cls.return_value = mock_client
        mock_client.chat.completions.create = AsyncMock(
            side_effect=ConnectionError("refused")
        )

        callback_args: list[tuple] = []

        def on_finished(result, text):
            callback_args.append((result, text))

        sender = RequestSender(
            "http://localhost:8000",
            "test-model",
            on_finished=[on_finished],
        )
        await sender.send_request("req_0", [{"role": "user", "content": "Hi"}])

        assert len(callback_args) == 1
        cb_result, cb_text = callback_args[0]
        assert cb_result.successful is False
        assert cb_text == ""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("finish_reason", [None, ""])
    @patch(
        "lmcache.cli.commands.bench.engine_bench.request_sender.AsyncOpenAI",
    )
    async def test_incomplete_chat_stream_fails(
        self,
        mock_openai_cls: MagicMock,
        finish_reason: str | None,
    ) -> None:
        """A chat stream ending without a non-empty finish_reason fails."""
        chunks = [_make_chat_chunk(content="partial", finish_reason=finish_reason)]
        mock_client = MagicMock()
        mock_openai_cls.return_value = mock_client
        mock_client.chat.completions.create = AsyncMock(
            return_value=_fake_stream(chunks)
        )
        callback = MagicMock()

        sender = RequestSender(
            "http://localhost:8000",
            "test-model",
            on_finished=[callback],
        )
        result = await sender.send_request("req_0", [{"role": "user", "content": "Hi"}])

        assert result.successful is False
        assert "finish_reason" in result.error
        assert result.ttft == -1.0
        assert result.first_token_time == 0.0
        assert result.num_input_tokens == 0
        assert result.num_output_tokens == 0
        assert result.decode_speed == 0.0
        callback.assert_called_once_with(result, "")

    @pytest.mark.asyncio
    @patch(
        "lmcache.cli.commands.bench.engine_bench.request_sender.AsyncOpenAI",
    )
    async def test_complete_chat_stream_without_usage_succeeds(
        self, mock_openai_cls: MagicMock
    ) -> None:
        """A complete stream without a trailing usage chunk still succeeds."""
        chunks = [
            _make_chat_chunk(content="complete"),
            _make_chat_chunk(finish_reason="stop"),
        ]
        mock_client = MagicMock()
        mock_openai_cls.return_value = mock_client
        mock_client.chat.completions.create = AsyncMock(
            return_value=_fake_stream(chunks)
        )
        callback = MagicMock()

        sender = RequestSender(
            "http://localhost:8000",
            "test-model",
            on_finished=[callback],
        )
        result = await sender.send_request("req_0", [{"role": "user", "content": "Hi"}])

        assert result.successful is True
        assert result.error == ""
        assert result.num_input_tokens == 0
        assert result.num_output_tokens == 1
        callback.assert_called_once_with(result, "complete")

    @pytest.mark.asyncio
    @pytest.mark.parametrize("finish_reason", ["length", "stop"])
    @patch(
        "lmcache.cli.commands.bench.engine_bench.request_sender.AsyncOpenAI",
    )
    async def test_empty_content_eos_with_finish_reason_succeeds(
        self,
        mock_openai_cls: MagicMock,
        finish_reason: str,
    ) -> None:
        """Empty-content max_tokens=1 EOS succeeds when finish_reason arrives."""
        chunks = [
            _make_chat_chunk(finish_reason=finish_reason),
            _make_chat_chunk(usage=_usage(prompt=50, completion=1)),
        ]
        mock_client = MagicMock()
        mock_openai_cls.return_value = mock_client
        mock_client.chat.completions.create = AsyncMock(
            return_value=_fake_stream(chunks)
        )
        callback = MagicMock()

        sender = RequestSender(
            "http://localhost:8000",
            "test-model",
            on_finished=[callback],
        )
        result = await sender.send_request(
            "req_0", [{"role": "user", "content": "Hi"}], max_tokens=1
        )

        assert result.successful is True
        assert result.error == ""
        assert result.ttft >= 0.0
        assert result.first_token_time > 0.0
        assert result.num_input_tokens == 50
        assert result.num_output_tokens == 1
        assert result.decode_speed == 0.0
        callback.assert_called_once_with(result, "")

    @pytest.mark.asyncio
    async def test_loopback_sse_early_eof_fails_with_real_openai_client(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Real AsyncOpenAI + StatsCollector rejects early-EOF SSE streams."""
        for var in (
            "http_proxy",
            "https_proxy",
            "HTTP_PROXY",
            "HTTPS_PROXY",
            "all_proxy",
            "ALL_PROXY",
        ):
            monkeypatch.delenv(var, raising=False)

        base: dict[str, object] = {
            "id": "probe",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "test-model",
        }

        def _sse_chunk(
            content: str | None,
            finish_reason: str | None = None,
        ) -> dict[str, object]:
            return {
                **base,
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": content},
                        "finish_reason": finish_reason,
                    }
                ],
            }

        class _SSEHandler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length))
                mode = payload["messages"][0]["content"]
                incomplete = mode == "early-eof"
                events: list[dict[str, object]] = [
                    _sse_chunk("partial" if incomplete else "complete")
                ]
                if not incomplete:
                    events.append(_sse_chunk(None, "stop"))
                if mode == "complete-with-usage":
                    events.append(
                        {
                            **base,
                            "choices": [],
                            "usage": {
                                "prompt_tokens": 7,
                                "completion_tokens": 1,
                                "total_tokens": 8,
                            },
                        }
                    )
                body = "".join(f"data: {json.dumps(event)}\n\n" for event in events)
                if not incomplete:
                    body += "data: [DONE]\n\n"
                data = body.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, format: str, *args: object) -> None:
                """Suppress access logs."""

        stats = StatsCollector()
        texts: list[str] = []

        def record(result: RequestResult, text: str) -> None:
            stats.on_request_finished(result)
            texts.append(text)

        with ThreadingHTTPServer(("127.0.0.1", 0), _SSEHandler) as server:
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                sender = RequestSender(
                    f"http://127.0.0.1:{server.server_port}",
                    "test-model",
                    on_finished=[record],
                )
                try:
                    results: dict[str, RequestResult] = {}
                    for mode in (
                        "complete-with-usage",
                        "complete-without-usage",
                        "early-eof",
                    ):
                        results[mode] = await sender.send_request(
                            mode, [{"role": "user", "content": mode}]
                        )
                finally:
                    await sender.close()
            finally:
                server.shutdown()
                thread.join(timeout=5)

        assert results["complete-with-usage"].successful is True
        assert results["complete-with-usage"].error == ""
        assert results["complete-with-usage"].num_input_tokens == 7
        assert results["complete-with-usage"].num_output_tokens == 1
        assert texts[0] == "complete"

        assert results["complete-without-usage"].successful is True
        assert results["complete-without-usage"].error == ""
        assert results["complete-without-usage"].num_output_tokens == 1
        assert texts[1] == "complete"

        assert results["early-eof"].successful is False
        assert "finish_reason" in results["early-eof"].error
        assert results["early-eof"].ttft == -1.0
        assert results["early-eof"].num_input_tokens == 0
        assert results["early-eof"].num_output_tokens == 0
        assert texts[2] == ""

        summary = stats.get_final_stats()
        assert summary.total_requests == 3
        assert summary.successful_requests == 2
        assert summary.failed_requests == 1


# ---------------------------------------------------------------------------
# RequestSender — completions mode
# ---------------------------------------------------------------------------


class TestRequestSenderCompletionsMode:
    @pytest.mark.asyncio
    @patch(
        "lmcache.cli.commands.bench.engine_bench.request_sender.AsyncOpenAI",
    )
    async def test_uses_completions_api(self, mock_openai_cls) -> None:
        chunks = [
            _make_completions_chunk(text="Hello", finish_reason="stop"),
            _make_completions_chunk(usage=_usage(prompt=50, completion=1)),
        ]
        mock_client = MagicMock()
        mock_openai_cls.return_value = mock_client
        mock_client.completions.create = AsyncMock(return_value=_fake_stream(chunks))

        sender = RequestSender(
            "http://localhost:8000", "test-model", completions_mode=True
        )
        result = await sender.send_request(
            "req_0", [{"role": "user", "content": "Test prompt"}]
        )

        # Verify completions API was called
        mock_client.completions.create.assert_called_once()
        call_kwargs = mock_client.completions.create.call_args[1]
        assert call_kwargs["prompt"] == "Test prompt"

        # Chat API should NOT have been called
        mock_client.chat.completions.create.assert_not_called()

        assert result.successful is True

    @pytest.mark.asyncio
    @patch(
        "lmcache.cli.commands.bench.engine_bench.request_sender.AsyncOpenAI",
    )
    async def test_completions_content_extraction(self, mock_openai_cls) -> None:
        chunks = [
            _make_completions_chunk(text="Hello"),
            _make_completions_chunk(text=" there", finish_reason="stop"),
            _make_completions_chunk(usage=_usage(prompt=50, completion=2)),
        ]
        mock_client = MagicMock()
        mock_openai_cls.return_value = mock_client
        mock_client.completions.create = AsyncMock(return_value=_fake_stream(chunks))

        callback_args: list[tuple] = []

        sender = RequestSender(
            "http://localhost:8000",
            "test-model",
            completions_mode=True,
            on_finished=[lambda r, t: callback_args.append((r, t))],
        )
        result = await sender.send_request(
            "req_0", [{"role": "user", "content": "Test"}]
        )

        assert result.successful is True
        assert result.num_input_tokens == 50
        assert result.num_output_tokens == 2
        # Verify response text via callback
        assert callback_args[0][1] == "Hello there"

    @pytest.mark.asyncio
    @patch(
        "lmcache.cli.commands.bench.engine_bench.request_sender.AsyncOpenAI",
    )
    async def test_incomplete_completions_stream_fails(
        self, mock_openai_cls: MagicMock
    ) -> None:
        """A completions stream ending without finish_reason fails."""
        chunks = [_make_completions_chunk(text="partial")]
        mock_client = MagicMock()
        mock_openai_cls.return_value = mock_client
        mock_client.completions.create = AsyncMock(return_value=_fake_stream(chunks))
        callback = MagicMock()

        sender = RequestSender(
            "http://localhost:8000",
            "test-model",
            completions_mode=True,
            on_finished=[callback],
        )
        result = await sender.send_request(
            "req_0", [{"role": "user", "content": "Test"}]
        )

        assert result.successful is False
        assert "finish_reason" in result.error
        assert result.ttft == -1.0
        assert result.num_input_tokens == 0
        assert result.num_output_tokens == 0
        callback.assert_called_once_with(result, "")


# ---------------------------------------------------------------------------
# RequestSender — warmup
# ---------------------------------------------------------------------------


class TestRequestSenderWarmup:
    @pytest.mark.asyncio
    @patch(
        "lmcache.cli.commands.bench.engine_bench.request_sender.AsyncOpenAI",
    )
    async def test_warmup_defaults_max_tokens_1(self, mock_openai_cls) -> None:
        chunks = [
            _make_chat_chunk(content="X", finish_reason="stop"),
            _make_chat_chunk(usage=_usage(prompt=100, completion=1)),
        ]
        mock_client = MagicMock()
        mock_openai_cls.return_value = mock_client
        mock_client.chat.completions.create = AsyncMock(
            return_value=_fake_stream(chunks)
        )

        sender = RequestSender("http://localhost:8000", "test-model")
        await sender.send_warmup_request(
            "warmup_0", [{"role": "user", "content": "Hi"}]
        )

        call_kwargs = mock_client.chat.completions.create.call_args[1]
        assert call_kwargs["max_tokens"] == 1


# ---------------------------------------------------------------------------
# RequestSender — close
# ---------------------------------------------------------------------------


class TestRequestSenderClose:
    @pytest.mark.asyncio
    @patch(
        "lmcache.cli.commands.bench.engine_bench.request_sender.AsyncOpenAI",
    )
    async def test_close_calls_client_close(self, mock_openai_cls) -> None:
        mock_client = MagicMock()
        mock_client.close = AsyncMock()
        mock_openai_cls.return_value = mock_client

        sender = RequestSender("http://localhost:8000", "test-model")
        await sender.close()

        mock_client.close.assert_called_once()
