# SPDX-License-Identifier: Apache-2.0
"""HTTP request for VLLM Serving Engine."""

# Standard
from typing import Any, Optional
import json
import sys
import time
import urllib.error
import urllib.request

_MAX_ERR = 65536
MetricValue = tuple[str, Any]
MetricMap = dict[str, MetricValue]
_METRIC_NAMES = {
    "prompt_tokens": "Input tokens",
    "output_tokens": "Output tokens",
    "cached_tokens": "Cached tokens",
    "ttft_ms": "TTFT (ms)",
    "tpot_ms_per_token": "TPOT (ms/token)",
    "total_latency_ms": "Total latency (ms)",
    "throughput_tokens_per_s": "Throughput (tokens/s)",
    "model": "Model",
}


class _EndpointUnsupportedError(RuntimeError):
    """The server answered HTTP 404/405/501: the endpoint is unavailable.

    404/405 mean the route is missing; vLLM answers 501 when the served model
    has no handler for the endpoint (e.g. a chat-only model on completions).
    Kept as a distinct type so fallback can key on the HTTP status rather than
    on message text, which an OpenAI-style JSON error body would replace.
    """


class _EmptyCompletionError(RuntimeError):
    """The stream ended with neither completion text nor usage.

    Raised only when this client detects the empty stream itself, so fallback
    never keys on server-controlled error text that merely looks similar.
    """


class _ChatTemplateMissingError(RuntimeError):
    """Chat completions answered HTTP 400 because the model has no chat template.

    vLLM renders the chat template before it starts streaming and reports a
    missing one as HTTP 400. Fallback keys on this type so that other failures
    whose text mentions a template, or errors sent mid-stream after a token,
    are reported instead of retried.
    """


def _clip(text: str, limit: int = _MAX_ERR) -> str:
    return (
        text
        if len(text) <= limit
        else text[: max(0, limit - 24)] + "\n...(message truncated)..."
    )


def _info(msg: str) -> None:
    print(f"lmcache query: {msg}", file=sys.stderr)


def _openai_error(obj: dict[str, Any]) -> Optional[str]:
    err = obj.get("error")
    if err is None:
        return None
    if isinstance(err, str):
        return err.strip() or None
    if not isinstance(err, dict):
        return _clip(str(err))
    for key in ("message", "detail"):
        val = err.get(key)
        if not isinstance(val, str) or not val.strip():
            continue
        typ = err.get("type") or err.get("code")
        if key == "message" and isinstance(typ, str) and typ.strip():
            return f"{typ.strip()}: {val.strip()}"
        return val.strip()
    try:
        return _clip(json.dumps(err, ensure_ascii=False))
    except Exception:
        return _clip(str(err))


def _raise_openai_error(obj: dict[str, Any]) -> None:
    msg = _openai_error(obj)
    if msg:
        raise RuntimeError(_clip(msg))


def _json_object(blob: str) -> Optional[dict[str, Any]]:
    s = blob.strip()
    if not s.startswith("{"):
        return None
    try:
        obj = json.loads(s)
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def _raise_json_blob_error(blob: str) -> None:
    obj = _json_object(blob)
    if obj is not None:
        _raise_openai_error(obj)


def _error_message(body: str) -> str:
    """Return only the human-readable error text of an HTTP error body.

    For a JSON object this is the ``message``/``detail`` of its ``error`` (or of
    the object itself), so field names such as ``chat_template_kwargs`` never
    count as message text. Any other body is returned unchanged.
    """
    obj = _json_object(body)
    if obj is None:
        return body
    err = obj.get("error")
    if isinstance(err, str):
        return err
    fields = err if isinstance(err, dict) else obj
    return "\n".join(
        v for v in (fields.get("message"), fields.get("detail")) if isinstance(v, str)
    )


def _api_url(base: str, path: str) -> str:
    base = base.strip()
    if "://" not in base:
        base = f"http://{base}"
    base = base.rstrip("/")
    return f"{base if base.endswith('/v1') else base + '/v1'}/{path}"


def _read_json(url: str, timeout: float) -> dict[str, Any]:
    try:
        with urllib.request.urlopen(
            urllib.request.Request(url, method="GET"), timeout=max(timeout + 2.0, 5.0)
        ) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")[:512]
        raise RuntimeError(
            f"GET {url} failed (HTTP {e.code}): {body or 'no body'}"
        ) from e
    except urllib.error.URLError as e:
        raise RuntimeError(f"GET {url} failed: {getattr(e, 'reason', e)}") from e
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError as e:
        raise RuntimeError(f"Invalid JSON from GET {url}: {e}") from e
    if not isinstance(obj, dict):
        raise RuntimeError(f"GET {url}: expected a JSON object")
    return obj


def _sse_piece(obj: dict[str, Any], chat: bool) -> str:
    choices = obj.get("choices") or []
    if not choices:
        return ""
    c0 = choices[0]
    return (
        str((c0.get("delta") or {}).get("content") or "")
        if chat
        else str(c0.get("text") or "")
    )


def _has_other_output(obj: dict[str, Any]) -> bool:
    """Whether a chat chunk carries reasoning or tool-call tokens."""
    choices = obj.get("choices") or []
    if not choices:
        return False
    delta = choices[0].get("delta") or {}
    return bool(
        delta.get("reasoning_content")
        or delta.get("reasoning")
        or delta.get("tool_calls")
    )


def _trim_misc_buffer(misc: list[str], limit: int = _MAX_ERR) -> None:
    while misc and sum(map(len, misc)) > limit:
        misc.pop(0)


def _stream(
    url: str,
    body: dict[str, Any],
    timeout: float,
    *,
    chat: bool,
    max_tokens: int,
) -> dict[str, Any]:
    """POST with ``stream: true`` and collect text and token/latency metrics.

    Args:
        url: Endpoint URL for the streaming request.
        body: OpenAI-compatible request payload.
        timeout: HTTP request timeout in seconds.
        chat: Whether the endpoint uses chat completion chunks.
        max_tokens: Output-token estimate when the server omits its count.

    Returns:
        Completion text, server token counts, and measured latency metrics.
        A reported completion count of zero is preserved.

    Raises:
        _EndpointUnsupportedError: If the server answers HTTP 404, 405 or 501.
        _ChatTemplateMissingError: If a chat request answers HTTP 400 for a
            missing chat template.
        _EmptyCompletionError: If the stream contains neither text nor usage.
        RuntimeError: If the HTTP request fails otherwise or the server
            reports an error.
    """
    payload = {
        **body,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    t0, first_token_t, pieces, usage, misc = time.time(), None, [], None, []
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            while True:
                raw = resp.readline()
                if not raw:
                    break
                line = raw.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                if not line.startswith("data:"):
                    misc.append(line)
                    _trim_misc_buffer(misc)
                    continue
                chunk = line[5:].strip()
                if chunk == "[DONE]":
                    break
                try:
                    obj = json.loads(chunk)
                except json.JSONDecodeError:
                    misc.append(chunk)
                    _trim_misc_buffer(misc)
                    continue
                if not isinstance(obj, dict):
                    continue
                _raise_openai_error(obj)
                piece = _sse_piece(obj, chat)
                # Reasoning and tool calls count as output, not as answer text.
                if piece or (chat and _has_other_output(obj)):
                    first_token_t = first_token_t or time.time()
                if piece:
                    pieces.append(piece)

                u_chunk = obj.get("usage")
                if u_chunk is not None:
                    usage = u_chunk
            t1 = time.time()
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="replace")
        if e.code in (404, 405, 501):
            raise _EndpointUnsupportedError(
                _clip(f"POST {url} failed (HTTP {e.code}):\n{_clip(err_body)}")
            ) from e
        if chat and e.code == 400 and _missing_chat_template(_error_message(err_body)):
            raise _ChatTemplateMissingError(
                _clip(f"POST {url} failed (HTTP {e.code}):\n{_clip(err_body)}")
            ) from e
        _raise_json_blob_error(err_body)
        raise RuntimeError(
            _clip(f"POST {url} failed (HTTP {e.code}):\n{_clip(err_body)}")
        ) from e
    except urllib.error.URLError as e:
        raise RuntimeError(f"POST {url} failed: {getattr(e, 'reason', e)}") from e

    misc_text = "\n".join(misc).strip()
    _raise_json_blob_error(misc_text)
    joined = "".join(pieces)
    if not joined and usage is None:
        raise _EmptyCompletionError(
            _clip(f"No completion output from engine. Captured response:\n{misc_text}")
            if misc_text
            else "Empty response from engine (no SSE chunks parsed)."
        )

    u = usage or {}
    prompt_tokens = int(u.get("prompt_tokens") or 0)
    details = u.get("prompt_tokens_details")
    cached_tokens: Optional[int] = None
    if isinstance(details, dict):
        reported = details.get("cached_tokens")
        if reported is not None:
            cached_tokens = int(reported)
    num_completion = u.get("completion_tokens")
    num_generated = int(num_completion) if num_completion is not None else max_tokens
    if first_token_t is None:
        # Use total round-trip as a conservative TTFT approximation.
        ttft_s = t1 - t0
        decode_time = 0.0
    else:
        ttft_s = first_token_t - t0
        decode_time = t1 - first_token_t
    dt = t1 - t0
    decoding_speed = (num_generated / decode_time) if decode_time > 0 else 0.0
    tpot_s = (
        (decode_time / num_generated) if num_generated > 0 and decode_time > 0 else 0.0
    )
    return {
        "answer": joined,
        "prompt_tokens": prompt_tokens,
        "output_tokens": num_generated,
        "cached_tokens": cached_tokens,
        "ttft_ms": ttft_s * 1000.0,
        "tpot_ms_per_token": tpot_s * 1000.0,
        "total_latency_ms": dt * 1000.0,
        "throughput_tokens_per_s": decoding_speed,
    }


def _missing_chat_template(text: str) -> bool:
    # Only phrases that say no template exists: a configured template that
    # rejects the request also mentions "chat template" but must not fall back.
    msg = text.lower()
    return any(
        s in msg
        for s in (
            "must provide a chat template",  # vLLM, transformers >= 4.44
            "default chat template is no longer allowed",
            "chat_template is not set",  # transformers apply_chat_template
            "no chat template",
            "template resolution",
        )
    )


class Request:
    """Build and send one query request against an OpenAI-compatible endpoint."""

    def __init__(
        self,
        base: str,
        model: Optional[str],
        max_tokens: int,
        timeout: float,
        *,
        completions_only: bool = False,
        chat_first: bool = False,
    ) -> None:
        self._base = base
        self._model = model
        self._max_tokens = max_tokens
        self._timeout = timeout
        self._completions_only = completions_only
        self._chat_first = chat_first

    def build_request(self, prompt: str) -> dict[str, Any]:
        """Build request payload and metadata for the provided prompt."""
        model = self._model or self._first_model_id()
        return {
            "base": self._base,
            "model": model,
            "prompt": prompt,
            "max_tokens": self._max_tokens,
            "timeout": self._timeout,
            "completions_only": self._completions_only,
            "chat_first": self._chat_first,
        }

    def send_request(self, prompt: str) -> tuple[str, MetricMap]:
        """Send request and return the completion text and its metrics.

        Args:
            prompt: The fully expanded prompt to send to the engine.

        Returns:
            A ``(answer, metrics)`` tuple where ``answer`` is the model's
            completion text and ``metrics`` is a :data:`MetricMap` of token
            and latency stats keyed by metric id. Output tokens use the
            server's completion count, including zero, or ``max_tokens``
            when the count is absent.
        """
        request_data = self.build_request(prompt)
        result = self._query_with_fallback(request_data)
        answer = str(result.pop("answer", ""))
        stats = {"model": request_data["model"], **result}
        metrics = {key: (_METRIC_NAMES.get(key, key), stats[key]) for key in stats}
        return answer, metrics

    def _first_model_id(self) -> str:
        """Return the first model ID from ``GET /v1/models``."""
        obj = _read_json(_api_url(self._base, "models"), self._timeout)
        data = obj.get("data")
        if not isinstance(data, list) or not data:
            raise RuntimeError(
                "GET /v1/models returned no models; pass --model explicitly."
            )
        first = data[0]
        if not isinstance(first, dict) or "id" not in first:
            raise RuntimeError("GET /v1/models: first entry missing 'id'.")
        return str(first["id"])

    def _query_with_fallback(self, request_data: dict[str, Any]) -> dict[str, Any]:
        """Send one query and fallback between completions/chat endpoints."""
        if request_data["completions_only"]:
            return self._query(request_data, chat=False)
        try:
            return self._query(request_data, chat=request_data["chat_first"])
        except RuntimeError as first_err:
            if request_data["chat_first"]:
                # Other chat failures would hide the real error behind a
                # successful retry, which can also duplicate started work.
                if not isinstance(first_err, _ChatTemplateMissingError):
                    raise
                _info(
                    "chat API failed (no chat template); retrying with /v1/completions"
                )
                return self._query(request_data, chat=False)
            # Auth, rate-limit, server, and transport failures would fail the
            # same way on chat, and a retry can duplicate work already started.
            if not isinstance(
                first_err, (_EndpointUnsupportedError, _EmptyCompletionError)
            ):
                raise
            _info("/v1/completions failed; retrying with /v1/chat/completions")
            try:
                return self._query(request_data, chat=True)
            except RuntimeError as second_err:
                if isinstance(first_err, _EmptyCompletionError) and isinstance(
                    second_err, _ChatTemplateMissingError
                ):
                    _info(
                        "base / completion-only models: try `--completions` or "
                        "an instruct model with a chat template."
                    )
                    raise second_err
                raise RuntimeError(f"{first_err}; then {second_err}") from second_err

    def _query(self, request_data: dict[str, Any], *, chat: bool) -> dict[str, Any]:
        path = "chat/completions" if chat else "completions"
        model = request_data["model"]
        prompt = request_data["prompt"]
        max_tokens = request_data["max_tokens"]
        timeout = request_data["timeout"]
        body = (
            {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens,
            }
            if chat
            else {"model": model, "prompt": prompt, "max_tokens": max_tokens}
        )
        return _stream(
            _api_url(request_data["base"], path),
            body,
            timeout,
            chat=chat,
            max_tokens=max_tokens,
        )
