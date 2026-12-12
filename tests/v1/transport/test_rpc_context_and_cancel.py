# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for RPC metadata context, MessagingFuture cancellation, and
loopback gRPC metadata/timeout/cancel propagation."""

# Standard
from concurrent import futures as cf
from unittest.mock import MagicMock
import asyncio
import contextvars
import socket
import threading
import time

# Third Party
import grpc
import pytest

# First Party
from lmcache.v1.client.heartbeat import send_ping
from lmcache.v1.common.errors import LMCacheTimeoutError
from lmcache.v1.transport.errors import (
    REQUEST_FAILURES,
    MPServerUnavailableError,
)
from lmcache.v1.transport.futures import DeviceMessagingFuture, MessagingFuture
from lmcache.v1.transport.grpc.utils import request_error
from lmcache.v1.transport.rpc_context import (
    CLOCK_BOOT_ID_HEADER,
    LEASE_UNTIL_NS_HEADER,
    REG_EPOCH_HEADER,
    RpcContext,
    build_rpc_metadata,
    get_clock_boot_id,
    get_rpc_context,
    is_same_clock_domain,
    parse_rpc_metadata,
    reset_rpc_context,
    rpc_context,
    set_rpc_context,
)


def test_rpc_context_nesting_and_thread_propagation() -> None:
    """rpc_context scopes nest cleanly and propagate via copy_context()."""
    assert get_rpc_context() is None

    with rpc_context(reg_epoch=2, lease_until_ns=123456, timeout_s=5.0) as outer:
        assert get_rpc_context() == outer
        copied = contextvars.copy_context()

        seen: list[RpcContext | None] = []
        worker = threading.Thread(
            target=lambda: copied.run(lambda: seen.append(get_rpc_context()))
        )
        worker.start()
        worker.join(timeout=5.0)
        assert seen == [outer]

        with rpc_context(reg_epoch=3, wait_for_ready=False) as inner:
            assert get_rpc_context() == inner
        assert get_rpc_context() == outer

    assert get_rpc_context() is None


def test_rpc_metadata_round_trip_and_backward_compat() -> None:
    """Metadata helpers encode/decode headers and tolerate missing/bad values."""
    assert build_rpc_metadata(None) == ()
    assert parse_rpc_metadata(None) is None
    assert parse_rpc_metadata(()) is None
    assert parse_rpc_metadata((("unrelated", "1"),)) is None
    assert parse_rpc_metadata(((REG_EPOCH_HEADER, "not-an-int"),)) is None

    ctx = RpcContext(reg_epoch=7, lease_until_ns=987654321)
    pairs = build_rpc_metadata(ctx)
    pair_dict = dict(pairs)
    assert pair_dict[REG_EPOCH_HEADER] == "7"
    assert pair_dict[LEASE_UNTIL_NS_HEADER] == "987654321"
    assert pair_dict[CLOCK_BOOT_ID_HEADER] == get_clock_boot_id()

    parsed = parse_rpc_metadata(pairs)
    assert parsed == RpcContext(
        reg_epoch=7,
        lease_until_ns=987654321,
        clock_boot_id=get_clock_boot_id(),
    )


def test_same_clock_domain_guard() -> None:
    """Same-host or empty boot IDs match; remote boot IDs do not."""
    local_id = get_clock_boot_id()
    assert local_id
    assert is_same_clock_domain("") is True
    assert is_same_clock_domain(local_id) is True
    assert is_same_clock_domain(f"{local_id}-other-host") is False


def test_messaging_future_cancel_and_device_delegation() -> None:
    """MessagingFuture.cancel() invokes its hook and DeviceMessagingFuture delegates."""
    future: MessagingFuture[int] = MessagingFuture()
    assert future.cancel() is False
    assert future.cancelled() is False

    called = 0

    def cancel_hook() -> bool:
        nonlocal called
        called += 1
        return True

    future.set_cancel_callback(cancel_hook)
    assert future.cancel() is True
    assert future.cancelled() is True
    assert called == 1

    # Already completed futures refuse cancellation.
    done_future: MessagingFuture[int] = MessagingFuture()
    done_hook = MagicMock(return_value=True)
    done_future.set_cancel_callback(done_hook)
    done_future.set_result(42)
    assert done_future.cancel() is False
    assert done_future.cancelled() is False
    done_hook.assert_not_called()

    # Failing cancel hooks are swallowed safely.
    bad_future: MessagingFuture[int] = MessagingFuture()
    bad_future.set_cancel_callback(lambda: (_ for _ in ()).throw(RuntimeError("boom")))
    assert bad_future.cancel() is False
    assert bad_future.cancelled() is False

    # DeviceMessagingFuture delegates cancel() / cancelled() to raw_future_.
    raw: MessagingFuture[tuple[bytes, int]] = MessagingFuture()
    raw_cancel = MagicMock(return_value=True)
    raw.set_cancel_callback(raw_cancel)
    dev_future = DeviceMessagingFuture.FromMessagingFuture(raw, device="cpu")
    assert dev_future.cancel() is True
    assert dev_future.cancelled() is True
    assert raw.cancelled() is True
    raw_cancel.assert_called_once()


def test_send_ping_sets_fail_fast_rpc_context() -> None:
    """send_ping binds timeout_s and wait_for_ready=False into rpc_context."""
    observed: list[RpcContext | None] = []
    client = MagicMock()

    def fake_ping(instance_id: int | None) -> MessagingFuture[bool]:
        del instance_id
        observed.append(get_rpc_context())
        fut: MessagingFuture[bool] = MessagingFuture()
        fut.set_result(True)
        return fut

    client.ping.side_effect = fake_ping
    assert send_ping(client, timeout=2.5, instance_id=11) is True
    assert observed == [RpcContext(timeout_s=2.5, wait_for_ready=False)]
    assert get_rpc_context() is None


def test_loopback_grpc_cancel_timeout_wait_for_ready_and_metadata_sync() -> None:
    """Exercise real loopback gRPC cancel, finite timeout, wait_for_ready=False,
    and metadata round-trip on a sync grpc.server."""
    entered = threading.Event()
    release = threading.Event()
    observed_ctxs: list[RpcContext | None] = []
    worker_pool = cf.ThreadPoolExecutor(max_workers=2)

    class _Handler(grpc.GenericRpcHandler):
        def service(self, handler_call_details: grpc.HandlerCallDetails):
            if handler_call_details.method == "/lmcache.test/Hang":

                def hang(req: bytes, ctx: grpc.ServicerContext) -> bytes:
                    del req, ctx
                    entered.set()
                    release.wait(10.0)
                    return b"ok"

                return grpc.unary_unary_rpc_method_handler(hang)
            if handler_call_details.method == "/lmcache.test/EchoMeta":

                def echo_meta(req: bytes, ctx: grpc.ServicerContext) -> bytes:
                    del req
                    rpc_ctx = parse_rpc_metadata(ctx.invocation_metadata())
                    token = set_rpc_context(rpc_ctx)
                    try:
                        exec_ctx = contextvars.copy_context()
                        fut = worker_pool.submit(exec_ctx.run, get_rpc_context)
                        observed_ctxs.append(fut.result(timeout=5.0))
                    finally:
                        reset_rpc_context(token)
                    return b"ok"

                return grpc.unary_unary_rpc_method_handler(echo_meta)
            return None

    server = grpc.server(cf.ThreadPoolExecutor(max_workers=4))
    server.add_generic_rpc_handlers((_Handler(),))
    port = server.add_insecure_port("127.0.0.1:0")
    server.start()

    channel = grpc.insecure_channel(f"127.0.0.1:{port}")
    try:
        # 1. End-to-end metadata round-trip propagated into worker thread pool.
        lease_ns = time.monotonic_ns() + 10_000_000_000
        with rpc_context(reg_epoch=9, lease_until_ns=lease_ns):
            meta = build_rpc_metadata(get_rpc_context())
        echo_rpc = channel.unary_unary("/lmcache.test/EchoMeta")
        assert echo_rpc(b"", metadata=meta, wait_for_ready=False, timeout=5.0) == b"ok"
        assert observed_ctxs == [
            RpcContext(
                reg_epoch=9,
                lease_until_ns=lease_ns,
                clock_boot_id=get_clock_boot_id(),
            )
        ]

        # 2. MessagingFuture.cancel() cancels a pending in-flight gRPC call.
        hang_rpc = channel.unary_unary("/lmcache.test/Hang")
        mfut: MessagingFuture[bytes] = MessagingFuture()
        call = hang_rpc.future(b"", wait_for_ready=False, timeout=10.0)
        mfut.set_cancel_callback(call.cancel)

        def on_done(grpc_fut: grpc.Future) -> None:
            if grpc_fut.cancelled():
                mfut.set_exception(
                    MPServerUnavailableError("CANCELLED", "gRPC request cancelled")
                )
                return
            try:
                mfut.set_result(grpc_fut.result())
            except grpc.RpcError as exc:
                mfut.set_exception(request_error(exc))

        call.add_done_callback(on_done)
        assert entered.wait(timeout=5.0)
        assert mfut.cancel() is True
        assert mfut.cancelled() is True
        with pytest.raises(MPServerUnavailableError) as cancel_err:
            mfut.result(timeout=5.0)
        assert cancel_err.value.code == "CANCELLED"
        assert isinstance(cancel_err.value, REQUEST_FAILURES)

        # DeviceMessagingFuture wrapping a cancelled raw future raises an
        # exception inside REQUEST_FAILURES on query() (never bare ConnectionError).
        raw_cancelled: MessagingFuture[tuple[bytes, bool]] = MessagingFuture()

        def _cancel_raw() -> bool:
            raw_cancelled.set_exception(
                MPServerUnavailableError("CANCELLED", "gRPC request cancelled")
            )
            return True

        raw_cancelled.set_cancel_callback(_cancel_raw)
        dev_cancelled = DeviceMessagingFuture.FromMessagingFuture(
            raw_cancelled, device="cpu"
        )
        assert dev_cancelled.cancel() is True
        with pytest.raises(REQUEST_FAILURES) as dev_err:
            dev_cancelled.query()
        assert isinstance(dev_err.value, MPServerUnavailableError)

        # 3. Finite timeout triggers DEADLINE_EXCEEDED -> LMCacheTimeoutError.
        timeout_fut: MessagingFuture[bytes] = MessagingFuture()
        call_t = hang_rpc.future(b"", wait_for_ready=False, timeout=0.1)

        def on_timeout_done(grpc_fut: grpc.Future) -> None:
            try:
                timeout_fut.set_result(grpc_fut.result())
            except grpc.RpcError as exc:
                if exc.code() is grpc.StatusCode.DEADLINE_EXCEEDED:
                    timeout_fut.set_exception(
                        LMCacheTimeoutError(f"timed out: {exc.details()}")
                    )
                else:
                    timeout_fut.set_exception(request_error(exc))

        call_t.add_done_callback(on_timeout_done)
        with pytest.raises(LMCacheTimeoutError) as timeout_err:
            timeout_fut.result(timeout=5.0)
        assert isinstance(timeout_err.value, REQUEST_FAILURES)
    finally:
        release.set()
        channel.close()
        server.stop(grace=None)
        worker_pool.shutdown(wait=True)

    # 4. wait_for_ready=False fails fast against an unbound port.
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        dead_port = sock.getsockname()[1]
    dead_channel = grpc.insecure_channel(f"127.0.0.1:{dead_port}")
    try:
        t0 = time.monotonic()
        with pytest.raises(grpc.RpcError) as dead_err:
            dead_channel.unary_unary("/lmcache.test/Hang")(
                b"", wait_for_ready=False, timeout=10.0
            )
        elapsed = time.monotonic() - t0
        assert dead_err.value.code() is grpc.StatusCode.UNAVAILABLE
        assert elapsed < 3.0
    finally:
        dead_channel.close()


def test_loopback_grpc_aio_metadata_round_trip() -> None:
    """Exercise loopback gRPC metadata round-trip on grpc.aio.server + executor."""
    observed: list[RpcContext | None] = []

    async def _run() -> None:
        pool = cf.ThreadPoolExecutor(max_workers=1)

        class _AioHandler(grpc.GenericRpcHandler):
            def service(self, handler_call_details: grpc.HandlerCallDetails):
                if handler_call_details.method != "/lmcache.test/EchoMeta":
                    return None

                async def echo(req: bytes, ctx: grpc.aio.ServicerContext) -> bytes:
                    del req
                    rpc_ctx = parse_rpc_metadata(ctx.invocation_metadata())
                    token = set_rpc_context(rpc_ctx)
                    try:
                        exec_ctx = contextvars.copy_context()
                    finally:
                        reset_rpc_context(token)
                    loop = asyncio.get_running_loop()
                    seen = await loop.run_in_executor(
                        pool, exec_ctx.run, get_rpc_context
                    )
                    observed.append(seen)
                    return b"ok"

                return grpc.unary_unary_rpc_method_handler(echo)

        server = grpc.aio.server()
        server.add_generic_rpc_handlers((_AioHandler(),))
        port = server.add_insecure_port("127.0.0.1:0")
        await server.start()
        try:
            lease_ns = time.monotonic_ns() + 5_000_000_000
            with rpc_context(reg_epoch=42, lease_until_ns=lease_ns):
                meta = build_rpc_metadata(get_rpc_context())
            async with grpc.aio.insecure_channel(f"127.0.0.1:{port}") as ch:
                reply = await ch.unary_unary("/lmcache.test/EchoMeta")(
                    b"", metadata=meta, wait_for_ready=False, timeout=5.0
                )
                assert reply == b"ok"
            assert observed == [
                RpcContext(
                    reg_epoch=42,
                    lease_until_ns=lease_ns,
                    clock_boot_id=get_clock_boot_id(),
                )
            ]
        finally:
            await server.stop(grace=None)
            pool.shutdown(wait=True)

    asyncio.run(_run())
