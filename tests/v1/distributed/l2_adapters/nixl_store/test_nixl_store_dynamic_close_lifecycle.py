# SPDX-License-Identifier: Apache-2.0
"""Submit/close lifecycle tests for DynamicNixlStoreL2Adapter."""

# Standard
from pathlib import Path
from typing import Any
import threading
import warnings

# Third Party
import pytest
import torch

nixl = pytest.importorskip("nixl")

# First Party
from lmcache.v1.distributed.l2_adapters import (  # noqa: E402
    nixl_store_dynamic_l2_adapter as dyn_mod,
)
from tests.v1.distributed.l2_adapters.nixl_store.test_nixl_store_dynamic_l2_adapter import (  # noqa: E402, E501
    _EMPTY_LAYOUT,
    NUM_BUFFER_PAGES,
    PAGE_SIZE,
    create_adapter_for_path,
    create_memory_obj,
    create_object_key,
)


@pytest.fixture
def adapter(tmp_path: Path):
    buffer = torch.empty(PAGE_SIZE * NUM_BUFFER_PAGES, dtype=torch.uint8, device="cpu")
    adpt, _, _ = create_adapter_for_path(tmp_path, buffer)
    yield adpt, buffer
    adpt.close()


def test_submit_after_close_completes_without_error(adapter) -> None:
    """Submits after close() record a failed store or a miss instead of
    raising RuntimeError('Event loop is closed')."""
    adpt, buffer = adapter
    adpt.close()
    keys = [create_object_key(1)]
    objs = [create_memory_obj(buffer, 0)]

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        store_id = adpt.submit_store_task(keys, objs)
        lookup_id = adpt.submit_lookup_and_lock_task(keys, {0: _EMPTY_LAYOUT})
        load_id = adpt.submit_load_task(keys, objs)
        adpt.submit_unlock(keys)

    store = adpt.pop_completed_store_tasks()[store_id]
    assert not store.is_successful()
    lookup = adpt.query_lookup_and_lock_result(lookup_id)
    assert lookup is not None and not lookup.test(0)
    load = adpt.query_load_result(load_id)
    assert load is not None and not load.test(0)


def test_close_is_idempotent(adapter) -> None:
    """A second close() returns instead of raising NIXL_ERR_NOT_FOUND."""
    adpt, _ = adapter
    adpt.close()
    adpt.close()
    adpt.close()


def _race_submit_with_close(
    adpt: Any, submit: Any, gate_attr: str, gate_name: str
) -> Any:
    """Pause ``submit`` right before it schedules work, run close() meanwhile."""
    entered = threading.Event()
    release = threading.Event()
    if gate_attr == "call_soon_threadsafe":
        target: Any = adpt._loop
    else:
        target = dyn_mod.asyncio
    real = getattr(target, gate_attr)

    def gated(first: Any, *args: Any, **kwargs: Any) -> Any:
        name = getattr(getattr(first, "cr_code", None), "co_name", None) or getattr(
            first, "__name__", None
        )
        if name == gate_name:
            entered.set()
            assert release.wait(10)
        return real(first, *args, **kwargs)

    outcome: dict[str, Any] = {}

    def run_submit() -> None:
        try:
            outcome["id"] = submit()
        except Exception as exc:  # noqa: BLE001 - recorded for the assertion
            outcome["err"] = exc

    close_err: list[BaseException] = []

    def run_close() -> None:
        try:
            adpt.close()
        except BaseException as exc:  # noqa: BLE001 - recorded for the assertion
            close_err.append(exc)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(target, gate_attr, gated)
        submitter = threading.Thread(target=run_submit)
        submitter.start()
        assert entered.wait(5)
        closer = threading.Thread(target=run_close)
        closer.start()
        # close() must wait for the paused submission instead of closing
        # the loop underneath it.
        # On the unfixed adapter close() finishes here and closes the loop
        # under the paused submission; the fixed one waits for it.
        closer.join(1.0)
        release.set()
        submitter.join(10)
        closer.join(10)

    assert not submitter.is_alive() and not closer.is_alive()
    assert "err" not in outcome, outcome.get("err")
    assert not close_err, close_err
    return outcome["id"]


def test_store_submit_racing_close_does_not_raise(adapter) -> None:
    """A store that passed the closed check before close() began must not
    raise RuntimeError('Event loop is closed')."""
    adpt, buffer = adapter
    task_id = _race_submit_with_close(
        adpt,
        lambda: adpt.submit_store_task(
            [create_object_key(2)], [create_memory_obj(buffer, 1)]
        ),
        "run_coroutine_threadsafe",
        "_execute_store_in_the_loop",
    )
    assert isinstance(task_id, int)


def test_lookup_submit_racing_close_does_not_raise(adapter) -> None:
    """A lookup that passed the closed check before close() began must not
    raise RuntimeError('Event loop is closed')."""
    adpt, _ = adapter
    task_id = _race_submit_with_close(
        adpt,
        lambda: adpt.submit_lookup_and_lock_task(
            [create_object_key(3)], {0: _EMPTY_LAYOUT}
        ),
        "call_soon_threadsafe",
        "_execute_lookup_in_the_loop",
    )
    assert isinstance(task_id, int)
