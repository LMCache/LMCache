# SPDX-License-Identifier: Apache-2.0
"""A Deferred is answered once, by any thread, and tells every callback."""

# Third Party
import pytest

# First Party
from lmcache.v1.multiprocess.deferred import Deferred


def test_callbacks_get_the_answer_whenever_they_were_added() -> None:
    deferred: Deferred[int] = Deferred()
    early: list[Deferred[int]] = []
    deferred.add_done_callback(early.append)
    assert not deferred.done()
    deferred.set_result(3)
    late: list[Deferred[int]] = []
    deferred.add_done_callback(late.append)
    assert early == late == [deferred]
    assert deferred.result() == 3
    assert deferred.exception() is None


def test_an_error_is_the_answer() -> None:
    deferred: Deferred[int] = Deferred()
    deferred.set_exception(ValueError("late failure"))
    assert deferred.done()
    assert isinstance(deferred.exception(), ValueError)
    with pytest.raises(ValueError, match="late failure"):
        deferred.result()


@pytest.mark.parametrize(
    "answer_again",
    [lambda d: d.set_result(2), lambda d: d.set_exception(ValueError("again"))],
)
def test_a_deferred_is_answered_once(answer_again) -> None:
    deferred = Deferred.completed(1)
    with pytest.raises(RuntimeError, match="already answered"):
        answer_again(deferred)
    assert deferred.result() == 1
