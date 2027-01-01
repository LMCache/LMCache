# SPDX-License-Identifier: Apache-2.0
"""PinTable: operator and policy pins on L2 keys, kept apart."""

# First Party
from lmcache.v1.distributed.api import ObjectKey
from lmcache.v1.mp_coordinator.views.pin_table import PinnedKey, PinTable


def _key(h: str = "aa", group: int = 0) -> ObjectKey:
    return ObjectKey(
        chunk_hash=bytes.fromhex(h), model_name="m", kv_rank=0, object_group_id=group
    )


class _Clock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


def test_an_operator_unpin_leaves_a_policy_pin_and_the_reverse():
    pins = PinTable()
    k = _key()
    pins.pin([k])
    pins.set_policy_pins([k], pinned=True)

    pins.unpin([k])
    assert pins.is_pinned(k)

    pins.pin([k])
    pins.set_policy_pins([k], pinned=False)
    assert pins.is_pinned(k)


def test_a_policy_pin_lapses_when_its_lease_ends_unless_renewed():
    clock = _Clock()
    pins = PinTable(clock)
    k = _key()
    pins.set_policy_pins([k], pinned=True, ttl_s=10)

    clock.now += 9
    pins.set_policy_pins([k], pinned=True, ttl_s=10)  # renewed
    clock.now += 9
    assert pins.is_pinned(k)

    clock.now += 2
    assert not pins.is_pinned(k)
    assert pins.policy_pins() == {}


def test_a_policy_pin_holds_its_exact_key_and_an_operator_pin_its_chunk():
    pins = PinTable()
    kv, state = _key("01"), _key("01", group=1)

    pins.set_policy_pins([state], pinned=True)
    assert pins.filter_unpinned([kv, state]) == [kv]

    pins.pin([kv])
    assert pins.filter_unpinned([kv, state]) == []


def test_only_operator_pins_are_listed_and_saved():
    pins = PinTable()
    operator, policy = _key("01"), _key("02")
    pins.pin([operator])
    pins.set_policy_pins([policy], pinned=True)

    assert pins.list_pins("", "", 0, 10) == (1, [PinnedKey(operator, 1)])
    restored = PinTable()
    restored.restore(pins.capture())
    assert restored.is_pinned(operator) and not restored.is_pinned(policy)


def test_drop_pins_removes_both_kinds():
    pins = PinTable()
    k = _key()
    pins.pin([k])
    pins.set_policy_pins([k], pinned=True)

    pins.drop_pins([k])

    assert not pins.is_pinned(k)
