from typing import cast
from unittest.mock import Mock

from minisgl.core import Batch, Req
from minisgl.scheduler import Scheduler
from minisgl.scheduler.decode import DecodeManager
from minisgl.scheduler.prefill import PrefillManager
from minisgl.scheduler.scheduler import ForwardInput


def make_scheduler(*, prefill_available: bool, decode_available: bool) -> Scheduler:
    # Exercise the real batch selector and decode manager without allocating a GPU engine.
    scheduler = object.__new__(Scheduler)
    scheduler.prefill_budget = 16
    scheduler._prefer_decode = False
    scheduler.prefill_manager = Mock(spec=PrefillManager)
    scheduler.prefill_manager.schedule_next_batch.side_effect = lambda _: (
        Batch(reqs=[], phase="prefill") if prefill_available else None
    )
    decode_req = Mock(spec=Req, uid=0)
    scheduler.decode_manager = DecodeManager(
        page_size=1, running_reqs={decode_req} if decode_available else set()
    )
    scheduler._prepare_batch = Mock(
        side_effect=lambda batch: ForwardInput(batch, Mock(), Mock(), Mock())
    )
    return scheduler


def batch_phases(scheduler: Scheduler, steps: int) -> list[str | None]:
    return [
        result.batch.phase if (result := scheduler._schedule_next_batch()) is not None else None
        for _ in range(steps)
    ]


def test_contended_prefill_and_decode_take_turns() -> None:
    scheduler = make_scheduler(prefill_available=True, decode_available=True)
    assert batch_phases(scheduler, 6) == ["prefill", "decode"] * 3
    # Prefill scheduling reserves resources, so it must not be called on decode turns.
    assert cast(Mock, scheduler.prefill_manager.schedule_next_batch).call_count == 3


def test_prefill_does_not_wait_when_decode_is_empty() -> None:
    scheduler = make_scheduler(prefill_available=True, decode_available=False)
    assert batch_phases(scheduler, 3) == ["prefill"] * 3


def test_blocked_prefill_does_not_prevent_decode() -> None:
    scheduler = make_scheduler(prefill_available=False, decode_available=True)
    # A queued request can be runnable but unable to reserve slots or KV pages.
    cast(Mock, scheduler.prefill_manager).runnable = True
    assert batch_phases(scheduler, 3) == ["decode"] * 3


def test_decode_can_take_a_turn_as_soon_as_it_becomes_runnable() -> None:
    scheduler = make_scheduler(prefill_available=True, decode_available=False)
    assert batch_phases(scheduler, 3) == ["prefill"] * 3

    scheduler.decode_manager.running_reqs.add(Mock(spec=Req, uid=0))
    assert batch_phases(scheduler, 2) == ["decode", "prefill"]


def test_idle_does_not_prepare_a_batch() -> None:
    scheduler = make_scheduler(prefill_available=False, decode_available=False)
    assert batch_phases(scheduler, 1) == [None]
    cast(Mock, scheduler._prepare_batch).assert_not_called()
