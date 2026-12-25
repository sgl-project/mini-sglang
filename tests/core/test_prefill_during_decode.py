from unittest.mock import Mock, patch

import torch
from minisgl.core import Batch
from minisgl.scheduler import Scheduler
from minisgl.scheduler.prefill import PrefillAdder, PrefillManager
from minisgl.scheduler.scheduler import ForwardInput
from minisgl.scheduler.utils import PendingReq


def make_scheduler(decode_budget: int | None) -> Scheduler:
    scheduler = Scheduler.__new__(Scheduler)
    scheduler.prefill_budget = 8192
    scheduler.prefill_budget_during_decode = decode_budget
    scheduler._last_batch_was_prefill = False
    scheduler._prefer_short_prefill = True
    scheduler.prefill_manager = Mock()
    scheduler.prefill_manager.schedule_next_batch.return_value = Batch([], "prefill")
    scheduler.prefill_manager.schedule_short_batch.return_value = None
    scheduler.decode_manager = Mock(runnable=True)
    scheduler.decode_manager.schedule_next_batch.return_value = Batch([], "decode")
    scheduler._prepare_batch = Mock(
        side_effect=lambda batch: ForwardInput(batch, Mock(), Mock(), Mock())
    )
    return scheduler


def next_phase(scheduler: Scheduler) -> str:
    forward_input = scheduler._schedule_next_batch()
    assert forward_input is not None
    return forward_input.batch.phase


def test_default_scheduling_prefers_prefill() -> None:
    scheduler = make_scheduler(None)

    assert [next_phase(scheduler) for _ in range(3)] == ["prefill"] * 3
    scheduler.prefill_manager.schedule_next_batch.assert_called_with(8192)
    scheduler.decode_manager.schedule_next_batch.assert_not_called()


def test_prefill_and_decode_alternate_when_both_are_ready() -> None:
    scheduler = make_scheduler(1024)

    assert [next_phase(scheduler) for _ in range(5)] == [
        "prefill",
        "decode",
        "prefill",
        "decode",
        "prefill",
    ]
    assert scheduler.prefill_manager.schedule_next_batch.call_count == 3
    scheduler.prefill_manager.schedule_next_batch.assert_called_with(1024)


def test_prefill_uses_full_budget_after_decode_drains() -> None:
    scheduler = make_scheduler(1024)
    assert next_phase(scheduler) == "prefill"
    scheduler.decode_manager.runnable = False

    assert next_phase(scheduler) == "prefill"
    scheduler.prefill_manager.schedule_next_batch.assert_called_with(8192)
    scheduler.decode_manager.schedule_next_batch.assert_not_called()


def test_scheduler_keeps_decoding_when_prefill_cannot_run() -> None:
    scheduler = make_scheduler(1024)
    scheduler.prefill_manager.schedule_next_batch.return_value = None

    assert [next_phase(scheduler) for _ in range(2)] == ["decode"] * 2
    assert scheduler.prefill_manager.schedule_next_batch.call_count == 2


def test_short_prefill_opportunities_alternate_with_fifo() -> None:
    scheduler = make_scheduler(1024)
    scheduler.prefill_manager.schedule_short_batch.return_value = Batch([], "prefill")

    assert [next_phase(scheduler) for _ in range(7)] == [
        "prefill",
        "decode",
        "prefill",
        "decode",
        "prefill",
        "decode",
        "prefill",
    ]
    assert scheduler.prefill_manager.schedule_short_batch.call_count == 2
    assert scheduler.prefill_manager.schedule_next_batch.call_count == 2


def test_short_prefill_preserves_partial_request_reservation_and_queue_order() -> None:
    chunked = PendingReq(1, torch.empty(3072), Mock(max_tokens=64), Mock(cached_len=1024))
    long = PendingReq(2, torch.empty(3072), Mock(max_tokens=64))
    short = PendingReq(3, torch.empty(128), Mock(max_tokens=32))
    accepted = Mock(uid=short.uid)
    manager = PrefillManager(Mock(), Mock(), Mock(inflight_tokens=256), [chunked, long, short])

    with patch.object(PrefillAdder, "try_add_one", autospec=True, return_value=accepted) as add:
        batch = manager.schedule_short_batch(512)

    assert batch is not None and batch.reqs == [accepted]
    assert [req.uid for req in manager.pending_list] == [1, 2]
    adder, selected = add.call_args.args
    assert selected is short
    assert adder.reserved_size == 256 + (3072 - 1024) + 64
