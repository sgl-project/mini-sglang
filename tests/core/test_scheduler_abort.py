"""Aborts with overlap scheduling: a request aborted while the batch in flight holds it is freed
when that batch is processed, and nothing more is sent for it.

The model is stubbed out: a forward only advances its requests and samples scripted tokens. The
scheduler loop and its managers are the real ones, on the CPU. The stub keeps the batches that
were launched but not processed yet, and a test fails when the scheduler frees a request that one
of them still contains: on the GPU, that batch would still write the token it samples into the
request's row of the token pool, after a new request given the same slot copied its prompt there.
"""

from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace
from typing import Dict, List, Tuple
from unittest.mock import Mock

import minisgl.core as core
import minisgl.distributed.info as dist_info
import pytest
import torch
from minisgl.core import Batch, Req, SamplingParams
from minisgl.distributed import DistributedInfo
from minisgl.message import AbortBackendMsg, UserMsg
from minisgl.scheduler.cache import CacheManager
from minisgl.scheduler.decode import DecodeManager
from minisgl.scheduler.prefill import ChunkedReq, PrefillManager
from minisgl.scheduler.scheduler import ForwardInput, Scheduler
from minisgl.scheduler.table import TableManager

# The scheduler stages its host-to-device copies in pinned memory, which needs the CUDA driver.
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs pinned memory")

EOS = 2


@pytest.fixture(autouse=True)
def single_rank(monkeypatch):
    monkeypatch.setattr(dist_info, "_TP_INFO", DistributedInfo(0, 1))
    monkeypatch.setattr(core, "_GLOBAL_CTX", None)


class StubScheduler(Scheduler):
    """The scheduler without an engine: no model, no CUDA streams."""

    def __init__(
        self,
        *,
        num_pages: int = 64,
        page_size: int = 1,
        max_running_req: int = 4,
        max_seq_len: int = 64,
        prefill_budget: int = 64,
    ) -> None:  # Scheduler.__init__ would build the engine
        core.set_global_ctx(core.Context(page_size=page_size))
        page_table = torch.zeros((max_running_req + 1, max_seq_len), dtype=torch.int32)
        self.table_manager = TableManager(max_running_req, page_table)
        self.cache_manager = CacheManager(num_pages, page_size, page_table, "radix")
        self.decode_manager = DecodeManager(page_size)
        self.prefill_manager = PrefillManager(
            self.cache_manager, self.table_manager, self.decode_manager
        )
        self.finished_reqs = set()
        self.eos_token_id = EOS
        self.token_pool = self.table_manager.token_pool
        self.prefill_budget = prefill_budget
        self.engine = SimpleNamespace(stream=Mock(), max_seq_len=max_seq_len)
        self.stream = Mock()
        self.engine_stream_ctx = nullcontext()

        self.page_size = page_size
        self.max_running_req = max_running_req
        self.inbox: List[object] = []  # messages for the next iteration
        self.replies: Dict[int, List[Tuple[int, bool]]] = {}  # uid -> [(token, finished)]
        self.prompt_len: Dict[int, int] = {}
        self.eos_at: Dict[int, int] = {}  # uid -> the output token that is EOS
        self.abort_when: Dict[int, str] = {}  # uid -> "prefill", "chunk", "decode" or "eos"
        self.aborted: Dict[int, int] = {}  # uid -> replies it had when its abort arrived
        self.in_flight: List[Batch] = []  # launched, not processed yet
        self.freed: Dict[int, Req] = {}  # id -> request, kept so that its id is not reused

        tm = self.table_manager
        allocate, free = tm.allocate, tm.free

        def checked_allocate() -> int:
            slot = allocate()
            users = [r.uid for b in self.in_flight for r in b.reqs if r.table_idx == slot]
            assert not users, f"slot {slot} reused while a batch in flight has uid {users}"
            return slot

        def checked_free(slot: int) -> None:
            assert slot not in tm._free_slots, f"slot {slot} freed twice"
            free(slot)

        tm.allocate, tm.free = checked_allocate, checked_free

    def add(self, uid, prompt, max_tokens, *, eos_at=None, abort_when=None) -> None:
        self.prompt_len[uid] = len(prompt)
        if eos_at is not None:
            self.eos_at[uid] = eos_at
        if abort_when is not None:
            self.abort_when[uid] = abort_when
        params = SamplingParams(max_tokens=max_tokens, ignore_eos=eos_at is None)
        ids = torch.tensor(prompt, dtype=torch.int32)
        self.inbox.append(UserMsg(uid=uid, input_ids=ids, sampling_params=params))

    def run(self, overlap: bool, max_iters: int = 1000) -> None:
        data = None
        for _ in range(max_iters):
            if overlap:
                data = self.overlap_loop(data)
            else:
                self.normal_loop()
            busy = self.inbox or self.prefill_manager.runnable or self.decode_manager.runnable
            if data is None and not busy:
                break
        else:
            raise AssertionError("the requests did not finish")
        # everything is given back: table slots, KV pages, radix cache locks
        assert not self.in_flight
        assert self.table_manager.available_size == self.max_running_req
        assert self.cache_manager.prefix_cache.size_info.protected_size == 0
        self.cache_manager.check_integrity()

    # the engine's part
    def _prepare_batch(self, batch: Batch) -> ForwardInput:
        self.cache_manager.allocate_paged(batch.reqs)
        free_pages = set(self.cache_manager.free_slots.tolist())
        for req in batch.reqs:
            row = self.table_manager.page_table[req.table_idx, : req.device_len].tolist()
            stale = sorted({i - i % self.page_size for i in row} & free_pages)
            assert not stale, f"uid {req.uid} reads free pages {stale}"
        return ForwardInput(batch, None, None, None)

    def _forward(self, forward_input: ForwardInput):
        batch = forward_input.batch
        tokens = [self._sample(req) for req in batch.reqs]
        for req in batch.reqs:
            req.complete_one()
        self.decode_manager.filter_reqs(batch.reqs)
        self.in_flight.append(batch)
        for req, token in zip(batch.reqs, tokens):
            self._maybe_abort(batch, req, token)
        return None, torch.tensor(tokens, dtype=torch.int32), Mock()  # gpu, cpu, copy_done

    def _sample(self, req: Req) -> int:
        if isinstance(req, ChunkedReq):
            return 0  # not used
        k = req.device_len - self.prompt_len[req.uid]  # the output token this step samples
        return EOS if self.eos_at.get(req.uid) == k else 1000 + k

    def _maybe_abort(self, batch: Batch, req: Req, token: int) -> None:
        """Abort a request (as the API server does when its client disconnects) in the next
        iteration: with overlap scheduling this batch is in flight then."""
        when, chunk = self.abort_when.get(req.uid), isinstance(req, ChunkedReq)
        if (
            (when == "prefill" and batch.is_prefill and not chunk)
            or (when == "chunk" and chunk)
            or (when == "decode" and batch.is_decode and token != EOS)
            or (when == "eos" and token == EOS)
        ):
            del self.abort_when[req.uid]
            self.inbox.append(AbortBackendMsg(uid=req.uid))

    # the I/O part
    def receive_msg(self, blocking: bool = False) -> List[object]:
        msgs, self.inbox = self.inbox, []
        for msg in msgs:
            if isinstance(msg, AbortBackendMsg):
                self.aborted[msg.uid] = len(self.replies.get(msg.uid, []))
        return msgs

    def send_result(self, reply) -> None:
        for msg in reply:
            self.replies.setdefault(msg.uid, []).append((msg.next_token, msg.finished))

    # checks
    def _process_last_data(self, last_data, *args) -> None:
        if last_data is not None:  # now only the batch launched after it can be in flight
            self.in_flight = [b for b in self.in_flight if b is not last_data[0].batch]
        super()._process_last_data(last_data, *args)

    def _free_req_resources(self, req: Req) -> None:
        assert id(req) not in self.freed, f"uid {req.uid} freed twice"
        in_flight = any(r is req for b in self.in_flight for r in b.reqs)
        assert not in_flight, f"uid {req.uid} freed while a batch in flight has it"
        self.freed[id(req)] = req
        super()._free_req_resources(req)


def check_replies(sched: StubScheduler, uid: int, num_tokens: int) -> None:
    """One message per output token, the last one finished."""
    replies = sched.replies[uid]
    assert len(replies) == num_tokens, replies
    assert [finished for _, finished in replies] == [False] * (num_tokens - 1) + [True]


@pytest.mark.parametrize("overlap", [True, False])
@pytest.mark.parametrize("when", ["prefill", "prefill-cache-hit", "chunk", "decode", "eos"])
def test_abort_while_running(overlap, when):
    # The API server aborts a request whose client disconnects. With overlap scheduling the batch
    # in flight can have the request: it is freed when that batch is processed, and nothing more
    # is sent for it.
    sched = StubScheduler(prefill_budget=4 if when == "chunk" else 64)
    prompt = [10, 11, 12, 13, 14, 15]
    if when == "prefill-cache-hit":
        sched.add(0, prompt, 2)
        sched.run(overlap)  # leaves the prompt in the radix cache
    eos_at = 2 if when == "eos" else None
    sched.add(1, prompt + [16], 8, eos_at=eos_at, abort_when=when.split("-")[0])
    sched.add(2, [30, 31, 32], 6)
    sched.run(overlap)
    assert 1 in sched.aborted
    assert len(sched.replies.get(1, [])) == sched.aborted[1]  # nothing after the abort
    check_replies(sched, 2, 6)
