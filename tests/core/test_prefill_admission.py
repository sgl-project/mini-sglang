"""How much KV the prefill manager sets aside for the requests it admits: KV is allocated in whole
pages, so every request is charged the pages it will hold at its end."""

from __future__ import annotations

from typing import List

import minisgl.core as core
import pytest
import torch
from minisgl.core import SamplingParams
from minisgl.message import UserMsg
from minisgl.scheduler.cache import CacheManager
from minisgl.scheduler.decode import DecodeManager
from minisgl.scheduler.prefill import PrefillManager
from minisgl.scheduler.table import TableManager

# Admission copies the prompt into the token pool from pinned memory, which needs the CUDA driver.
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs pinned memory")


@pytest.fixture(autouse=True)
def reset_global_ctx(monkeypatch):
    monkeypatch.setattr(core, "_GLOBAL_CTX", None)


def admitted(num_pages: int, page_size: int, prompts: List[List[int]], max_tokens: int):
    """The uids of the requests admitted together in the first prefill batch."""
    core.set_global_ctx(core.Context(page_size=page_size))
    max_running_req = len(prompts) + 1
    page_table = torch.zeros((max_running_req + 1, 64), dtype=torch.int32)
    table_manager = TableManager(max_running_req, page_table)
    cache_manager = CacheManager(num_pages, page_size, page_table, "radix")
    manager = PrefillManager(cache_manager, table_manager, DecodeManager(page_size))
    params = SamplingParams(max_tokens=max_tokens, ignore_eos=True)
    for uid, prompt in enumerate(prompts):
        ids = torch.tensor(prompt, dtype=torch.int32)
        manager.add_one_req(UserMsg(uid=uid, input_ids=ids, sampling_params=params))
    batch = manager.schedule_next_batch(prefill_budget=64)
    return [req.uid for req in batch.reqs]


def test_whole_pages():
    # 5 pages of 4 tokens. Each request ends with 2 + 4 - 1 = 5 tokens of KV (the last token's is
    # never written): 2 pages. Counted in tokens all three fit (3 * 6 <= 20), in pages only two do
    # (3 * 2 > 5). Admitting the third would make decoding run out of pages:
    # "Cannot evict 4, only 0 is evictable".
    prompts = [[10, 20], [11, 21], [12, 22]]
    assert admitted(num_pages=5, page_size=4, prompts=prompts, max_tokens=4) == [0, 1]


def test_page_size_one():
    # With pages of 1 token the charge is exact: 3 requests that each end with 5 tokens of KV fit
    # in 15 pages.
    prompts = [[10, 20], [11, 21], [12, 22]]
    assert admitted(num_pages=15, page_size=1, prompts=prompts, max_tokens=4) == [0, 1, 2]
