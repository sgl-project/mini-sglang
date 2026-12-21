from __future__ import annotations

import pytest
import torch
from minisgl.core import Req, SamplingParams


def _make_req(prompt_len: int = 8, output_len: int = 16, dtype: torch.dtype = torch.int32) -> Req:
    return Req(
        input_ids=torch.arange(prompt_len, dtype=dtype),
        table_idx=0,
        cached_len=0,
        output_len=output_len,
        uid=0,
        sampling_params=SamplingParams(max_tokens=output_len),
        cache_handle=None,  # type: ignore[arg-type]
    )


def test_append_host_matches_cat_reference() -> None:
    req = _make_req()
    reference = req.input_ids.clone()

    for token in range(100, 116):
        next_token = torch.tensor([token], dtype=torch.int32)
        # The scheduler completes a token before appending its output id.
        req.complete_one()
        req.append_host(next_token)
        reference = torch.cat([reference, next_token])

        assert req.input_ids.is_cpu
        assert torch.equal(req.input_ids, reference)
        assert len(req.input_ids) == req.device_len


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_append_host_preserves_dtype(dtype: torch.dtype) -> None:
    req = _make_req(dtype=dtype)
    req.complete_one()
    req.append_host(torch.tensor([42], dtype=torch.int32))
    assert req.input_ids.dtype == dtype


def test_append_host_matches_cat_dtype_promotion() -> None:
    req = _make_req(dtype=torch.int32)
    req.complete_one()
    req.append_host(torch.tensor([42], dtype=torch.int64))
    assert req.input_ids.dtype == torch.int64
    assert req._host_buf is None

    req.complete_one()
    req.append_host(torch.tensor([43], dtype=torch.int64))
    assert req._host_buf is not None
    assert req._host_buf.dtype == torch.int64


def test_host_buffer_is_lazy_and_bounded() -> None:
    req = _make_req(prompt_len=4, output_len=8)
    assert req._host_buf is None

    req.complete_one()
    req.append_host(torch.tensor([100], dtype=torch.int32))
    assert req._host_buf is not None
    assert req._host_buf.numel() == req.max_device_len


def test_append_host_does_not_mutate_existing_views() -> None:
    # RadixTreeNode stores a slice of input_ids by reference, so appends must
    # not rewrite slots that a cached prefix may be pointing at.
    req = _make_req(prompt_len=4, output_len=8)
    req.complete_one()
    req.append_host(torch.tensor([100], dtype=torch.int32))

    cached_key_view = req.input_ids[:5]
    cached_key_copy = cached_key_view.clone()

    for token in range(101, 108):
        req.complete_one()
        req.append_host(torch.tensor([token], dtype=torch.int32))

    assert torch.equal(cached_key_view, cached_key_copy)


def test_append_host_overflow_raises_without_mutating() -> None:
    req = _make_req(prompt_len=2, output_len=1)
    req.complete_one()
    req.append_host(torch.tensor([7], dtype=torch.int32))
    before = req.input_ids.clone()

    req.complete_one()
    with pytest.raises(IndexError, match="max_device_len"):
        req.append_host(torch.tensor([8], dtype=torch.int32))

    assert torch.equal(req.input_ids, before)
