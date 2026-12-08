from __future__ import annotations

import asyncio
import logging
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from minisgl.benchmark import client as benchmark
from openai.types.chat import ChatCompletionChunk


def _chunk(*choices):
    return ChatCompletionChunk(
        id="completion",
        object="chat.completion.chunk",
        created=0,
        model="test-model",
        choices=list(choices),
    )


def _choice(delta, finish_reason=None):
    return {"delta": delta, "index": 0, "finish_reason": finish_reason}


def _run_stream(monkeypatch, events, stop, start=10.0):
    clock = [start]
    monkeypatch.setattr(benchmark, "time", SimpleNamespace(perf_counter=lambda: clock[0]))

    async def stream():
        for timestamp, chunk in events:
            clock[0] = timestamp
            yield chunk
        clock[0] = stop

    async def create(**kwargs):
        return stream()

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    console = benchmark.make_console(1, 4, use_pbar=False)
    result = asyncio.run(benchmark.benchmark_one(client, "prompt", 4, "test-model", pbar=console))
    assert console.inflight_counter.current == 0
    assert console.queue_counter.current == 0
    return result


def _report(monkeypatch, results):
    logger = Mock(spec=logging.Logger)
    monkeypatch.setattr(benchmark, "logger", logger)
    benchmark.process_benchmark_results(results)
    return "\n".join(call.args[0] for call in logger.info.call_args_list)


def test_counts_only_nonempty_content_chunks(monkeypatch):
    result = _run_stream(
        monkeypatch,
        [
            (10.1, _chunk(_choice({"role": "assistant"}))),
            (10.5, _chunk(_choice({"content": "two words"}))),
            (10.6, _chunk(_choice({"content": ""}))),
            (11.0, _chunk(_choice({"content": " "}))),
            (11.2, _chunk(_choice({}, "length"))),
            (11.4, _chunk()),
        ],
        stop=12.0,
    )
    assert result.tics == [10.0, 10.5, 11.0]
    assert result.finished_at == 12.0
    report = _report(monkeypatch, [result])
    assert "Num content chunks: #2" in report
    assert "1.0000 content chunks/s" in report
    assert "token/s" not in report
    assert "Time to first content: 500.00 ms" in report
    assert "Inter-content-chunk latency: 500.00 ms" in report
    assert "E2E: 2.0000 s" in report


@pytest.mark.parametrize("content", [None, "single"])
def test_empty_or_single_content_response_has_no_inter_chunk_latency(monkeypatch, content):
    events = [(10.1, _chunk(_choice({"role": "assistant"})))]
    if content is not None:
        events.append((10.4, _chunk(_choice({"content": content}))))
    events.append((10.8, _chunk(_choice({}, "stop"))))
    result = _run_stream(monkeypatch, events, stop=11.0)
    report = _report(monkeypatch, [result])
    assert "Inter-content-chunk latency: n/a" in report
    if content is None:
        assert "Time to first content: n/a" in report
        assert "Num content chunks: #0" in report
    else:
        assert "Num content chunks: #1" in report
        assert "Time to first content: 400.00 ms" in report


def test_empty_result_list_has_no_throughput(monkeypatch):
    report = _report(monkeypatch, [])
    assert "Num requests: #0, Num content chunks: #0" in report
    assert "Throughput:" not in report


def test_throughput_uses_whole_stream_window(monkeypatch):
    first = _run_stream(
        monkeypatch,
        [(10.5, _chunk(_choice({"content": "a"}))), (10.8, _chunk(_choice({"content": "b"})))],
        stop=11.0,
    )
    second = _run_stream(
        monkeypatch,
        [(11.0, _chunk(_choice({"content": "c"})))],
        start=10.2,
        stop=12.0,
    )
    report = _report(monkeypatch, [second, first])
    assert "Num content chunks: #3" in report
    assert "1.5000 content chunks/s" in report
    assert "1.0000 req/s" in report
