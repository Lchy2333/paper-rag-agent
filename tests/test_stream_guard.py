"""队列空闲期间取消、首响应期限及流消息兼容性。"""
import queue
import threading

import pytest

from core import stream_guard
from core.stream_guard import GenerationCancelled, iter_stream_with_guard


@pytest.mark.parametrize("emit_first", [False, True])
def test_cancel_while_upstream_is_blocked(emit_first):
    cancel = threading.Event()
    blocked = threading.Event()
    release = threading.Event()
    producer_done = threading.Event()
    consumer_done = threading.Event()
    first_consumed = threading.Event()
    chunks, errors = [], []

    def upstream():
        try:
            if emit_first:
                yield "first"
            blocked.set()
            release.wait()
        finally:
            producer_done.set()

    def consume():
        try:
            for chunk in iter_stream_with_guard(upstream(), 5, cancel):
                chunks.append(chunk)
                first_consumed.set()
        except BaseException as exc:
            errors.append(exc)
        finally:
            consumer_done.set()

    consumer = threading.Thread(target=consume, daemon=True)
    consumer.start()
    try:
        assert blocked.wait(2)
        if emit_first:
            assert first_consumed.wait(2)
        cancel.set()
        # 上游仍未返回，消费者应结束；为 CI 调度留余量。
        assert consumer_done.wait(1.5)
        assert len(errors) == 1
        assert isinstance(errors[0], GenerationCancelled)
        assert chunks == (["first"] if emit_first else [])
        assert not release.is_set()
    finally:
        release.set()
        consumer.join(2)
        assert producer_done.wait(2)


@pytest.mark.parametrize("with_cancel", [False, True])
def test_first_response_deadline_is_not_reset(monkeypatch, with_cancel):
    clock = [0.0]
    waits = []

    class EmptyQueue:
        def __init__(self, maxsize):
            pass

        def get(self, timeout):
            waits.append(timeout)
            clock[0] += timeout
            raise queue.Empty

    class NoWorker:
        def __init__(self, **kwargs):
            pass

        def start(self):
            pass

    monkeypatch.setattr(stream_guard.queue, "Queue", EmptyQueue)
    monkeypatch.setattr(stream_guard.threading, "Thread", NoWorker)
    monkeypatch.setattr(stream_guard.time, "monotonic", lambda: clock[0])
    cancel = threading.Event() if with_cancel else None

    with pytest.raises(TimeoutError, match="首 token 超时"):
        next(iter_stream_with_guard(iter(()), 1.2, cancel))

    assert clock[0] == pytest.approx(1.2)
    assert waits == pytest.approx([0.5, 0.5, 0.2] if with_cancel else [1.2])


def test_chunks_and_end_remain_in_order():
    assert list(iter_stream_with_guard(iter(["a", "b", "c"]), 1, threading.Event())) == [
        "a", "b", "c"
    ]


def test_upstream_error_is_preserved():
    error = ValueError("upstream failed")

    def upstream():
        yield "first"
        raise error

    stream = iter_stream_with_guard(upstream(), 1, threading.Event())
    assert next(stream) == "first"
    with pytest.raises(ValueError) as caught:
        next(stream)
    assert caught.value is error
