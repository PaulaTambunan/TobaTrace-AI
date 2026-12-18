"""Tes pembatas laju, pengamat LLM, dan klasifikasi galat (Milestone 5), tanpa jaringan dan tanpa tidur nyata."""
import asyncio

import pytest

from src.llm_clients import LLMTurn, Message
from src.llm_guard import (ObservedLLM, RateLimitedLLM, RateLimitExceeded, classify_llm_error, wait_callback)
from src.offline import ScriptedLLM


class FakeTime:
    """Jam dan tidur palsu: tidur memajukan jam, sehingga tes cepat dan deterministik."""
    def __init__(self):
        self.now, self.sleeps = 0.0, []

    def clock(self):
        return self.now

    async def sleep(self, s):
        self.sleeps.append(s)
        self.now += s


def llm(max_calls=3, window=60.0, max_wait=45.0, ft=None):
    ft = ft or FakeTime()
    inner = ScriptedLLM(lambda m, t, s: LLMTurn(text="ok"))
    return RateLimitedLLM(inner, max_calls=max_calls, window=window, max_wait=max_wait,
                          clock=ft.clock, sleep=ft.sleep), ft, inner


def gen(l):
    return l.generate([Message("user", "x")], [], "s")


def test_calls_below_limit_do_not_wait():
    l, ft, inner = llm(max_calls=3)

    async def go():
        for _ in range(3):
            await gen(l)
    asyncio.run(go())
    assert ft.sleeps == [] and len(inner.calls) == 3 and l.usage() == (3, 3)


def test_call_over_limit_waits_until_window_frees():
    l, ft, _ = llm(max_calls=2, window=60.0, max_wait=120.0)

    async def go():
        for _ in range(3):
            await gen(l)
    asyncio.run(go())
    assert len(ft.sleeps) == 1 and ft.sleeps[0] == pytest.approx(60.0)  # tunggu sampai panggilan pertama kedaluwarsa


def test_window_slides_old_calls_expire():
    l, ft, _ = llm(max_calls=2, window=10.0)

    async def go():
        await gen(l); await gen(l)
        ft.now += 11  # semua panggilan lama sudah keluar jendela
        await gen(l)
    asyncio.run(go())
    assert ft.sleeps == []


def test_wait_is_reported_to_request_scoped_callback():
    l, ft, _ = llm(max_calls=1, window=20.0)
    seen = []

    async def go():
        wait_callback.set(seen.append)
        await gen(l); await gen(l)
    asyncio.run(go())
    assert seen == [pytest.approx(20.0)]


def test_callback_error_does_not_break_limiter():
    l, ft, _ = llm(max_calls=1, window=5.0)

    async def go():
        wait_callback.set(lambda s: 1 / 0)
        await gen(l); await gen(l)
    asyncio.run(go())
    assert len(ft.sleeps) == 1


def test_too_long_queue_is_rejected_instead_of_freezing():
    l, ft, _ = llm(max_calls=1, window=60.0, max_wait=30.0)

    async def go():
        await gen(l)
        await gen(l)
    with pytest.raises(RateLimitExceeded):
        asyncio.run(go())
    assert ft.sleeps == []  # menolak segera, tidak tidur


def test_concurrent_callers_are_served_without_exceeding_limit():
    l, ft, inner = llm(max_calls=2, window=10.0)
    starts = []

    async def one(i):
        await gen(l)
        starts.append(ft.now)

    async def go():
        await asyncio.gather(*(one(i) for i in range(6)))
    asyncio.run(go())
    assert len(inner.calls) == 6
    for t in starts:  # tidak pernah > 2 panggilan dalam jendela 10 dtk
        assert sum(1 for u in starts if t <= u < t + 10.0) <= 2


def test_invalid_config():
    with pytest.raises(ValueError):
        RateLimitedLLM(ScriptedLLM(lambda m, t, s: LLMTurn()), max_calls=0)


def test_observed_llm_reports_start_end_and_failure():
    log = []
    ok = ObservedLLM(ScriptedLLM(lambda m, t, s: LLMTurn(text="a")), lambda: log.append("start"),
                     lambda d, success: log.append(("end", success)))

    def boom(m, t, s):
        raise ConnectionError("putus")
    bad = ObservedLLM(ScriptedLLM(boom), None, lambda d, success: log.append(("end", success)))

    async def go():
        await ok.generate([], [], "")
        with pytest.raises(ConnectionError):
            await bad.generate([], [], "")
    asyncio.run(go())
    assert log == ["start", ("end", True), ("end", False)] and ok.calls == 1


@pytest.mark.parametrize("err,code", [
    ("429 RESOURCE_EXHAUSTED quota exceeded", "QUOTA"),
    (RateLimitExceeded("antre"), "QUOTA"),
    ("LLM gagal: ClientError: 403 PERMISSION_DENIED API key not valid", "AUTH"),
    ("ServerError: 503 UNAVAILABLE model overloaded", "SERVER"),
    (TimeoutError("timed out"), "TIMEOUT"),
    (ConnectionError("Connection refused"), "NETWORK"),
    ("sesuatu yang aneh", "UNKNOWN"),
])
def test_classify_llm_error(err, code):
    c, msg = classify_llm_error(err)
    assert c == code and len(msg) > 20 and "Traceback" not in msg
