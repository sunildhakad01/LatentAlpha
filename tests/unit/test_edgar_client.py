import httpx
import pytest

from latentalpha.data.edgar import USER_AGENT_VARIABLE, EdgarClient


class FakeTime:
    def __init__(self):
        self.now, self.sleeps = 0.0, []

    def clock(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


def client(tmp_path, statuses, seen=None):
    timer, queue = FakeTime(), list(statuses)

    def handler(request):
        if seen is not None:
            seen.append((timer.now, request))
        status = queue.pop(0)
        if status == "drop":
            raise httpx.ConnectError("dropped")
        return httpx.Response(status, json={"cik": 1})

    made = EdgarClient(
        tmp_path,
        user_agent="test-suite",
        transport=httpx.MockTransport(handler),
        clock=timer.clock,
        sleep=timer.sleep,
    )
    return made, timer


def test_identity_is_required(tmp_path, monkeypatch):
    monkeypatch.delenv(USER_AGENT_VARIABLE, raising=False)
    with pytest.raises(ValueError, match=USER_AGENT_VARIABLE):
        EdgarClient(tmp_path)


def test_requests_are_identified_spaced_and_cached(tmp_path):
    seen = []
    edgar, _ = client(tmp_path, [200, 200, 200], seen)
    for cik in (1, 2, 3, 1, 2):
        edgar.company_facts(cik)
    times = [t for t, _ in seen]
    assert times == [0.0, 0.5, 1.0]  # two per second; repeats come from the cache
    assert seen[0][1].headers["user-agent"] == "test-suite"
    assert seen[0][1].url.path == "/api/xbrl/companyfacts/CIK0000000001.json"


def test_transient_failures_back_off_exponentially(tmp_path):
    edgar, timer = client(tmp_path, [503, "drop", 429, 200])
    assert edgar.company_facts(1) == {"cik": 1}
    assert timer.sleeps == [1.0, 2.0, 4.0]


def test_permanent_errors_are_not_retried_or_cached(tmp_path):
    edgar, timer = client(tmp_path, [404])
    with pytest.raises(httpx.HTTPStatusError):
        edgar.company_facts(1)
    assert timer.sleeps == []
    assert list(tmp_path.iterdir()) == []


def test_retries_are_bounded(tmp_path):
    edgar, _ = client(tmp_path, [503] * 5)
    with pytest.raises(httpx.HTTPStatusError):
        edgar.company_facts(1)
