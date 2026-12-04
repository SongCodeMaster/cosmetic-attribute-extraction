import logging
from types import SimpleNamespace as NS
import pytest
from src.llm import LLMClient, BudgetExceeded, RetryableError
from src.cost import cost_usd, per_1000

PRICES = {"m": {"input": 1.0, "output": 5.0}}


class FakeAPI:
    """anthropic.Anthropic().messages.create 흉내."""
    def __init__(self, fail_times=0, tool=False):
        self.calls = 0
        self.fail_times = fail_times
        self.tool = tool
        self.messages = self

    def create(self, **kw):
        self.calls += 1
        if self.calls <= self.fail_times:
            raise RetryableError("429")
        block = NS(type="text", text='{"items": [1]}' if self.tool else "hello")
        return NS(content=[block], usage=NS(input_tokens=1000, output_tokens=100))


def make(tmp_path, api, budget=100.0):
    return LLMClient("m", tmp_path, client=api, prices=PRICES, budget_usd=budget, sleep=lambda s: None)


def test_cache_hit_skips_api(tmp_path):
    api = FakeAPI()
    c = make(tmp_path, api)
    c.call("s", "u", "k")
    second = c.call("s", "u", "k")
    assert api.calls == 1 and second.cached and second.data == "hello"


def test_retry_on_429(tmp_path):
    api = FakeAPI(fail_times=2)
    r = make(tmp_path, api).call("s", "u", "k")
    assert api.calls == 3 and r.data == "hello"


def test_cache_persists_across_instances(tmp_path):
    make(tmp_path, FakeAPI()).call("s", "u", "k")
    api2 = FakeAPI()
    r = make(tmp_path, api2).call("s", "u", "k")
    assert r.cached and api2.calls == 0


def test_schema_returns_dict(tmp_path):
    r = make(tmp_path, FakeAPI(tool=True)).call("s", "u", "k", schema={"type": "object"})
    assert r.data == {"items": [1]}


def test_budget_stops_calls(tmp_path):
    c = make(tmp_path, FakeAPI(), budget=0.0011)  # 한 번 호출 = 0.0015
    c.call("s", "u", "k1")
    with pytest.raises(BudgetExceeded):
        c.call("s", "u", "k2")


def test_cost():
    assert cost_usd("m", 1_000_000, 0, PRICES) == 1.0
    assert per_1000(0.5, 500) == 1.0


def test_key_never_logged(tmp_path, caplog, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-secret")
    caplog.set_level(logging.DEBUG)
    make(tmp_path, FakeAPI(fail_times=1)).call("s", "u", "k")
    assert "sk-ant" not in caplog.text


def test_bad_json_returns_empty(tmp_path):
    r = make(tmp_path, FakeAPI()).call("s", "u", "k", schema={"type": "object"})
    assert r.data == {}


def test_max_tokens_override(tmp_path):
    seen = {}

    class Rec(FakeAPI):
        def create(self, **kw):
            seen.update(kw)
            return super().create(**kw)

    make(tmp_path, Rec()).call("s", "u", "k", max_tokens=4096)
    assert seen["max_tokens"] == 4096


def test_disable_thinking_option(tmp_path):
    seen = {}

    class Rec(FakeAPI):
        def create(self, **kw):
            seen.update(kw)
            return super().create(**kw)

    make(tmp_path, Rec()).call("s", "u", "k", thinking=False)
    assert seen["thinking"] == {"type": "disabled"}


def test_invalid_json_not_cached(tmp_path):
    api = FakeAPI()
    c = make(tmp_path, api)
    c.call("s", "u", "k", schema={"type": "object"})
    c.call("s", "u", "k", schema={"type": "object"})
    assert api.calls == 2
