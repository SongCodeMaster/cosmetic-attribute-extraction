"""Anthropic API 호출. 응답 캐시(jsonl), 재시도, 누적 비용 예산을 관리한다.

캐시 키는 호출자가 '방식|프롬프트버전|입력ID'로 만든다. 같은 키는 두 번 호출하지 않는다.
누적 비용은 cache_dir/spend.json에 기록되어 실행이 바뀌어도 이어진다.
"""
from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from src.cost import cost_usd

log = logging.getLogger(__name__)


class RetryableError(Exception):
    pass


class BudgetExceeded(Exception):
    pass


@dataclass
class LLMResult:
    data: dict | str
    input_tokens: int
    output_tokens: int
    cached: bool
    cost: float


def read_api_key(env_path=".env") -> str:
    if os.environ.get("ANTHROPIC_API_KEY"):
        return os.environ["ANTHROPIC_API_KEY"]
    m = re.search(r'ANTHROPIC_API_KEY\s*=\s*["\']?([^"\'\s]+)', Path(env_path).read_text())
    return m.group(1)


def _retryable(e: Exception) -> bool:
    if isinstance(e, RetryableError):
        return True
    try:
        import anthropic
        return isinstance(e, (anthropic.RateLimitError, anthropic.InternalServerError,
                              anthropic.APIConnectionError))
    except ImportError:
        return False


class LLMClient:
    def __init__(self, model: str, cache_dir, prices: dict, budget_usd: float, client=None,
                 max_retries: int = 5, max_tokens: int = 1024, sleep=time.sleep):
        self.model = model
        self.prices = prices
        self.budget = budget_usd
        self.max_retries = max_retries
        self.max_tokens = max_tokens
        self.sleep = sleep
        self.dir = Path(cache_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.cache_path = self.dir / f"{model}.jsonl"
        self.spend_path = self.dir / "spend.json"
        self.cache = {}
        self.lock = threading.Lock()
        if self.cache_path.exists():
            for line in self.cache_path.read_text(encoding="utf-8").splitlines():
                rec = json.loads(line)
                self.cache[rec["key"]] = rec
        if client is None:
            import anthropic
            client = anthropic.Anthropic(api_key=read_api_key())
        self.api = client

    def spent(self) -> float:
        return json.loads(self.spend_path.read_text())["usd"] if self.spend_path.exists() else 0.0

    def _add_spend(self, usd: float):
        self.spend_path.write_text(json.dumps({"usd": self.spent() + usd}))

    def call(self, system: str, user: str, cache_key: str, schema: dict | None = None,
             max_tokens: int | None = None, thinking: bool | None = None) -> LLMResult:
        """schema가 있으면 structured outputs(json_schema)로 형식을 강제하고 dict를 돌려준다."""
        if cache_key in self.cache:
            r = self.cache[cache_key]
            return LLMResult(r["data"], r["in"], r["out"], True, r["cost"])
        if self.spent() >= self.budget:
            raise BudgetExceeded(f"spent ${self.spent():.4f} >= budget ${self.budget}")
        kw = dict(model=self.model, max_tokens=max_tokens or self.max_tokens, system=system,
                  messages=[{"role": "user", "content": user}])
        if thinking is False:
            kw["thinking"] = {"type": "disabled"}
        if schema:
            kw["output_config"] = {"format": {"type": "json_schema", "schema": schema}}
        for attempt in range(self.max_retries + 1):
            try:
                resp = self.api.messages.create(**kw)
                break
            except Exception as e:  # noqa: BLE001
                if not _retryable(e) or attempt == self.max_retries:
                    raise
                log.warning("retry %d after %s", attempt + 1, type(e).__name__)
                self.sleep(2 ** attempt)
        text = "".join(b.text for b in resp.content if b.type == "text")
        data = text
        cacheable = getattr(resp, "stop_reason", None) != "max_tokens"
        if schema:
            try:
                data = json.loads(text)
            except json.JSONDecodeError:
                log.warning("invalid JSON for %s", cache_key)
                data, cacheable = {}, False
        it, ot = resp.usage.input_tokens, resp.usage.output_tokens
        c = cost_usd(self.model, it, ot, self.prices)
        rec = {"key": cache_key, "data": data, "in": it, "out": ot, "cost": c}
        with self.lock:
            if cacheable:  # 잘리거나 깨진 응답은 저장하지 않아 다음 실행에서 다시 시도
                with self.cache_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                self.cache[cache_key] = rec
            self._add_spend(c)
        return LLMResult(data, it, ot, False, c)
