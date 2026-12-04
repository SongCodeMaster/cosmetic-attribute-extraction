"""LLM으로 리뷰에서 체감 속성과 감성을 뽑는다 (트랙 B). json 모드는 스키마 강제, free 모드는 형식 실험용."""
from __future__ import annotations

import json
import re

from src.data import ignored_keys

PROMPT_VERSION = "b1"


def system_prompt(schema: dict) -> str:
    lines = "\n".join(f"- {a['key']}: {a['ko']}" for a in schema["attributes"])
    return f"""너는 화장품 리뷰를 읽고 상품 카탈로그의 체감 속성을 추출한다.
리뷰에서 작성자가 평가한 속성과 그 감성을 모두 찾는다.
속성 목록 (key: 한국어 이름)
{lines}
감성: 1 긍정, 0 중립, -1 부정. 리뷰에 근거가 없는 속성은 넣지 않는다."""


FREE_SYSTEM = """너는 화장품 리뷰를 읽고 작성자가 평가한 속성과 감성을 추출한다.
속성 이름은 자유롭게 짓는다. 다른 말 없이 JSON 배열만 출력한다. 예: [{"속성": "향", "감성": "긍정"}]"""


def item_schema(keys: list[str]) -> dict:
    return {"type": "object", "additionalProperties": False, "required": ["items"],
            "properties": {"items": {"type": "array", "items": {
                "type": "object", "additionalProperties": False, "required": ["attr", "polarity"],
                "properties": {"attr": {"type": "string", "enum": keys},
                               "polarity": {"type": "integer", "enum": [-1, 0, 1]}}}}}}


def parse_items(data, keys: list[str]) -> dict[str, int | None]:
    """구조화 출력을 속성→감성으로. 모르는 속성은 버리고, 같은 속성이 엇갈리면 None."""
    if not isinstance(data, dict):
        return {}
    out: dict[str, int | None] = {}
    for it in data.get("items") or []:
        if not isinstance(it, dict):
            continue
        k, p = it.get("attr"), it.get("polarity")
        if k not in keys or isinstance(p, bool) or p not in (-1, 0, 1):
            continue
        out[k] = p if out.get(k, p) == p else None
    return out


def parse_free(text) -> list[tuple[str, str]]:
    if not isinstance(text, str):
        return []
    m = re.search(r"\[.*\]", text, re.S)
    try:
        arr = json.loads(m.group(0)) if m else []
    except json.JSONDecodeError:
        return []
    return [(str(x.get("속성", "")).strip(), str(x.get("감성", "")).strip()) for x in arr if isinstance(x, dict)]


class LLMReviewExtractor:
    def __init__(self, client, name: str, keys: list[str], schema: dict, mode: str = "json"):
        self.client, self.name, self.keys, self.schema, self.mode = client, name, keys, schema, mode
        self.cost, self.calls = 0.0, 0

    def _call(self, system, user, key, schema=None):
        r = self.client.call(system, user, key, schema=schema)
        self.cost += r.cost
        self.calls += 1
        return r.data

    def extract(self, text: str, category: str, rid: str = "", repeat: int = 0):
        key = f"{self.name}|{self.mode}|{PROMPT_VERSION}|{rid}|r{repeat}"
        if self.mode == "free":
            return parse_free(self._call(FREE_SYSTEM, text, key))
        data = self._call(system_prompt(self.schema), text, key, item_schema(self.keys))
        ign = ignored_keys(category, self.schema)
        return {k: v for k, v in parse_items(data, self.keys).items() if k not in ign}

    def polarity_only(self, text: str, category: str, keys: list[str], rid: str = "") -> dict[str, int | None]:
        """SemEval Slot3 방식: 정답 속성을 알려주고 감성만 판정."""
        if not keys:
            return {}
        names = ", ".join(f"{k}({next(a['ko'] for a in self.schema['attributes'] if a['key'] == k)})" for k in keys)
        user = f"다음 속성 각각에 대한 감성만 판정하라: {names}\n\n리뷰:\n{text}"
        key = f"{self.name}|pol|{PROMPT_VERSION}|{rid}"
        return parse_items(self._call(system_prompt(self.schema), user, key, item_schema(keys)), keys)
