"""LLM으로 상품명에서 제품 속성을 뽑는다. structured outputs로 형식을 강제한다."""
from __future__ import annotations

import hashlib
import json

from src.extractors.title_rule import FIELDS, PRODUCT_TYPES

PROMPT_VERSION = "a1"

SYSTEM = f"""너는 화장품 상품 카탈로그를 만드는 데이터 엔지니어다. 상품명 한 줄에서 제품 속성을 추출해 정규화한다.
규칙
- product_type: 다음 중 하나 또는 null. {", ".join(PRODUCT_TYPES)}
  여러 제품을 묶은 구성은 '세트'. 증정품이 붙은 단일 제품은 본품 유형.
- volume_value, volume_unit: 본품 1개의 용량과 단위(ml 또는 g). 괄호 안 증정분은 제외. 없거나 알 수 없으면 null.
- quantity: 'N개'로 적힌 본품 개수. 'N종 택1', '1+1', 괄호 안 구성은 null.
- 상품명의 '**'는 마스킹된 글자다. 추측하지 말고 보이는 정보만 쓴다."""

SCHEMA = {
    "type": "object",
    "properties": {
        "product_type": {"anyOf": [{"type": "string", "enum": PRODUCT_TYPES}, {"type": "null"}]},
        "volume_value": {"anyOf": [{"type": "number"}, {"type": "null"}]},
        "volume_unit": {"anyOf": [{"type": "string", "enum": ["ml", "g"]}, {"type": "null"}]},
        "quantity": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
    },
    "required": FIELDS,
    "additionalProperties": False,
}


def _norm(d: dict) -> dict:
    out = {f: d.get(f) for f in FIELDS}
    if out["product_type"] not in PRODUCT_TYPES:
        out["product_type"] = None
    if isinstance(out["volume_unit"], str):
        out["volume_unit"] = out["volume_unit"].lower()
    v = out["volume_value"]
    if isinstance(v, float) and v.is_integer():
        out["volume_value"] = int(v)
    return out


class LLMTitleExtractor:
    def __init__(self, client, name: str, few_shot: list[tuple[str, dict]] | None = None):
        self.client, self.name, self.few_shot = client, name, few_shot or []
        self.cost = 0.0
        self.calls = 0

    def _user(self, title: str) -> str:
        shots = "".join(f"상품명: {t}\n정답: {json.dumps(a, ensure_ascii=False)}\n\n" for t, a in self.few_shot)
        return f"{shots}상품명: {title}"

    def extract(self, title: str) -> dict:
        key = f"{self.name}|{PROMPT_VERSION}|{hashlib.md5(title.encode()).hexdigest()}"
        r = self.client.call(SYSTEM, self._user(title), key, schema=SCHEMA)
        self.cost += r.cost
        self.calls += 1
        return _norm(r.data if isinstance(r.data, dict) else {})
