"""트랙 C: 리뷰 단위 결과를 상품 단위 카탈로그(개수)로 모으고, 판정·비교한다 (SemEval SB2 방식)."""
from __future__ import annotations

import hashlib
import json
import re

Counts = dict[str, dict[str, int]]
LABEL = {1: "positive", -1: "negative", 0: "neutral"}


def _empty() -> dict[str, int]:
    return {"positive": 0, "negative": 0, "neutral": 0}


def aggregate(per_review: list[dict[str, int | None]]) -> Counts:
    """리뷰 단위로 센다. None(리뷰 안에서 엇갈림)은 세지 않는다."""
    out: Counts = {}
    for d in per_review:
        for k, v in d.items():
            if v is None:
                continue
            out.setdefault(k, _empty())[LABEL[v]] += 1
    return out


def merge(a: Counts, b: Counts) -> Counts:
    out: Counts = {}
    for src in (a, b):
        for k, c in src.items():
            t = out.setdefault(k, _empty())
            for lab, n in c.items():
                t[lab] += n
    return out


def pos_ratio(c: dict[str, int]) -> float | None:
    d = c["positive"] + c["negative"]
    return c["positive"] / d if d else None


def judge(c: dict[str, int], cfg: dict) -> str | None:
    """긍정 비율 = 긍정/(긍정+부정). 중립은 제외. 언급(긍정+부정) min_mentions 미만이면 None."""
    if c["positive"] + c["negative"] < cfg["min_mentions"]:
        return None
    r = pos_ratio(c)
    if r >= cfg["pos"]:
        return "positive"
    if r <= cfg["neg"]:
        return "negative"
    return "conflict"


def compare_catalogs(pred: dict[str, Counts], gold: dict[str, Counts], cfg: dict) -> dict:
    """정답에서 판정된 (상품, 속성) 칸만 채점."""
    judged = agree = missed = 0
    errs = []
    for pid, gc in gold.items():
        for k, c in gc.items():
            gj = judge(c, cfg)
            if gj is None:
                continue
            judged += 1
            pc = pred.get(pid, {}).get(k)
            if pc is None or pc["positive"] + pc["negative"] == 0:
                missed += 1
                continue
            agree += int(judge(pc, cfg) == gj)
            errs.append(abs(pos_ratio(pc) - pos_ratio(c)))
    pred_judged = extra = 0
    for pid, pc in pred.items():
        for k, c in pc.items():
            if judge(c, cfg) is None:
                continue
            pred_judged += 1
            g = gold.get(pid, {}).get(k)
            extra += int(g is None or judge(g, cfg) is None)
    return {"judged": judged, "agreement": agree / judged if judged else 1.0,
            "pred_judged": pred_judged, "extra_rate": extra / pred_judged if pred_judged else 0.0,
            "miss_rate": missed / judged if judged else 0.0,
            "ratio_mae": sum(errs) / len(errs) if errs else 0.0}


SYSTEM = """너는 한 상품의 리뷰 묶음을 읽고 상품 카탈로그용 체감 속성 집계를 만든다.
속성마다 그 속성을 긍정/부정/중립으로 평가한 리뷰 수를 센다. 한 리뷰는 한 속성에 한 번만 센다. 언급이 없으면 0.
속성 목록 (key): {keys}
출력: 언급된 속성만 담은 JSON 객체 하나. 값은 [긍정 수, 부정 수, 중립 수]. 다른 말은 쓰지 않는다.
예: {{"scent": [12, 3, 0], "price": [5, 0, 1]}}
(구조화 출력 스키마는 속성 25개 집계에서 API 문법 한도를 넘어 쓰지 않음)"""


class LLMProductAggregator:
    """리뷰 묶음을 한 번에 읽혀 속성별 개수를 받는다."""

    max_tokens = 4096  # 속성 25개 집계 JSON이 1024토큰을 넘어 잘린 문제 대응

    def __init__(self, client, keys: list[str], name: str = "batch"):
        self.client, self.keys, self.name = client, keys, name
        self.cost, self.calls = 0.0, 0

    def aggregate(self, texts: list[str], category: str, pid: str) -> Counts:
        user = "\n\n".join(f"[리뷰 {i + 1}]\n{t}" for i, t in enumerate(texts))
        key = f"{self.name}|c6|{hashlib.md5(pid.encode()).hexdigest()}|{len(texts)}"
        r = self.client.call(SYSTEM.format(keys=", ".join(self.keys)), user, key, schema=None,
                             max_tokens=self.max_tokens, thinking=False)
        self.cost += r.cost
        self.calls += 1
        out: Counts = {}
        m = re.search(r"\{.*\}", r.data, re.S) if isinstance(r.data, str) else None
        try:
            data = json.loads(m.group(0)) if m else {}
        except json.JSONDecodeError:
            data = {}
        for k in self.keys:
            v = data.get(k)
            if isinstance(v, list) and len(v) == 3:
                try:
                    c = dict(zip(("positive", "negative", "neutral"), (max(0, int(x)) for x in v)))
                except (TypeError, ValueError):
                    continue
                if sum(c.values()):
                    out[k] = c
        return out
