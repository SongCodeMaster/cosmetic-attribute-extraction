"""채점 함수. SemEval-2016 ABSA(micro F1, 감성 accuracy)와 WDC-PAVE(필드 정확 일치 F1) 기준."""
from __future__ import annotations

import random
from typing import Callable


def _f1(tp: int, fp: int, fn: int) -> dict:
    p = tp / (tp + fp) if tp + fp else 1.0
    r = tp / (tp + fn) if tp + fn else 1.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": p, "recall": r, "f1": f, "tp": tp, "fp": fp, "fn": fn}


def set_prf(pred: list[set[str]], gold: list[set[str]]) -> dict:
    """속성 탐지 micro P/R/F1. 리뷰마다 속성 집합을 비교해 합산."""
    tp = fp = fn = 0
    for p, g in zip(pred, gold):
        tp += len(p & g)
        fp += len(p - g)
        fn += len(g - p)
    return _f1(tp, fp, fn)


def polarity_accuracy(pred: list[dict[str, int]], gold: list[dict[str, int | None]]) -> float:
    """정답 속성 기준 감성 정확도. 정답이 None(엇갈림)인 속성은 제외, 예측 누락은 오답."""
    right = total = 0
    for p, g in zip(pred, gold):
        for k, v in g.items():
            if v is None:
                continue
            total += 1
            right += int(p.get(k) == v)
    return right / total if total else 1.0


def field_f1(pred: list[dict], gold: list[dict], fields: list[str]) -> dict[str, float]:
    """필드별 정확 일치 F1. 둘 다 None이면 계산에서 제외."""
    out = {}
    for f in fields:
        tp = fp = fn = 0
        for p, g in zip(pred, gold):
            pv, gv = p.get(f), g.get(f)
            if pv is None and gv is None:
                continue
            if pv is not None and pv == gv:
                tp += 1
                continue
            if pv is not None:
                fp += 1
            if gv is not None:
                fn += 1
        out[f] = _f1(tp, fp, fn)["f1"]
    return out


def bootstrap_ci(items: list, metric: Callable[[list], float], n: int = 1000, seed: int = 42,
                 alpha: float = 0.05) -> tuple[float, float]:
    """항목을 복원 추출해 지표의 95% 신뢰구간을 낸다."""
    rng = random.Random(seed)
    stats = sorted(metric([items[rng.randrange(len(items))] for _ in items]) for _ in range(n))
    return stats[int(n * alpha / 2)], stats[int(n * (1 - alpha / 2)) - 1]


def paired_bootstrap_diff(a: list, b: list, metric: Callable[[list], float], n: int = 1000, seed: int = 42,
                          alpha: float = 0.05) -> tuple[float, float]:
    """같은 표본에서 두 방식의 지표 차이(a - b) 95% 구간. 같은 인덱스를 함께 복원 추출한다."""
    rng = random.Random(seed)
    m = len(a)
    diffs = []
    for _ in range(n):
        idx = [rng.randrange(m) for _ in range(m)]
        diffs.append(metric([a[i] for i in idx]) - metric([b[i] for i in idx]))
    diffs.sort()
    return diffs[int(n * alpha / 2)], diffs[int(n * (1 - alpha / 2)) - 1]
