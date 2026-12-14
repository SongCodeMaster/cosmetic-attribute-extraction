"""트랙 A: 상품명 → 제품 속성. --draft는 정답 초안, 기본 실행은 4개 방식 채점."""
from __future__ import annotations

import argparse
import csv
import random
import time
from pathlib import Path

import yaml

from src.cost import per_1000
from src.data import load_reviews
from src.evaluate import bootstrap_ci, field_f1
from src.extractors.title_llm import LLMTitleExtractor
from src.extractors.title_rule import FIELDS, RegexTitleExtractor
from src.llm import LLMClient


def products(cfg) -> list[str]:
    return sorted({r.product for r in load_reviews(cfg["data_dir"])})


def _cast(row: dict) -> dict:
    out = {}
    for f in FIELDS:
        v = (row.get(f) or "").strip()
        if v == "":
            out[f] = None
        elif f == "volume_value":
            x = float(v)
            out[f] = int(x) if x.is_integer() else x
        elif f == "quantity":
            out[f] = int(v)
        else:
            out[f] = v
    return out


def write_draft(cfg, path: Path):
    x = RegexTitleExtractor()
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["product", *FIELDS, "check", "note"])
        w.writeheader()
        for p in products(cfg):
            d = x.extract(p)
            check = "확인" if d["purpose"] is None or ("기획" in p or "세트" in p or "(" in p) else ""
            w.writerow({"product": p, **{k: ("" if v is None else v) for k, v in d.items()}, "check": check, "note": ""})
    print(f"draft → {path}")


def load_gold(path: Path) -> dict[str, dict]:
    with path.open(encoding="utf-8-sig") as f:
        return {r["product"].strip(): _cast(r) for r in csv.DictReader(f)}


def both_labels(gold: dict[str, dict]) -> list[str]:
    """용도와 제형이 둘 다 있는 상품명. 유형 판단이 가장 어려운 행이라 Sonnet은 여기서만 비교한다."""
    return [t for t in sorted(gold) if gold[t]["purpose"] is not None and gold[t]["form"] is not None]


def _score(x, titles, gold, cfg, subset):
    t0 = time.time()
    cost0 = getattr(x, "cost", 0.0)
    preds = [x.extract(t) for t in titles]
    golds = [gold[t] for t in titles]
    f1 = field_f1(preds, golds, FIELDS)
    pairs = list(zip(preds, golds))
    macro = lambda ps: sum(field_f1([a for a, _ in ps], [b for _, b in ps], FIELDS).values()) / len(FIELDS)
    lo, hi = bootstrap_ci(pairs, macro, seed=cfg["seed"])
    cost = getattr(x, "cost", 0.0) - cost0
    row = {"subset": subset, "method": x.name, **{f"f1_{k}": round(v, 4) for k, v in f1.items()},
           "f1_macro": round(macro(pairs), 4), "ci_low": round(lo, 4), "ci_high": round(hi, 4),
           "n": len(titles), "cost_per_1000_usd": round(per_1000(cost, len(titles)), 4),
           "seconds": round(time.time() - t0, 1)}
    errs = [(t, p, g) for t, p, g in zip(titles, preds, golds) if p != g]
    return row, errs


def evaluate(cfg, gold_path="gold/product_titles.csv", tag=""):
    """전체(199개)는 정규식과 Haiku 두 방식, 용도·제형이 둘 다 있는 행은 네 방식 모두 채점한다."""
    gold = load_gold(Path(gold_path))
    titles = sorted(gold)
    rng = random.Random(cfg["seed"])
    shots_titles = rng.sample(titles, cfg["track_a"]["few_shot"])
    shots = [(t, gold[t]) for t in shots_titles]
    eval_titles = [t for t in titles if t not in shots_titles]
    hard = [t for t in both_labels(gold) if t in eval_titles]
    m, P, B, C = cfg["models"], cfg["prices"], cfg["budget_usd"], cfg["cache_dir"]
    small, large = LLMClient(m["small"], C, P, B), LLMClient(m["large"], C, P, B)
    regex = RegexTitleExtractor()
    hz, hf = LLMTitleExtractor(small, "haiku_zero"), LLMTitleExtractor(small, "haiku_fewshot", shots)
    sz = LLMTitleExtractor(large, "sonnet_zero")
    plan = [("all", x, eval_titles) for x in (regex, hz, hf)] + [("both_labels", x, hard) for x in (regex, hz, hf, sz)]
    rows = []
    for subset, x, ts in plan:
        row, errs = _score(x, ts, gold, cfg, subset)
        rows.append(row)
        with open(f"results/track_a{tag}_errors_{subset}_{x.name}.csv", "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["product", "pred", "gold"])
            w.writerows(errs)
        print(row)
    with open(f"results/track_a{tag}.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--draft", action="store_true")
    ap.add_argument("--gold", default="gold/product_titles.csv")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))
    if a.draft:
        write_draft(cfg, Path("gold/product_titles_draft.csv"))
    else:
        evaluate(cfg, a.gold, a.tag)
