"""트랙 D: 전부 Sonnet vs 하이브리드(Haiku, 규칙 선처리 유무). 트랙 B 표본 300건 기준."""
from __future__ import annotations

import csv
from pathlib import Path

import yaml

from src.data import gold_labels, load_reviews, load_schema
from src.evaluate import set_prf
from src.llm import LLMClient
from src.pipeline import make_review_fn
from src.run_track_b import RES, joint_polarity, run_parallel, score_pair, write_csv

CONFIGS = [
    ("all_sonnet", {"title": "sonnet_zero", "review": "sonnet_json", "rule_prefilter": False}),
    ("hybrid_haiku", {"title": "regex", "review": "haiku_json", "rule_prefilter": False}),
    ("hybrid_haiku_prefilter", {"title": "regex", "review": "haiku_json", "rule_prefilter": True}),
]


def title_cost_per_1000():
    p = RES / "track_a.csv"
    if not p.exists():
        p = RES / "track_a_provisional.csv"  # 정답 검수 전: 비용은 정답과 무관하므로 그대로 사용
    if not p.exists():
        return {}
    return {r["method"]: float(r["cost_per_1000_usd"]) for r in csv.DictReader(open(p, encoding="utf-8-sig"))}


def main(cfg):
    schema = load_schema(cfg["schema_path"])
    ids = set((RES / "track_b_sample_ids.txt").read_text().split())
    all_reviews = load_reviews(cfg["data_dir"])
    sample = [r for r in all_reviews if r.index in ids]
    reviews_per_product = len(all_reviews) / len({r.product for r in all_reviews})
    golds = [gold_labels(r, schema) for r in sample]
    m, P, B, C = cfg["models"], cfg["prices"], cfg["budget_usd"], cfg["cache_dir"]
    clients = {"small": LLMClient(m["small"], C, P, B), "large": LLMClient(m["large"], C, P, B)}
    tcost = title_cost_per_1000()
    rows = []
    for name, pipe in CONFIGS:
        fn = make_review_fn({"pipeline": pipe}, schema, clients)
        before = fn.extractor.cost, fn.extractor.calls
        raw = run_parallel(fn, sample)
        cost = fn.extractor.cost - before[0]
        calls = fn.extractor.calls - before[1]
        preds = [score_pair(p, g, r.category, schema)[0] for p, g, r in zip(raw, golds, sample)]
        det = set_prf([set(p) for p in preds], [set(g) for g in golds])
        per_review = cost / len(sample)
        title = tcost.get(pipe["title"], 0.0 if pipe["title"] == "regex" else None)
        per_1000_products = None if title is None else round(title + per_review * reviews_per_product * 1000, 4)
        rows.append({"config": name, "title_method": pipe["title"], "review_method": pipe["review"],
                     "rule_prefilter": pipe["rule_prefilter"], "f1": round(det["f1"], 4),
                     "precision": round(det["precision"], 4), "recall": round(det["recall"], 4),
                     "polarity_acc_joint": round(joint_polarity(preds, golds), 4),
                     "llm_calls": calls, "n": len(sample),
                     "review_cost_per_1000_usd": round(per_review * 1000, 4),
                     "est_cost_per_1000_products_usd": per_1000_products})
        print(rows[-1], flush=True)
    write_csv(RES / "track_d.csv", rows)


if __name__ == "__main__":
    main(yaml.safe_load(open("config.yaml", encoding="utf-8")))
