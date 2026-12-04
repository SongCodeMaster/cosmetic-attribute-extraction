"""트랙 C: 상품 단위 카탈로그. (a) 리뷰마다 추출 후 집계 vs (b) 리뷰 묶음을 한 번에 집계."""
from __future__ import annotations

import json
import random
import time
from collections import defaultdict

import yaml

from src.aggregate import LLMProductAggregator, aggregate, compare_catalogs
from src.cost import per_1000
from src.data import gold_labels, ignored_keys, load_reviews, load_schema
from src.evaluate import set_prf
from src.extractors.review_llm import LLMReviewExtractor
from src.llm import LLMClient
from src.run_track_b import RES, run_parallel, write_csv


def pick_products(reviews, cfg):
    by = defaultdict(list)
    for r in reviews:
        by[r.product].append(r)
    eligible = sorted(p for p, rs in by.items() if len(rs) >= cfg["track_c"]["min_reviews"])
    chosen = random.Random(cfg["seed"]).sample(eligible, min(cfg["track_c"]["products"], len(eligible)))
    return {p: by[p] for p in sorted(chosen)}, len(eligible)


def main(cfg, dry=False):
    schema = load_schema(cfg["schema_path"])
    keys = [a["key"] for a in schema["attributes"]]
    prods, n_eligible = pick_products(load_reviews(cfg["data_dir"]), cfg)
    all_reviews = [r for rs in prods.values() for r in rs]
    print(f"eligible={n_eligible} chosen={len(prods)} reviews={len(all_reviews)}", flush=True)
    if dry:
        return
    gold = {p: aggregate([gold_labels(r, schema) for r in rs]) for p, rs in prods.items()}
    client = LLMClient(cfg["models"]["small"], cfg["cache_dir"], cfg["prices"], cfg["budget_usd"])
    jc = cfg["judge"]

    x = LLMReviewExtractor(client, "haiku_json", keys, schema)
    t0 = time.time()
    per = dict(zip([r.index for r in all_reviews],
                   run_parallel(lambda r: x.extract(r.text, r.category, rid=r.index), all_reviews)))
    a_secs = time.time() - t0
    pred_a = {p: aggregate([per[r.index] for r in rs]) for p, rs in prods.items()}
    rev_f1 = set_prf([set(per[r.index]) for r in all_reviews],
                     [set(gold_labels(r, schema)) for r in all_reviews])["f1"]

    agg = LLMProductAggregator(client, keys)
    t0 = time.time()
    items = list(prods.items())
    outs = run_parallel(lambda pr: agg.aggregate([r.text for r in pr[1]], pr[1][0].category, pid=pr[0]), items, workers=4)
    b_secs = time.time() - t0
    pred_b = {}
    for (p, rs), c in zip(items, outs):
        ign = ignored_keys(rs[0].category, schema)
        pred_b[p] = {k: v for k, v in c.items() if k not in ign}

    rows = []
    for name, pred, cost, secs in [("per_review_then_aggregate", pred_a, x.cost, a_secs),
                                   ("batch_one_call", pred_b, agg.cost, b_secs)]:
        r = compare_catalogs(pred, gold, jc)
        rows.append({"method": name, "products": len(prods), "reviews": len(all_reviews), "judged_cells": r["judged"],
                     "agreement": round(r["agreement"], 4), "miss_rate": round(r["miss_rate"], 4),
                     "ratio_mae": round(r["ratio_mae"], 4), "pred_judged_cells": r["pred_judged"], "extra_rate": round(r["extra_rate"], 4), "review_level_f1": round(rev_f1, 4) if name.startswith("per") else None,
                     "cost_usd": round(cost, 4), "cost_per_1000_products_usd": round(per_1000(cost, len(prods)), 4),
                     "seconds": round(secs, 1)})
        print(rows[-1], flush=True)
    write_csv(RES / "track_c.csv", rows)
    (RES / "track_c_catalogs.json").write_text(json.dumps({"gold": gold, "per_review": pred_a, "batch": pred_b},
                                                          ensure_ascii=False, indent=1))


if __name__ == "__main__":
    import sys
    main(yaml.safe_load(open("config.yaml", encoding="utf-8")), dry="--dry" in sys.argv)
