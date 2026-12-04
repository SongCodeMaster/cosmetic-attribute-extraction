"""트랙 B: 리뷰 → 체감 속성 + 감성. SemEval-2016 SB1 방식으로 채점."""
from __future__ import annotations

import argparse
import csv
import json
import random
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

from src.cost import per_1000
from src.data import Review, gold_labels, ignored_keys, load_reviews, load_schema
from src.evaluate import bootstrap_ci, paired_bootstrap_diff, polarity_accuracy, set_prf
from src.extractors.review_llm import LLMReviewExtractor
from src.extractors.review_rule import RuleReviewExtractor
from src.llm import LLMClient

RES = Path("results")


def sample_reviews(reviews: list[Review], n: int, seed: int) -> list[Review]:
    """MainCategory 비율대로 층화 추출 (최대 잔여법)."""
    by = defaultdict(list)
    for r in sorted(reviews, key=lambda r: r.index):
        by[r.category].append(r)
    total = len(reviews)
    quota = {c: n * len(v) / total for c, v in by.items()}
    alloc = {c: int(q) for c, q in quota.items()}
    for c in sorted(quota, key=lambda c: quota[c] - alloc[c], reverse=True)[: n - sum(alloc.values())]:
        alloc[c] += 1
    rng = random.Random(seed)
    out = []
    for c in sorted(by):
        out += rng.sample(by[c], alloc[c])
    return out


def score_pair(pred: dict, gold: dict, category: str, schema: dict) -> tuple[dict, dict]:
    ign = ignored_keys(category, schema)
    return {k: v for k, v in pred.items() if k not in ign}, {k: v for k, v in gold.items() if k not in ign}


def run_parallel(fn, items, workers=8):
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(fn, items))


def joint_polarity(preds, golds) -> float:
    right = total = 0
    for p, g in zip(preds, golds):
        for k, v in g.items():
            if v is None or p.get(k) is None:
                continue
            total += 1
            right += int(p[k] == v)
    return right / total if total else 1.0


def per_attr(preds, golds, keys):
    rows = []
    for k in keys:
        tp = sum(1 for p, g in zip(preds, golds) if k in p and k in g)
        fp = sum(1 for p, g in zip(preds, golds) if k in p and k not in g)
        fn = sum(1 for p, g in zip(preds, golds) if k not in p and k in g)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        rows.append({"attr": k, "gold_n": tp + fn, "f1": round(2 * prec * rec / (prec + rec), 4) if prec + rec else 0.0})
    return rows


def main(cfg, fmt: bool, limit: int | None):
    schema = load_schema(cfg["schema_path"])
    keys = [a["key"] for a in schema["attributes"]]
    sample = sample_reviews(load_reviews(cfg["data_dir"]), cfg["track_b"]["sample"], cfg["seed"])
    if limit:
        sample = sample[:limit]
    RES.mkdir(exist_ok=True)
    (RES / "track_b_sample_ids.txt").write_text("\n".join(r.index for r in sample))
    golds = [gold_labels(r, schema) for r in sample]
    m, P, B, C = cfg["models"], cfg["prices"], cfg["budget_usd"], cfg["cache_dir"]
    small, large = LLMClient(m["small"], C, P, B), LLMClient(m["large"], C, P, B)
    if fmt:
        return format_experiment(cfg, schema, keys, sample, small)
    lex = RuleReviewExtractor("schema/lexicon_v1.json")
    methods = [lex, LLMReviewExtractor(small, "haiku_json", keys, schema),
               LLMReviewExtractor(large, "sonnet_json", keys, schema)]
    rows, all_attr = [], []
    for x in methods:
        t0 = time.time()
        raw = run_parallel(lambda r: x.extract(r.text, r.category, rid=r.index), sample)
        preds = [score_pair(p, g, r.category, schema)[0] for p, g, r in zip(raw, golds, sample)]
        secs = time.time() - t0
        extract_cost = x.cost
        det = set_prf([set(p) for p in preds], [set(g) for g in golds])
        pairs = list(zip(preds, golds))
        lo, hi = bootstrap_ci(pairs, lambda ps: set_prf([set(a) for a, _ in ps], [set(b) for _, b in ps])["f1"], seed=cfg["seed"])
        slot3 = None
        if x.name != "rule":
            pol = run_parallel(lambda rg: x.polarity_only(rg[0].text, rg[0].category,
                                                          [k for k, v in rg[1].items() if v is not None], rid=rg[0].index),
                               list(zip(sample, golds)))
            slot3 = round(polarity_accuracy(pol, golds), 4)
        rows.append({"method": x.name, "precision": round(det["precision"], 4), "recall": round(det["recall"], 4),
                     "f1": round(det["f1"], 4), "f1_ci_low": round(lo, 4), "f1_ci_high": round(hi, 4),
                     "polarity_acc_semeval": slot3, "polarity_acc_joint": round(joint_polarity(preds, golds), 4),
                     "n": len(sample), "cost_per_1000_usd": round(per_1000(extract_cost, len(sample)), 4),
                     "seconds": round(secs, 1)})
        for a in per_attr(preds, golds, keys):
            all_attr.append({"method": x.name, **a})
        (RES / f"track_b_preds_{x.name}.json").write_text(json.dumps(
            {r.index: p for r, p in zip(sample, preds)}, ensure_ascii=False))
        print(rows[-1], flush=True)
    write_csv(RES / "track_b.csv", rows)
    write_csv(RES / "track_b_attr.csv", all_attr)
    best = max((r for r in rows if r["method"] != "rule"), key=lambda r: r["f1"])["method"]
    errors_csv(cfg, sample, golds, best)


def errors_csv(cfg, sample, golds, method):
    preds = json.loads((RES / f"track_b_preds_{method}.json").read_text())
    wrong = [(r, g, preds[r.index]) for r, g in zip(sample, golds) if preds[r.index] != g]
    rng = random.Random(cfg["seed"])
    pick = rng.sample(wrong, min(cfg["track_b"]["error_sample"], len(wrong)))
    with open(RES / "track_b_errors.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["index", "category", "text", "gold", "pred", "missed", "extra", "judgment(기계오류/정답오류/애매함)", "memo"])
        for r, g, p in pick:
            w.writerow([r.index, r.category, r.text, json.dumps(g, ensure_ascii=False), json.dumps(p, ensure_ascii=False),
                        ",".join(sorted(set(g) - set(p))), ",".join(sorted(set(p) - set(g))), "", ""])


def format_experiment(cfg, schema, keys, sample, client):
    n, reps = cfg["track_b"]["format_sample"], cfg["track_b"]["format_repeats"]
    sub = sample[:n]
    out = []
    for mode in ("free", "json"):
        x = LLMReviewExtractor(client, "haiku_fmt", keys, schema, mode=mode)
        runs = [run_parallel(lambda r: x.extract(r.text, r.category, rid=r.index, repeat=i), sub) for i in range(reps)]
        if mode == "free":
            names = {name for run in runs for items in run for name, _ in items}
            norm = [[sorted(items) for items in run] for run in runs]
        else:
            names = {k for run in runs for d in run for k in d}
            norm = [[sorted(d.items()) for d in run] for run in runs]
        same = sum(1 for i in range(len(sub)) if all(norm[j][i] == norm[0][i] for j in range(reps)))
        out.append({"mode": mode, "distinct_attribute_names": len(names), "consistent_reviews": same,
                    "n": len(sub), "consistency": round(same / len(sub), 4),
                    "cost_usd": round(x.cost, 4)})
        if mode == "free":
            (RES / "track_b_format_free_names.txt").write_text("\n".join(sorted(names)))
        print(out[-1], flush=True)
    write_csv(RES / "track_b_format.csv", out)


def paired_report(cfg):
    """저장된 예측으로 방식 간 F1 차이의 paired bootstrap 95% 구간 (API 호출 없음)."""
    schema = load_schema(cfg["schema_path"])
    ids = (RES / "track_b_sample_ids.txt").read_text().split()
    by = {r.index: r for r in load_reviews(cfg["data_dir"])}
    golds = [set(gold_labels(by[i], schema)) for i in ids]
    preds = {m: json.loads((RES / f"track_b_preds_{m}.json").read_text()) for m in ("rule", "haiku_json", "sonnet_json")}
    f1 = lambda ps: set_prf([p for p, _ in ps], [g for _, g in ps])["f1"]
    rows = []
    for a, b in (("sonnet_json", "haiku_json"), ("haiku_json", "rule"), ("sonnet_json", "rule")):
        pa = [(set(preds[a][i]), g) for i, g in zip(ids, golds)]
        pb = [(set(preds[b][i]), g) for i, g in zip(ids, golds)]
        lo, hi = paired_bootstrap_diff(pa, pb, f1, seed=cfg["seed"])
        rows.append({"a": a, "b": b, "f1_diff": round(f1(pa) - f1(pb), 4), "ci_low": round(lo, 4), "ci_high": round(hi, 4)})
        print(rows[-1])
    write_csv(RES / "track_b_paired.csv", rows)


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--format", action="store_true")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--paired", action="store_true")
    a = ap.parse_args()
    if a.paired:
        paired_report(yaml.safe_load(open("config.yaml", encoding="utf-8")))
        raise SystemExit
    main(yaml.safe_load(open("config.yaml", encoding="utf-8")), a.format, a.limit)
