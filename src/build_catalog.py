"""config의 pipeline 설정으로 전체 상품 카탈로그(results/catalog.json)를 만든다."""
from __future__ import annotations

import json

import yaml

from src.data import load_reviews, load_schema
from src.llm import LLMClient
from src.pipeline import build_catalog, make_review_fn
from src.run_track_b import RES, run_parallel


def main(cfg):
    schema = load_schema(cfg["schema_path"])
    reviews = load_reviews(cfg["data_dir"])
    m, P, B, C = cfg["models"], cfg["prices"], cfg["budget_usd"], cfg["cache_dir"]
    clients = {"small": LLMClient(m["small"], C, P, B), "large": LLMClient(m["large"], C, P, B)}
    run_parallel(make_review_fn(cfg, schema, clients), reviews)  # 캐시를 병렬로 채움
    catalog = build_catalog(reviews, cfg, schema, clients)
    (RES / "catalog.json").write_text(json.dumps(catalog, ensure_ascii=False, indent=1))
    print(f"products={len(catalog)} reviews={len(reviews)} spent=${clients['small'].spent():.4f}")


if __name__ == "__main__":
    main(yaml.safe_load(open("config.yaml", encoding="utf-8")))
