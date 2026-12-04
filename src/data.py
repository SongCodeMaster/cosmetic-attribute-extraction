"""AI Hub 리뷰를 읽고 정답 라벨을 스키마 v1(25개 영문 키)로 바꾼다."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

EXCLUDE = "__EXCLUDE__"


@dataclass
class Review:
    index: str
    text: str
    product: str
    category: str
    source: str
    raw_aspects: list[tuple[str, int]] = field(default_factory=list)


def load_schema(path) -> dict:
    schema = json.loads(Path(path).read_text(encoding="utf-8"))
    schema["_ko2key"] = {a["ko"]: a["key"] for a in schema["attributes"]}
    return schema


def load_reviews(data_dir) -> list[Review]:
    reviews = []
    for f in sorted(Path(data_dir).rglob("*.json")):
        for r in json.loads(f.read_text(encoding="utf-8")):
            reviews.append(Review(
                index=str(r["Index"]),
                text=r["RawText"],
                product=r["ProductName"].strip(),
                category=r["MainCategory"],
                source=r["Source"],
                raw_aspects=[(a["Aspect"], int(a["SentimentPolarity"])) for a in r["Aspects"]],
            ))
    return reviews


def map_aspect(raw: str, category: str, schema: dict) -> str | None:
    """원본 라벨 이름을 영문 키로. 제외 대상이면 None."""
    if raw in schema["exclude_lt50"]:
        return None
    if raw in schema["conditional"]:
        ko = schema["conditional"][raw].get(category, EXCLUDE)
        if ko == EXCLUDE:
            return None
    else:
        ko = schema["merge"].get(raw, raw)
    return schema["_ko2key"].get(ko)


def ignored_keys(category: str, schema: dict) -> set[str]:
    """정답과 예측 양쪽에서 무시할 속성 (예: 남성화장품의 moisture)."""
    return set(schema.get("ignore_on_both_sides", {}).get(category, []))


def gold_labels(review: Review, schema: dict) -> dict[str, int | None]:
    """리뷰 하나의 정답. 같은 속성의 감성이 엇갈리면 None."""
    seen: dict[str, set[int]] = {}
    for raw, pol in review.raw_aspects:
        key = map_aspect(raw, review.category, schema)
        if key is None or key in ignored_keys(review.category, schema):
            continue
        seen.setdefault(key, set()).add(pol)
    return {k: (next(iter(v)) if len(v) == 1 else None) for k, v in seen.items()}


def _stats(cfg_path="config.yaml"):
    import yaml
    cfg = yaml.safe_load(Path(cfg_path).read_text(encoding="utf-8"))
    schema = load_schema(cfg["schema_path"])
    reviews = load_reviews(cfg["data_dir"])
    counts = Counter()
    for r in reviews:
        for raw, _ in r.raw_aspects:
            key = map_aspect(raw, r.category, schema)
            if key and key not in ignored_keys(r.category, schema):
                counts[key] += 1
    print(f"reviews={len(reviews)} products={len({r.product for r in reviews})} attributes={len(counts)}")
    print(f"moisture={counts['moisture']}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--stats", action="store_true")
    if p.parse_args().stats:
        _stats()
