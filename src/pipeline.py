"""트랙 D: config의 pipeline 설정대로 추출기를 골라 카탈로그를 만든다.

pipeline.title: regex | haiku_zero | haiku_fewshot | sonnet_zero
pipeline.review: rule | haiku_json | sonnet_json
pipeline.rule_prefilter: True면 키워드 규칙이 속성을 하나도 못 찾은 리뷰는 LLM을 부르지 않는다
"""
from __future__ import annotations

from collections import defaultdict

from src.aggregate import aggregate
from src.extractors.review_llm import LLMReviewExtractor
from src.extractors.review_rule import RuleReviewExtractor
from src.extractors.title_llm import LLMTitleExtractor
from src.extractors.title_rule import RegexTitleExtractor

LEXICON = "schema/lexicon_v1.json"


def make_title_extractor(cfg, clients):
    name = cfg["pipeline"]["title"]
    if name == "regex":
        return RegexTitleExtractor()
    size = "large" if name.startswith("sonnet") else "small"
    return LLMTitleExtractor(clients[size], name)


def make_review_fn(cfg, schema, clients):
    keys = [a["key"] for a in schema["attributes"]]
    name, pre = cfg["pipeline"]["review"], cfg["pipeline"].get("rule_prefilter", False)
    rule = RuleReviewExtractor(LEXICON)
    if name == "rule":
        return lambda r: rule.extract(r.text, r.category)
    llm = LLMReviewExtractor(clients["large" if name.startswith("sonnet") else "small"], name, keys, schema)

    def fn(r):
        if pre and not rule.extract(r.text, r.category):
            return {}
        return llm.extract(r.text, r.category, rid=r.index)
    fn.extractor = llm
    return fn


def build_catalog(reviews, cfg, schema, clients) -> list[dict]:
    title_x = make_title_extractor(cfg, clients)
    review_fn = make_review_fn(cfg, schema, clients)
    by = defaultdict(list)
    for r in reviews:
        by[r.product].append(r)
    out = []
    for product in sorted(by):
        rs = by[product]
        out.append({
            "product_name": product,
            "category": rs[0].category,
            "schema_version": schema["version"],
            "product_attributes": title_x.extract(product),
            "perceived_attributes": aggregate([review_fn(r) for r in rs]),
            "review_count": len(rs),
        })
    return out
