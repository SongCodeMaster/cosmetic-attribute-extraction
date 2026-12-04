from collections import Counter
from src.data import Review, load_schema
from src.extractors.review_llm import parse_items, LLMReviewExtractor
from src.extractors.review_rule import RuleReviewExtractor
from src.llm import LLMResult
from src.run_track_b import sample_reviews, score_pair
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
S = load_schema(ROOT / "schema" / "schema_v1.json")
KEYS = [a["key"] for a in S["attributes"]]
R = RuleReviewExtractor(ROOT / "schema" / "lexicon_v1.json")


def test_drop_unknown_attr():
    assert parse_items({"items": [{"attr": "bogus", "polarity": 1}]}, KEYS) == {}


def test_bad_json_no_crash():
    assert parse_items("not json", KEYS) == {}


def test_conflicting_prediction_becomes_none():
    d = {"items": [{"attr": "scent", "polarity": 1}, {"attr": "scent", "polarity": -1}]}
    assert parse_items(d, KEYS) == {"scent": None}


def test_men_moisture_ignored():
    pred, gold = score_pair({"moisture": 1, "scent": 1}, {"scent": 1}, "남성화장품", S)
    assert "moisture" not in pred and pred == {"scent": 1}


def test_stratified_sample():
    revs = [Review(str(i), "", "p", "A" if i < 80 else "B", "s") for i in range(100)]
    s = sample_reviews(revs, 10, seed=42)
    assert Counter(r.category for r in s) == {"A": 8, "B": 2}
    assert [r.index for r in s] == [r.index for r in sample_reviews(revs, 10, seed=42)]


def test_rule_negative():
    assert R.extract("향이 별로예요", "스킨케어")["scent"] == -1


def test_rule_positive():
    assert R.extract("바르면 촉촉해요", "스킨케어")["moisture"] == 1


def test_rule_no_irritation_is_positive():
    assert R.extract("자극이 없어서 좋아요", "스킨케어")["irritation"] == 1


class Fake:
    model = "fake"

    def call(self, system, user, cache_key, schema=None):
        self.key = cache_key
        return LLMResult({"items": [{"attr": "scent", "polarity": 1}]}, 1, 1, False, 0.01)


def test_llm_extractor_repeat_changes_cache_key():
    f = Fake()
    x = LLMReviewExtractor(f, "h", KEYS, S)
    x.extract("향 좋아요", "스킨케어", rid="1", repeat=2)
    assert f.key.endswith("|1|r2") and x.cost == 0.01


def test_parse_items_odd_shapes_do_not_crash():
    assert parse_items({"items": None}, KEYS) == {}
    assert parse_items({"items": ["x", {"attr": "scent", "polarity": True}]}, KEYS) == {}
