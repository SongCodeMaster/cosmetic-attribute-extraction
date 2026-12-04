from src.aggregate import aggregate, judge, compare_catalogs, merge, LLMProductAggregator
from src.llm import LLMResult

C = {"pos": 0.6, "neg": 0.4, "min_mentions": 3}


def test_judge_positive():
    assert judge({"positive": 22, "negative": 6, "neutral": 0}, C) == "positive"


def test_judge_negative():
    assert judge({"positive": 1, "negative": 5, "neutral": 0}, C) == "negative"


def test_judge_conflict():
    assert judge({"positive": 5, "negative": 6, "neutral": 0}, C) == "conflict"


def test_judge_min_mentions():
    assert judge({"positive": 2, "negative": 0, "neutral": 5}, C) is None


def test_neutral_not_in_ratio():
    assert judge({"positive": 3, "negative": 1, "neutral": 10}, C) == "positive"


def test_aggregate_ignores_none():
    c = aggregate([{"scent": 1}, {"scent": -1, "price": None}, {"scent": 0}])
    assert c == {"scent": {"positive": 1, "negative": 1, "neutral": 1}}


def test_counts_are_additive():
    a, b = [{"scent": 1}], [{"scent": -1}, {"price": 1}]
    assert aggregate(a + b) == merge(aggregate(a), aggregate(b))


def test_compare_skips_gold_none():
    gold = {"p": {"scent": {"positive": 9, "negative": 1, "neutral": 0}, "price": {"positive": 1, "negative": 0, "neutral": 0}}}
    pred = {"p": {"scent": {"positive": 7, "negative": 3, "neutral": 0}}}
    r = compare_catalogs(pred, gold, C)
    assert r["judged"] == 1 and r["agreement"] == 1.0 and r["miss_rate"] == 0.0
    assert abs(r["ratio_mae"] - 0.2) < 1e-9


def test_compare_missing_attr_is_miss():
    gold = {"p": {"scent": {"positive": 9, "negative": 1, "neutral": 0}}}
    r = compare_catalogs({"p": {}}, gold, C)
    assert r["miss_rate"] == 1.0 and r["agreement"] == 0.0


class Fake:
    model = "fake"

    def call(self, system, user, cache_key, schema=None, max_tokens=None, thinking=None):
        self.schema_arg = schema
        return LLMResult('결과: {"scent": [3, 1, 0], "price": [0, 0, 0], "bogus": [1, 0, 0]}', 1, 1, False, 0.02)


def test_llm_product_aggregator_filters_unknown():
    x = LLMProductAggregator(Fake(), ["scent", "price"])
    assert x.aggregate(["향 좋아요"], "스킨케어", pid="p") == {"scent": {"positive": 3, "negative": 1, "neutral": 0}}
    assert x.cost == 0.02


class FakeMax(Fake):
    def call(self, system, user, cache_key, schema=None, max_tokens=None, thinking=None):
        self.max_tokens = max_tokens
        return super().call(system, user, cache_key, schema)


def test_batch_requests_enough_output_tokens():
    f = FakeMax()
    LLMProductAggregator(f, ["scent"]).aggregate(["a"], "스킨케어", pid="p")
    assert f.max_tokens >= 4096


def test_batch_uses_compact_text_not_schema():
    f = Fake()
    LLMProductAggregator(f, ["scent"]).aggregate(["a"], "스킨케어", pid="p")
    assert f.schema_arg is None


def test_batch_bad_text_is_empty():
    class Bad(Fake):
        def call(self, *a, **k):
            return LLMResult("모르겠어요", 1, 1, False, 0.0)
    assert LLMProductAggregator(Bad(), ["scent"]).aggregate(["a"], "스킨케어", pid="p") == {}


def test_compare_counts_hallucinated_judgments():
    gold = {"p": {"scent": {"positive": 9, "negative": 1, "neutral": 0}}}
    pred = {"p": {"scent": {"positive": 9, "negative": 1, "neutral": 0},
                  "price": {"positive": 0, "negative": 5, "neutral": 0}}}
    r = compare_catalogs(pred, gold, C)
    assert r["pred_judged"] == 2 and r["extra_rate"] == 0.5
