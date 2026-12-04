from pathlib import Path
from src.data import Review, load_schema
from src.pipeline import build_catalog, make_review_fn

ROOT = Path(__file__).resolve().parents[1]
S = load_schema(ROOT / "schema" / "schema_v1.json")
CFG = {"pipeline": {"title": "regex", "review": "rule", "rule_prefilter": False}}


class Boom:
    model = "x"

    def call(self, *a, **k):
        raise AssertionError("LLM must not be called")


def revs():
    return [Review("1", "향이 좋아요", "OO 쿨 워터 맨 EDT 125ml", "남성화장품", "SNS"),
            Review("2", "가격이 비싸요", "OO 쿨 워터 맨 EDT 125ml", "남성화장품", "SNS")]


def test_catalog_entry_shape():
    cat = build_catalog(revs(), CFG, S, clients={"small": Boom(), "large": Boom()})
    e = cat[0]
    assert set(e) == {"product_name", "category", "schema_version", "product_attributes", "perceived_attributes", "review_count"}
    assert e["product_attributes"]["volume_value"] == 125 and e["review_count"] == 2
    assert e["perceived_attributes"]["scent"]["positive"] == 1
    assert e["perceived_attributes"]["price"]["negative"] == 1


def test_routing_from_config_rule_never_calls_llm():
    build_catalog(revs(), CFG, S, clients={"small": Boom(), "large": Boom()})


def test_prefilter_skips_llm_when_rule_finds_nothing():
    cfg = {"pipeline": {"title": "regex", "review": "haiku_json", "rule_prefilter": True}}
    fn = make_review_fn(cfg, S, clients={"small": Boom(), "large": Boom()})
    assert fn(Review("3", "잘 받았습니다", "p", "스킨케어", "x")) == {}
