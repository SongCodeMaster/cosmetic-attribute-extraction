from pathlib import Path
import pytest
from src.data import load_schema, load_reviews, map_aspect, ignored_keys, gold_labels

ROOT = Path(__file__).resolve().parents[1]
S = load_schema(ROOT / "schema" / "schema_v1.json")
FIX = ROOT / "tests" / "fixtures"


@pytest.fixture
def reviews():
    return {r.index: r for r in load_reviews(FIX)}


def test_merge_scent():
    assert map_aspect("향/냄새", "헤어/바디케어", S) == "scent"


def test_moisture_makeup():
    assert map_aspect("보습력/수분감/쿨링감", "메이크업/뷰티소품", S) == "moisture"


def test_moisture_men_excluded():
    assert map_aspect("보습력/수분감/쿨링감", "남성화장품", S) is None


def test_lt50_excluded():
    assert map_aspect("탄력", "스킨케어", S) is None


def test_plain_mapping():
    assert map_aspect("가격", "스킨케어", S) == "price"


def test_ignored_keys_men():
    assert ignored_keys("남성화장품", S) == {"moisture"}
    assert ignored_keys("스킨케어", S) == set()


def test_conflict_within_review(reviews):
    g = gold_labels(reviews["4"], S)
    assert g["formulation"] is None
    assert g["price"] == -1


def test_men_review_drops_moisture(reviews):
    assert gold_labels(reviews["2"], S) == {"scent": 1}


def test_schema_has_25():
    assert len(S["attributes"]) == 25
    assert len({a["key"] for a in S["attributes"]}) == 25


def test_load_strips_product(reviews):
    assert reviews["1"].product == "OO 바** 크림 250ml 1개"
    assert reviews["1"].raw_aspects == [("향/냄새", 1)]
