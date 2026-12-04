from statistics import mean
from src.evaluate import set_prf, polarity_accuracy, field_f1, bootstrap_ci


def test_set_prf_half():
    assert set_prf([{"a", "b"}], [{"a", "c"}])["f1"] == 0.5


def test_set_prf_micro_over_items():
    r = set_prf([{"a"}, set()], [{"a"}, {"b"}])
    assert r["precision"] == 1.0 and r["recall"] == 0.5


def test_set_prf_empty_both_is_perfect():
    assert set_prf([set()], [set()])["f1"] == 1.0


def test_polarity_skips_none():
    assert polarity_accuracy([{"a": 1, "b": 1}], [{"a": 1, "b": None}]) == 1.0


def test_polarity_missing_is_wrong():
    assert polarity_accuracy([{}], [{"a": 1}]) == 0.0


def test_field_f1_null_both_ignored():
    assert field_f1([{"q": None}], [{"q": None}], ["q"])["q"] == 1.0


def test_field_f1_wrong_value():
    assert field_f1([{"v": 100}], [{"v": 125}], ["v"])["v"] == 0.0


def test_field_f1_mixed():
    pred = [{"v": 125}, {"v": None}, {"v": 50}]
    gold = [{"v": 125}, {"v": 30}, {"v": None}]
    # TP=1, FN=1 (missed 30), FP=1 (50 where gold None) → P=0.5 R=0.5
    assert field_f1(pred, gold, ["v"])["v"] == 0.5


def test_bootstrap_deterministic():
    a = bootstrap_ci([1, 0, 1, 1], mean)
    assert a == bootstrap_ci([1, 0, 1, 1], mean)
    assert a[0] <= 0.75 <= a[1]


def test_paired_bootstrap_diff():
    from src.evaluate import paired_bootstrap_diff
    a = [({"x"}, {"x"})] * 10
    b = [(set(), {"x"})] * 10
    lo, hi = paired_bootstrap_diff(a, b, lambda ps: sum(len(p & g) for p, g in ps) / len(ps))
    assert lo == hi == 1.0
