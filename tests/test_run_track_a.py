import csv

from src.run_track_a import both_labels, load_gold


def test_both_labels_picks_rows_with_purpose_and_form():
    gold = {
        "올인원 에센스": {"purpose": "올인원", "form": "에센스"},
        "스킨밀크 에센스": {"purpose": None, "form": "에센스"},
        "EDT": {"purpose": "향수", "form": None},
    }
    assert both_labels(gold) == ["올인원 에센스"]


def test_load_gold_reads_two_labels(tmp_path):
    p = tmp_path / "g.csv"
    with p.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["product", "purpose", "form", "volume_value", "volume_unit", "quantity", "note"])
        w.writerow(["A 150ml", "올인원", "에센스", "150", "ml", "", ""])
    g = load_gold(p)
    assert g["A 150ml"] == {"purpose": "올인원", "form": "에센스", "volume_value": 150,
                            "volume_unit": "ml", "quantity": None}
