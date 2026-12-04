import pytest
from src.extractors.title_rule import RegexTitleExtractor

X = RegexTitleExtractor()


def sub(d, exp):
    return {k: d[k] for k in exp} == exp


@pytest.mark.parametrize("t,exp", [
    ("OO 바** 카모마일 크림 250ml 1개", {"volume_value": 250, "volume_unit": "ml", "quantity": 1}),
    ("OO 멘** 포밍워시 200ml 2개", {"volume_value": 200, "volume_unit": "ml", "quantity": 2}),
    ("OO 후** 립케어 4.8g 1개", {"volume_value": 4.8, "volume_unit": "g", "quantity": 1}),
    ("OO 온** 포 맨 올인원 에센스", {"volume_value": None, "volume_unit": None, "quantity": None}),
    ("OO 쿨 워터 맨 EDT 125ml", {"volume_value": 125, "volume_unit": "ml", "quantity": None}),
    ("OO 뿌** EDT [30ml]", {"volume_value": 30, "volume_unit": "ml"}),
    ("OO 옴므 랩** 올인원 플루이드 110ml 증량기획 (+80ml 증정)", {"volume_value": 110}),
    ("OO 포 맨 올인원 플루이드 (본품150ml+30ml 추가 증정)", {"volume_value": 150}),
    ("OO 포맨 퍼** 올인원밀크 한정기획(100mL 추가증정)", {"volume_value": None, "volume_unit": None}),
    ("OO 쉐이빙폼 4개 세트 200ml", {"volume_value": 200, "quantity": 4}),
    ("OO 시** 퍼퓸 50ml 2종 택1", {"quantity": None}),
])
def test_volume_quantity(t, exp):
    assert sub(X.extract(t), exp)


@pytest.mark.parametrize("t,typ", [
    ("OO 쿨 워터 맨 EDT 125ml", "향수"),
    ("OO 레** 오 드 뚜왈렛", "향수"),
    ("OO 맨 센** 올인원 로션 125ml", "올인원"),
    ("OO 옴므 아** 로션 애프터 쉐이브 200ml 1개", "애프터쉐이브"),
    ("OO 질** 스킨 쉐이브 크림 177ml 1개", "쉐이빙"),
    ("OO 더** 스킨 선로션 200ml 1개", "선케어"),
    ("OO 데일리 바디로션 450ml 2개", "바디"),
    ("OO 카** 클래식 핸드 앤 네일크림 100ml 1개", "핸드크림"),
    ("OO 아** 폼 핸드솝 레몬향 250ml 1개", "핸드워시"),
    ("OO 한** 립밤 4g 1개", "립"),
    ("OO 맨 스킨&로션 세트", "세트"),
    ("OO 밀** 상백 크림 50ml 1개", "크림"),
])
def test_type(t, typ):
    assert X.extract(t)["product_type"] == typ


def test_unknown_type_is_none():
    assert X.extract("OO 향** 무엇")["product_type"] is None
