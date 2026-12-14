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


@pytest.mark.parametrize("t,purpose,form", [
    ("OO 쿨 워터 맨 EDT 125ml", "향수", None),
    ("OO 레** 오 드 뚜왈렛", "향수", None),
    ("OO 맨 센** 올인원 로션 125ml", "올인원", "로션에멀젼"),
    ("OO 시** 올인원 에센스", "올인원", "에센스"),
    ("OO 퍼** 스킨밀크 에센스 1000ml", None, "에센스"),
    ("OO 옴므 아** 로션 애프터 쉐이브 200ml 1개", "애프터쉐이브", "로션에멀젼"),
    ("OO 애프터쉐이브 스킨 200ml", "애프터쉐이브", "토너"),
    ("OO 질** 스킨 쉐이브 크림 177ml 1개", "쉐이빙", "크림"),
    ("OO 맨 딥 쉐이빙폼 200ml 1개", "쉐이빙", "폼"),
    ("OO 더** 스킨 선로션 200ml 1개", "선케어", "로션에멀젼"),
    ("OO 데일리 바디로션 450ml 2개", "바디", "로션에멀젼"),
    ("OO 카** 클래식 핸드 앤 네일크림 100ml 1개", "핸드", "크림"),
    ("OO 시** 드라이 스킨 핸드크림 150ml 1개", "핸드", "크림"),
    ("OO 아** 폼 핸드솝 레몬향 250ml 1개", "핸드", "폼"),
    ("OO 크** 폼 솝 그린 플로럴향 4000ml 1개", "핸드", "폼"),
    ("OO 클리닉 크린겔 500ml 1개", "손소독", "젤"),
    ("OO 마** 퓨어 클렌징오일 200ml 1개", "클렌징", "오일"),
    ("OO 한** 립밤 4g 1개", "립", None),
    ("OO 뉴** 에그팩 50g 6개", None, "팩"),
    ("OO 맨 스킨&로션 세트", "세트", None),
    ("OO 밀** 상백 크림 50ml 1개", None, "크림"),
    ("OO 꽃** 포 맨 스킨 250ml 1개", None, "토너"),
])
def test_purpose_form(t, purpose, form):
    d = X.extract(t)
    assert (d["purpose"], d["form"]) == (purpose, form)


def test_unknown_is_none():
    d = X.extract("OO 향** 무엇")
    assert d["purpose"] is None and d["form"] is None


def test_no_product_type_field():
    assert "product_type" not in X.extract("OO 맨 센** 올인원 로션 125ml")
