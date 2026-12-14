from src.llm import LLMResult
from src.extractors.title_llm import LLMTitleExtractor


class FakeClient:
    model = "fake"

    def __init__(self, data):
        self.data, self.last = data, None

    def call(self, system, user, cache_key, schema=None):
        self.last = (system, user, cache_key, schema)
        return LLMResult(self.data, 10, 5, False, 0.001)


def test_llm_title_normalizes_and_counts_cost():
    c = FakeClient({"purpose": "향수", "form": None, "volume_value": 125, "volume_unit": "ML", "quantity": None})
    x = LLMTitleExtractor(c, name="haiku_zero")
    out = x.extract("OO 쿨 워터 맨 EDT 125ml")
    assert out == {"purpose": "향수", "form": None, "volume_value": 125, "volume_unit": "ml", "quantity": None}
    assert x.cost == 0.001


def test_llm_title_rejects_unknown_labels():
    c = FakeClient({"purpose": "모자", "form": "가루", "volume_value": None, "volume_unit": None, "quantity": None})
    out = LLMTitleExtractor(c, name="h").extract("x")
    assert out["purpose"] is None and out["form"] is None


def test_schema_and_prompt_have_both_labels():
    c = FakeClient({})
    LLMTitleExtractor(c, name="h").extract("x")
    system, _, key, schema = c.last
    assert set(schema["required"]) == {"purpose", "form", "volume_value", "volume_unit", "quantity"}
    assert "에센스" in schema["properties"]["form"]["anyOf"][0]["enum"]
    assert "용도" in system and "제형" in system
    assert "|a2|" in key


def test_few_shot_in_prompt():
    c = FakeClient({})
    LLMTitleExtractor(c, name="h", few_shot=[("예시 상품 50ml", {"volume_value": 50})]).extract("x")
    assert "예시 상품 50ml" in c.last[1] and c.last[2].startswith("h|")
