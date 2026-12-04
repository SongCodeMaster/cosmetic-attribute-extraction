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
    c = FakeClient({"product_type": "향수", "volume_value": 125, "volume_unit": "ML", "quantity": None})
    x = LLMTitleExtractor(c, name="haiku_zero")
    out = x.extract("OO 쿨 워터 맨 EDT 125ml")
    assert out == {"product_type": "향수", "volume_value": 125, "volume_unit": "ml", "quantity": None}
    assert x.cost == 0.001


def test_llm_title_rejects_unknown_type():
    c = FakeClient({"product_type": "모자", "volume_value": None, "volume_unit": None, "quantity": None})
    assert LLMTitleExtractor(c, name="h").extract("x")["product_type"] is None


def test_few_shot_in_prompt():
    c = FakeClient({})
    LLMTitleExtractor(c, name="h", few_shot=[("예시 상품 50ml", {"volume_value": 50})]).extract("x")
    assert "예시 상품 50ml" in c.last[1] and c.last[2].startswith("h|")
