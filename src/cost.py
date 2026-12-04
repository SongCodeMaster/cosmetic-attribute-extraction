"""토큰 수와 가격표(config.yaml)로 비용을 계산한다."""


def cost_usd(model: str, input_tokens: int, output_tokens: int, prices: dict) -> float:
    p = prices[model]
    return (input_tokens * p["input"] + output_tokens * p["output"]) / 1_000_000


def per_1000(total: float, n: int) -> float:
    return total / n * 1000 if n else 0.0
