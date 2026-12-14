"""상품명에서 제품 속성을 뽑는 정규식 추출기 (트랙 A 기준선).

정규화 규칙 (정답 초안에도 같은 규칙 적용)
- 용량: 본품 용량. 괄호 안 증정분은 제외, '본품150ml'처럼 명시되면 그 값
- 수량: 'N개'. 괄호 안, 'N종 택1', '[1+1]'은 수량으로 보지 않음
- 용도·제형: 아래 PURPOSE_RULES, FORM_RULES를 각각 위에서부터 검사해 처음 맞는 것. 세트는 제형 없음
"""
from __future__ import annotations

import re

FIELDS = ["purpose", "form", "volume_value", "volume_unit", "quantity"]

# 유형을 용도와 제형 두 칸으로 나눈다 (v2, 2026-12-13 사용자 결정).
# 상품명에 드러나지 않으면 None. 각 목록은 위에서부터 검사해 처음 맞는 것.
PURPOSE_RULES: list[tuple[str, str]] = [
    ("세트", r"\d종 세트|&.*(세트|기획)|기초.*(세트|블)|남성기초"),
    ("애프터쉐이브", r"[애에]프터 ?쉐이브|쉐이브 스킨"),
    ("쉐이빙", r"쉐이빙|쉐이브 ?(폼|젤|크림)"),
    ("향수", r"EDT|EDP|퍼퓸|뚜왈렛|향수"),
    ("선케어", r"선 ?(크림|스틱|로션|플러스|메이트)|UV"),
    ("손소독", r"손소독제|클린겔|크린겔"),
    ("핸드", r"핸드|폼 솝"),
    ("바디", r"바디"),
    ("립", r"립|틴트|마뜨"),
    ("아이메이크업", r"아이 |아이팔레트|아이브라우|섀도우|롱래쉬"),
    ("베이스메이크업", r"파우더"),
    ("클렌징", r"클렌|워시|휩|모공 폼"),
    ("올인원", r"올인원|트리트먼트|스킨컨디셔너"),
]
FORM_RULES: list[tuple[str, str]] = [
    ("팩", r"팩"),
    ("파우더", r"파우더"),
    ("스틱", r"스틱"),
    ("오일", r"오일"),
    ("젤", r"젤|겔"),
    ("에센스", r"에센스"),
    ("폼", r"폼|휩|포밍"),
    ("크림", r"크림"),
    ("로션에멀젼", r"로션|에멀젼|밀크|플루이드|모이스[처춰]라이저"),
    ("토너", r"스킨|토너"),
]
PURPOSES = [t for t, _ in PURPOSE_RULES]
FORMS = [t for t, _ in FORM_RULES]

VOL = re.compile(r"(\d+(?:\.\d+)?)\s*(ml|g)\b", re.I)


def _strip_parens(title: str) -> str:
    return re.sub(r"\([^)]*\)", " ", title)


class RegexTitleExtractor:
    name = "regex"

    def extract(self, title: str) -> dict:
        main = re.search(r"본품\s*(\d+(?:\.\d+)?)\s*(ml|g)", title, re.I)
        body = _strip_parens(title).replace("[", " ").replace("]", " ")
        vol = main or VOL.search(body)
        qty = None
        if not re.search(r"\d종 ?택 ?\d|1\+1", title):
            q = re.search(r"(\d+)\s*개", body)
            qty = int(q.group(1)) if q else None
        purpose = next((t for t, pat in PURPOSE_RULES if re.search(pat, body)), None)
        form = None if purpose == "세트" else next((t for t, pat in FORM_RULES if re.search(pat, body)), None)
        value = float(vol.group(1)) if vol else None
        if value is not None and value.is_integer():
            value = int(value)
        return {
            "purpose": purpose,
            "form": form,
            "volume_value": value,
            "volume_unit": vol.group(2).lower() if vol else None,
            "quantity": qty,
        }
