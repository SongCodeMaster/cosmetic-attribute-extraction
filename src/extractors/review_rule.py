"""키워드 사전으로 리뷰에서 속성과 감성을 뽑는 기준선 (트랙 B)."""
from __future__ import annotations

import json
import re
from pathlib import Path


class RuleReviewExtractor:
    name = "rule"
    cost = 0.0

    def __init__(self, lexicon_path):
        lex = json.loads(Path(lexicon_path).read_text(encoding="utf-8"))
        self.kw, self.neg, self.override = lex["keywords"], lex["negative"], lex["positive_override"]

    def _polarity(self, key: str, sentence: str) -> int:
        if any(w in sentence for w in self.override.get(key, [])):
            return 1
        return -1 if any(w in sentence for w in self.neg) else 1

    def extract(self, text: str, category: str, rid: str = "", repeat: int = 0) -> dict[str, int | None]:
        out: dict[str, int | None] = {}
        for sent in re.split(r"[.!?~\n]+|(?<=요)\s", text):
            for key, words in self.kw.items():
                if any(w in sent for w in words):
                    pol = self._polarity(key, sent)
                    out[key] = pol if out.get(key, pol) == pol else None
        return out
