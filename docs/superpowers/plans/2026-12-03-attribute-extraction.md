# 화장품 카탈로그 속성 추출 구현 계획

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 상품명과 리뷰에서 제품·체감 속성을 추출하는 방식들을 정답으로 채점하고(트랙 A~C), 단계별로 가장 싼 방식을 조합해 204개 상품의 `catalog.json`을 만든다(트랙 D).

**Architecture:** 데이터 로더가 AI Hub 라벨을 스키마 v1로 바꾸고, 같은 인터페이스를 따르는 추출기(규칙, LLM)를 트랙별 실행 스크립트가 돌린다. 채점·집계·비용은 순수 함수로 분리해 테스트한다. LLM 호출은 캐시를 거쳐 재실행 비용이 0이다.

**Tech Stack:** Python 3.13, anthropic SDK(tool use로 JSON 스키마 강제), pyyaml, pandas, matplotlib, pytest

**Spec:** `docs/superpowers/specs/2026-12-02-attribute-extraction-design.md`

## Global Constraints

- 원본 데이터 경로는 `config.yaml`의 `data_dir` (기본 `data/`). `data/`, `.env`, `cache/`는 git에 올리지 않는다
- 키는 `.env`의 `ANTHROPIC_API_KEY`. 값을 출력·로그하지 않는다
- 모델: `claude-haiku-5-5`, `claude-sonnet-5-5`. temperature 0
- 가격은 docs.claude.com 가격표에서 확인해 `config.yaml`에 출처 URL과 함께 기록
- seed 42. 표본 크기·판정 기준은 전부 `config.yaml` 값이고 코드에 숫자를 박지 않는다
- 감성 값은 정수 1(긍정), 0(중립), -1(부정)
- 판정: 긍정 비율 = 긍정 ÷ (긍정+부정). 0.6 이상 positive, 0.4 이하 negative, 사이 conflict, 언급 3건 미만 None
- 카탈로그 개수는 리뷰 단위. 한 리뷰 안에서 같은 속성 감성이 엇갈리면 그 리뷰는 그 속성에서 제외
- 남성화장품 리뷰는 moisture를 정답·예측 양쪽에서 무시

## Review Focus

1. LLM이 스키마에 없는 속성 이름이나 깨진 JSON을 반환 → 그 항목만 버리고 기록, 실행은 계속 (Task 5 테스트)
2. 상품명에 용량이 없거나 마스킹(`OO 온** 포 맨 올인원 에센스`) → 해당 필드 None, 예외 없음 (Task 4 테스트)
3. 상품의 셀 수 있는 언급이 0건 → 판정 None, 채점에서 제외 (Task 6 테스트)
4. API 일시 오류(429, 5xx) → 지수 백오프 재시도, 이미 받은 응답은 캐시에 남아 재실행 시 이어서 진행 (Task 3 테스트)
5. 한 리뷰에 같은 속성이 감성이 엇갈려 두 번 → 감성 채점과 개수에서 제외, 속성 탐지에서는 1개로 셈 (Task 1 테스트)

---

### Task 1: 설정, 스키마, 데이터 로더

**Files:**
- Create: `config.yaml`, `requirements.txt`, `src/__init__.py`, `src/data.py`, `tests/test_data.py`, `tests/fixtures/sample.json`
- Modify: `schema/schema_v1.json` (속성 목록 추가: `"attributes": [{"key": "scent", "ko": "향"}, ...]` 25개, 설계 6절 영문 키)

**Interfaces:**
- Produces:
  - `Review` dataclass: `index: str, text: str, product: str, category: str, source: str, raw_aspects: list[tuple[str, int]]`
  - `load_schema(path) -> dict`
  - `load_reviews(data_dir) -> list[Review]` (product는 strip)
  - `map_aspect(raw: str, category: str, schema) -> str | None` (영문 키, 제외면 None)
  - `ignored_keys(category: str, schema) -> set[str]` (남성화장품 → {"moisture"})
  - `gold_labels(review, schema) -> dict[str, int | None]` (키별 감성, 엇갈리면 None)

- [ ] **Step 1: 실패하는 테스트 작성** (`tests/fixtures/sample.json`에 리뷰 4건: 헤어바디 향/냄새, 남성 보습력/수분감/쿨링감, 메이크업 보습력/수분감/쿨링감, 같은 리뷰에 제형 1과 제형 -1)

```python
def test_merge_scent(): assert map_aspect("향/냄새", "헤어/바디케어", S) == "scent"
def test_moisture_makeup(): assert map_aspect("보습력/수분감/쿨링감", "메이크업/뷰티소품", S) == "moisture"
def test_moisture_men_excluded(): assert map_aspect("보습력/수분감/쿨링감", "남성화장품", S) is None
def test_lt50_excluded(): assert map_aspect("탄력", "스킨케어", S) is None
def test_ignored_keys_men(): assert ignored_keys("남성화장품", S) == {"moisture"}
def test_conflict_within_review(): assert gold_labels(r_conflict, S)["formulation"] is None
def test_schema_has_25(): assert len(S["attributes"]) == 25
def test_load_strips_product(): assert not load_reviews(FIX)[0].product.endswith(" ")
```

- [ ] **Step 2: 실행해 실패 확인** — `pytest tests/test_data.py -v` → FAIL (모듈 없음)
- [ ] **Step 3: `src/data.py` 구현, `config.yaml` 작성** (설계 7·8절 값: track_b.sample 300, track_b.format_sample 50, track_c.products 30, track_c.min_reviews 10, judge.pos 0.6, judge.neg 0.4, judge.min_mentions 3, selection.min_gold 20, seed 42, models, prices)
- [ ] **Step 4: 통과 확인** — `pytest tests/test_data.py -v` → PASS
- [ ] **Step 5: 실제 데이터 점검** — `python -m src.data --stats` 출력이 리뷰 5001, 상품 204, 속성 25개, moisture 2172건(남성 제외 후)과 일치
- [ ] **Step 6: 커밋** `feat: 스키마 v1 영문 키와 데이터 로더`

### Task 2: 채점 함수

**Files:** Create `src/evaluate.py`, `tests/test_evaluate.py`

**Interfaces:**
- Produces:
  - `set_prf(pred: list[set[str]], gold: list[set[str]]) -> dict` (keys: precision, recall, f1, micro 집계)
  - `polarity_accuracy(pred: list[dict[str,int]], gold: list[dict[str,int|None]]) -> float` (gold None인 키 제외, pred에 없는 키는 오답)
  - `field_f1(pred: list[dict], gold: list[dict], fields: list[str]) -> dict[str, float]` (TP: 둘 다 값이 있고 같음, FP: 예측 값이 있고 다름, FN: 정답 값이 있는데 예측이 None이거나 다름, 둘 다 None은 계산 제외)
  - `bootstrap_ci(items: list, metric: Callable[[list], float], n=1000, seed=42) -> tuple[float, float]`

- [ ] **Step 1: 테스트 작성**

```python
def test_set_prf(): assert set_prf([{"a","b"}],[{"a","c"}])["f1"] == 0.5
def test_polarity_skips_none(): assert polarity_accuracy([{"a":1,"b":1}],[{"a":1,"b":None}]) == 1.0
def test_polarity_missing_is_wrong(): assert polarity_accuracy([{}],[{"a":1}]) == 0.0
def test_field_f1_null_both_ignored(): assert field_f1([{"q":None}],[{"q":None}],["q"])["q"] == 1.0  # 분모 0이면 1.0
def test_field_f1_wrong_value(): assert field_f1([{"v":100}],[{"v":125}],["v"])["v"] == 0.0
def test_bootstrap_deterministic(): assert bootstrap_ci([1,0,1,1], mean) == bootstrap_ci([1,0,1,1], mean)
```
- [ ] **Step 2:** 실패 확인 `pytest tests/test_evaluate.py -v`
- [ ] **Step 3:** 구현
- [ ] **Step 4:** 통과 확인
- [ ] **Step 5: 커밋** `feat: 채점 함수 (micro F1, 감성 accuracy, 필드 F1, 신뢰구간)`

### Task 3: LLM 클라이언트, 캐시, 비용

**Files:** Create `src/llm.py`, `src/cost.py`, `tests/test_llm.py`

**Interfaces:**
- Produces:
  - `LLMResult` dataclass: `data: dict | str, input_tokens: int, output_tokens: int, cached: bool`
  - `LLMClient(model: str, cache_dir: Path, client=None, max_retries=5)`; `.call(system: str, user: str, cache_key: str, tool: dict | None = None) -> LLMResult` (tool이 있으면 `tool_choice`로 강제하고 tool input을 `data`로 반환)
  - 캐시 파일: `cache/{model}.jsonl`, 키는 `cache_key`(호출자가 `방식|프롬프트버전|입력ID`로 만듦)
  - `cost_usd(model: str, input_tokens: int, output_tokens: int, prices: dict) -> float`, `per_1000(total: float, n: int) -> float`

- [ ] **Step 1: 테스트 작성** (가짜 client 객체로 API 미호출)

```python
def test_cache_hit_skips_api(): c.call(...,"k"); c.call(...,"k"); assert fake.calls == 1 and second.cached
def test_retry_on_429(): fake fails twice with 429 then succeeds → result returned, fake.calls == 3
def test_cache_persists_across_instances(): new LLMClient(same dir) → cached True
def test_cost(): assert cost_usd("m", 1_000_000, 0, {"m":{"input":1.0,"output":5.0}}) == 1.0
def test_key_never_logged(caplog): no record contains "sk-ant"
```
- [ ] **Step 2:** 실패 확인 · **Step 3:** 구현 (재시도: 429·5xx·연결 오류만, 대기 2^n초) · **Step 4:** 통과 확인
- [ ] **Step 5:** 가격 확인 — docs.claude.com 가격표에서 두 모델 입력·출력 단가를 `config.yaml`에 기록, 출처 URL 주석
- [ ] **Step 6: 커밋** `feat: 캐시와 재시도를 갖춘 LLM 클라이언트, 비용 계산`

### Task 4: 트랙 A (상품명 → 제품 속성)

**Files:** Create `src/extractors/__init__.py`, `src/extractors/title_rule.py`, `src/extractors/title_llm.py`, `src/run_track_a.py`, `tests/test_title_rule.py`; 산출 `gold/product_titles_draft.csv`, `results/track_a.csv`

**Interfaces:**
- Consumes: `load_reviews`, `LLMClient`, `field_f1`, `bootstrap_ci`, `cost_usd`
- Produces:
  - 필드: `product_type: str|None, volume_value: float|None, volume_unit: str|None, quantity: int|None`
  - `TitleExtractor` 프로토콜: `name: str`, `extract(title: str) -> dict`
  - `RegexTitleExtractor`, `LLMTitleExtractor(client, few_shot: list[tuple[str, dict]] | None)`
  - `python -m src.run_track_a --draft` → 정답 초안 CSV (Sonnet + 정규식 결과를 합친 초안, 열: product, product_type, volume_value, volume_unit, quantity, note)
  - `python -m src.run_track_a` → `gold/product_titles.csv`로 4개 방식 채점

- [ ] **Step 1: 정규식 테스트 작성**

```python
@pytest.mark.parametrize("t,exp", [
  ("OO 바** 카모마일 크림 250ml 1개", {"volume_value":250,"volume_unit":"ml","quantity":1}),
  ("OO 멘** 포밍워시 200ml 2개", {"volume_value":200,"volume_unit":"ml","quantity":2}),
  ("OO 후** 립케어 4.8g 1개", {"volume_value":4.8,"volume_unit":"g","quantity":1}),
  ("OO 온** 포 맨 올인원 에센스", {"volume_value":None,"volume_unit":None,"quantity":None}),
  ("OO 쿨 워터 맨 EDT 125ml", {"volume_value":125,"volume_unit":"ml","quantity":None}),
])
def test_regex_volume(t, exp): assert subset(RegexTitleExtractor().extract(t), exp)
```
- [ ] **Step 2:** 실패 확인 · **Step 3:** 정규식 추출기 구현 (product_type은 스키마의 유형 목록 키워드 최장 일치) · **Step 4:** 통과 확인
- [ ] **Step 5:** LLM 추출기 구현 (tool 스키마: 4필드, product_type은 enum). few-shot 5개는 초안 검수 후 정답에서 seed 42로 뽑고 채점에서 제외
- [ ] **Step 6:** 초안 생성 `python -m src.run_track_a --draft` → 204행 CSV, 사용자에게 전달
- [ ] **Step 7: 사용자 검수 대기** — 사용자가 수정해 `gold/product_titles.csv`로 확정. 검수 중 확정된 product_type 목록을 스키마에 반영
- [ ] **Step 8:** 채점 실행 `python -m src.run_track_a` → `results/track_a.csv` (방식, 필드별 F1, 95% CI, 1,000개당 비용)
- [ ] **Step 9: 커밋** `feat: 트랙 A 상품명 속성 추출과 채점`

### Task 5: 트랙 B (리뷰 → 체감 속성 + 감성)

**Files:** Create `src/extractors/review_rule.py`, `src/extractors/review_llm.py`, `src/prompts.py`, `src/run_track_b.py`, `tests/test_review.py`; 산출 `results/track_b.csv`, `results/track_b_format.csv`, `results/track_b_errors.csv`

**Interfaces:**
- Consumes: Task 1~3 전부
- Produces:
  - `ReviewExtractor` 프로토콜: `name`, `extract(text: str, category: str) -> dict[str, int]` (속성 키 → 감성)
  - `polarity_only(text, category, keys: list[str]) -> dict[str, int]` (SemEval 방식, LLM 방식만)
  - `RuleReviewExtractor(lexicon_path)`: `schema/lexicon_v1.json`(속성별 키워드, 부정 표현)
  - `LLMReviewExtractor(client, mode: Literal["json","free"])`. free는 `dict[str, str]`(자유 속성명 → 감성 텍스트)로 반환해 형식 실험에만 사용
  - `sample_reviews(reviews, n, seed) -> list[Review]` (MainCategory 비율 층화)
  - 표본 ID는 `results/track_b_sample_ids.txt`에 저장해 C·D에서 재사용

- [ ] **Step 1: 테스트 작성**

```python
def test_drop_unknown_attr(): parse_tool_output({"items":[{"attr":"bogus","polarity":1}]}) == {}
def test_bad_json_no_crash(): parse_tool_output("not json") == {}
def test_men_moisture_ignored(): score_inputs(pred={"moisture":1}, gold={}, category="남성화장품") drops moisture
def test_stratified_sample(): proportions of sample_reviews(...) match categories within 1 review
def test_rule_negation(): RuleReviewExtractor.extract("향이 별로예요","스킨케어")["scent"] == -1
```
- [ ] **Step 2:** 실패 확인 · **Step 3:** 구현 (tool 스키마: attr는 25개 키 enum, polarity는 [-1,0,1] enum) · **Step 4:** 통과 확인
- [ ] **Step 5:** 소량 시험 `python -m src.run_track_b --limit 5` → 비용·출력 확인 후 사용자에게 예상 총비용 보고
- [ ] **Step 6:** 본 실행 `python -m src.run_track_b` → `results/track_b.csv` (방식별 속성 micro F1, SemEval 감성 accuracy, 결합 감성 accuracy, 속성별 F1과 정답 수, CI, 1,000개당 비용, 처리 시간)
- [ ] **Step 7:** 형식 실험 `--format` → 서로 다른 속성 이름 수, 3회 일치율
- [ ] **Step 8:** 오류 표본 30건 추출 → `results/track_b_errors.csv`(열: index, text, gold, pred, judgment 빈칸), 사용자 판정 요청
- [ ] **Step 9: 커밋** `feat: 트랙 B 리뷰 속성·감성 추출과 채점`

### Task 6: 트랙 C (상품 단위 집계)

**Files:** Create `src/aggregate.py`, `src/run_track_c.py`, `tests/test_aggregate.py`; 산출 `results/track_c.csv`

**Interfaces:**
- Consumes: `gold_labels`, `ReviewExtractor`, `LLMClient`
- Produces:
  - `Counts = dict[str, dict[str, int]]` (`{"scent": {"positive":22,"negative":6,"neutral":0}}`)
  - `aggregate(per_review: list[dict[str, int|None]]) -> Counts` (None 무시)
  - `judge(c: dict[str,int], cfg) -> str | None`
  - `compare_catalogs(pred: dict[str, Counts], gold: dict[str, Counts], cfg) -> dict` (agreement, miss_rate, ratio_mae)
  - `LLMProductAggregator(client).aggregate(texts: list[str], category) -> Counts`

- [ ] **Step 1: 테스트 작성**

```python
def test_judge_positive(): assert judge({"positive":22,"negative":6,"neutral":0}, C) == "positive"
def test_judge_conflict(): assert judge({"positive":5,"negative":6,"neutral":0}, C) == "conflict"
def test_judge_min_mentions(): assert judge({"positive":2,"negative":0,"neutral":5}, C) is None
def test_neutral_not_in_ratio(): assert judge({"positive":3,"negative":1,"neutral":10}, C) == "positive"
def test_compare_skips_gold_none(): gold judged None → not in denominator
def test_counts_are_additive(): aggregate(a+b) == merge(aggregate(a), aggregate(b))
```
- [ ] **Step 2:** 실패 확인 · **Step 3:** 구현 · **Step 4:** 통과 확인
- [ ] **Step 5:** 실행 `python -m src.run_track_c` → 리뷰 10개 이상 상품 30개(seed 42)에 대해 (a) 트랙 B 최고 LLM 방식으로 리뷰별 추출 후 집계, (b) 묶음 한 번 호출. `results/track_c.csv`에 두 방식의 agreement, miss_rate, ratio_mae, 비용, 그리고 같은 상품들의 리뷰 단위 F1
- [ ] **Step 6: 커밋** `feat: 트랙 C 상품 단위 집계와 비교`

### Task 7: 트랙 D와 카탈로그 생성

**Files:** Create `src/pipeline.py`, `src/build_catalog.py`, `tests/test_pipeline.py`; 산출 `results/track_d.csv`, `results/catalog.json`

**Interfaces:**
- Consumes: 모든 추출기, `aggregate`, `cost_usd`
- Produces:
  - `config.yaml`의 `pipeline: {title: <방식명>, review: <방식명>, rule_prefilter: bool}`
  - `build_catalog(reviews, cfg) -> list[dict]` (설계 7절 구조, `schema_version` 포함)

- [ ] **Step 1: 테스트 작성**

```python
def test_catalog_entry_shape(): keys == {"product_name","category","schema_version","product_attributes","perceived_attributes","review_count"}
def test_routing_from_config(): cfg review="rule" → LLM client never called
def test_prefilter_skips_llm_when_rule_confident(): rule hit 리뷰는 LLM 미호출
```
- [ ] **Step 2:** 실패 확인 · **Step 3:** 구현 · **Step 4:** 통과 확인
- [ ] **Step 5: 사용자 결정 대기** — 트랙 A·B 결과표를 보여주고 목표 정확도를 받음 → `config.yaml`의 pipeline 확정
- [ ] **Step 6:** `python -m src.run_track_d` → 표본 300건에서 전부 Sonnet vs 하이브리드(규칙 선처리 유무 2가지) 정확도·1,000개당 비용
- [ ] **Step 7:** `python -m src.build_catalog` → 204개 상품 `results/catalog.json`
- [ ] **Step 8: 커밋** `feat: 트랙 D 하이브리드 파이프라인과 전체 카탈로그`

### Task 8: 결과 정리와 README

**Files:** Create `src/plots.py`, `README.md`; 산출 `results/figures/*.png`

- [ ] **Step 1:** 그래프 4개 — 트랙 A 필드별 F1, 트랙 B 방식별 F1·비용 산점도, 트랙 C 방식 비교, 트랙 D 정확도·비용
- [ ] **Step 2:** README — 목표(JD 문장 인용), 데이터 받는 법(AI Hub, 재배포 금지), 설계 근거(WDC-PAVE, SemEval-2016), 스키마 통합 표(35→25), 트랙별 결과와 CI, 오류 분석 결과, 결론(사용자 확정 문장), 한계, 재현 명령, 역할 구분
- [ ] **Step 3:** `pytest -q` 전체 통과, `python -m src.run_track_a` 재실행 시 API 호출 0회(캐시) 확인
- [ ] **Step 4: 커밋** `docs: README와 결과 그래프`
