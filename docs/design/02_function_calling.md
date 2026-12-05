# Function Calling 설계

- **코드:** `agent/parser.py` (요청 해석), `agent/graph.py` (`llm_choose`, 원인 조사), `agent/tools.py` (실행 도구), `agent/llm.py` (Ollama 연결)
- **모델:** Ollama `qwen2.5:1.5b`, `temperature 0`. Ollama `/api/chat`의 `tools` 형식으로 도구 명세를 넘깁니다.

## 한 줄 요약

LLM은 **무엇을 할지(도구)** 를 고르고, 코드는 **숫자와 실행**을 책임집니다. LLM이 고른 인자는 원문에서 다시 뽑은 값으로 검증하고, 상태를 바꾸는 함수(체결·규칙 등록)는 LLM이 직접 부를 수 없습니다.

## 왜 Function Calling인가

- **자유로운 문장을 정해진 형식으로 바꾸기 위해서입니다.** 사용자는 "삼전 50만원어치 사줘", "카카오 -5%면 반만 팔아줘", "하이닉스 몇 주 살 수 있어?"처럼 같은 의도도 여러 방식으로 말합니다. 그래프는 "어떤 행동인지(의도)"와 "종목·금액·수량 같은 값(인자)"이 정해진 형식으로 와야 처리할 수 있습니다. 정규식만으로는 표현이 조금만 달라져도 놓치기 쉽습니다.
- **LLM의 출력 형식을 강제할 수 있습니다.** LLM에게 "JSON으로 답해"라고 부탁하면 형식이 깨지거나 필드 이름이 바뀔 수 있습니다. 도구 명세(이름, 인자 이름, 타입, 필수 여부)를 넘기면 결과가 "도구 이름 + 타입이 정해진 인자"로 오기 때문에, 코드가 바로 검증하고 그래프의 의도로 바꿀 수 있습니다.
- **LLM이 할 수 있는 행동을 목록으로 제한합니다.** LLM은 명세에 있는 도구 중에서만 고를 수 있습니다. 체결(`place_order`)과 규칙 등록(`register_rule`)은 명세에 넣지 않았으므로, LLM이 아무리 잘못 판단해도 직접 돈을 움직일 수 없습니다. 충동매매를 막는다는 목표와 맞습니다.
- **원인 조사를 상황에 맞게 진행할 수 있습니다.** 원인 조사에서는 지금까지 모은 결과를 보고 다음에 시세·공시·뉴스 중 무엇을 볼지, 그만 볼지(`finish`)를 LLM이 고릅니다. 순서가 정해진 함수 호출과 달리, 에이전트가 스스로 도구를 고르는 구조입니다.
- **역할을 나눕니다.** 작은 모델(`qwen2.5:1.5b`)은 의도를 고르는 데는 쓸 만하지만 숫자를 옮길 때는 틀릴 수 있습니다. 그래서 LLM은 "무엇을 할지"만 고르고, 숫자 검증과 실행은 코드가 맡습니다 (아래 "LLM이 고른 값을 그대로 믿지 않는 장치").

## LLM이 고르는 도구 — 2묶음

### 1. 요청 해석 도구 (`ACTION_TOOL_SPECS`, `parser.py`)

사용자 문장 하나에 도구 하나를 고릅니다. 고른 도구가 그래프의 의도(`intent.type`)가 됩니다.

| 도구 | 인자 | 의도 | 그래프에서 |
| --- | --- | --- | --- |
| `request_order` | `stock_name`, `side`(BUY/SELL), `amount_krw`, `quantity`, `sell_all` | order | 주문서 흐름 |
| `estimate_quantity` | `stock_name`(생략 가능), `amount_krw` | estimate | 수량 계산만 |
| `request_rule` | `stock_name`, `threshold_pct`(손절 음수), `sell_ratio`(0~1) | rule | 규칙 미리보기 |
| `investigate` | `stock_name`, `question` | research | 원인 조사 |
| `show_portfolio` | 없음 | portfolio | 잔고 |
| `ask_user` | `question` | clarify | 되묻기 |

시스템 프롬프트: 종목명은 사용자가 말한 그대로 쓰고, 알 수 없으면 `ask_user`를 부르고, 금액은 원 단위 정수로 바꾸고, 추천하지 않는다.

### 2. 원인 조사 도구 (`RESEARCH_TOOL_SPECS`, `tools.py`)

원인 조사 루프의 한 걸음마다 다음에 쓸 도구 하나를 고릅니다. 지금까지 실행한 도구와 결과를 함께 넘깁니다.

| 도구 | 인자 | 하는 일 |
| --- | --- | --- |
| `get_quote` | `code` | 현재가와 전일 대비 |
| `search_disclosure` | `code`, `query` | 공시 RAG 검색 |
| `get_news` | `code` | 최근 뉴스 3건 |
| `finish` | 없음 | 조사 끝내기 |

## LLM이 고른 값을 그대로 믿지 않는 장치

1. **원문 값 우선.** 규칙 기반 해석(`rule_parse`)으로 원문에서 종목·매수/매도·금액·수량·퍼센트·비율을 다시 뽑습니다. 원문에 값이 있으면 그 값을 쓰고, LLM 값과 다르면 "보정: k a → b (원문 값)"으로 남깁니다.
2. **지어낸 수량은 버림.** 원문에 "N주"가 없는데 LLM이 `quantity`를 넣으면 버리고 금액으로 계산합니다. 실제로 Qwen이 "삼성전자 50만 원어치 사줘"에 `quantity: 1`을 넣은 사례가 있습니다 → "qty 1 → 없음".
3. **문장 유형 강제.**
   - "%" + "면" + "팔" 문장이면 LLM이 다른 도구를 골라도 규칙 등록으로 바꿉니다.
   - "계산만", "몇 주", "주문은 하지 말고" 문장이면 `request_order`를 골라도 수량 계산만으로 바꿉니다 (주문서를 만들지 않음).
4. **종목은 목록에서만.** LLM이 쓴 종목명을 종목 목록(이름·별칭·코드)에서 찾습니다. 없거나 여러 개면 되묻습니다. 종목을 추측해서 주문하지 않습니다.
5. **조사 도구는 계획 안에서만.** LLM이 고른 조사 도구가 계획에 없으면 무시합니다. 종목코드 같은 인자는 계획 값으로 고정합니다 (검색어만 LLM 값을 씀).
6. **상태 변경은 그래프만.** `place_order`, `register_rule`은 LLM 도구 명세에 없습니다. 그래프의 `approval` 다음 `execute` 노드에서만 부릅니다.

## LLM이 없거나 실패할 때 (규칙 기반)

| 상황 | 동작 | 실행 기록 |
| --- | --- | --- |
| `LLM_BACKEND=none`, Ollama 없음 | 처음부터 규칙 기반 | 📏 요청 해석 · 규칙 기반 (사유: LLM 없음) |
| 인사·감사·브리핑·소개 문장 | LLM을 부르지 않음 | 사유: 정해진 문장 (LLM 불필요) |
| LLM이 도구를 고르지 않음 / 오류 | 규칙 기반 결과 사용 | 사유: 모델이 도구를 고르지 않음 / LLM 오류 |
| 조사 단계에서 도구를 고르지 않음 | 남은 도구를 정해진 순서로 | 도구를 고르지 않음 → 정해진 순서로 진행 |
| 조사 30초 초과 | LLM 없이 남은 도구 실행 | (LLM 기록 없이 도구 실행만) |

## 실행 도구 (`Tools`, `tools.py`)

모든 도구는 `@logged`로 감싸 `tool_calls` 테이블에 이름·인자·결과·성공 여부를 남깁니다. 실패는 `ToolError`로 올리고 기록도 실패로 남깁니다.

| 도구 | 인자 | 돌려주는 값 | 실패 | 부르는 곳 |
| --- | --- | --- | --- | --- |
| `get_quote` | code | code, name, price, prev_close, change_rate, as_of | 목록에 없는 종목, 시세 없음 | quote, estimate, rule_preview, 조사 |
| `search_disclosure` | query, code, days | 공시 최대 3건 (제목, 유형, 접수일, 발표 시각, 링크, 본문, 유사도) | — | 조사, 손절 주문서 원인 |
| `get_news` | code, days | 뉴스 최대 3건 (최신순, 현재 시각 이전) | — | 조사, 손절 주문서 원인 |
| `calc_quantity` | amount, price | qty(내림), amount, remainder | 0 이하 | quote, estimate |
| `calc_weight` | code, add_qty, price | 총자산, 지금 비중, 주문 후 비중 | — | risk_check |
| `risk_check` | code, side, qty, price | warnings, evidence | 예수금 부족 | risk |
| `preview_order` | code, side, qty, price, warnings, evidence, source, rule_id | order_id, amount, fee, tax | 0주 | preview |
| `place_order` | order_id, reason, evidence | 체결 결과 (수량, 가격, 수수료, 세금, 남은 예수금) | PENDING 아님, 보유 부족, 예수금 부족 | **execute만** |
| `register_rule` | code, rule_type, threshold_pct, base_price, sell_ratio | rule_id | — | **execute만** |

`risk_check`가 거는 경고 (매수일 때):
- 주문 후 종목 비중 > 30% (`risk.max_weight`)
- 투자경고 종목 (`stocks.csv`의 `invest_warning`)
- 최근 30일 위험 공시(유상증자·전환사채·신주인수권부사채·투자경고). 신주가 있으면 희석률을 함께 계산
- 예수금 부족은 경고가 아니라 **주문서를 만들지 않음**

## LLM을 쓰지만 도구 호출이 아닌 곳

- **조사 요약:** 공시·뉴스 근거만 주고 2~3문장으로 요약. 근거에 없는 내용과 추천은 금지.
- **잡담:** 주식과 관계없는 말에 1~2문장으로 답하고 할 수 있는 일을 안내.

## 실행 기록 (Function Calling 탭)

| 구분 | 이름 | 인자 | 결과 |
| --- | --- | --- | --- |
| 🧠 LLM | 요청 해석 · LLM 2.2초 | 모델이 고른 도구, 인자 | 보정 내용 · 최종 의도와 대상 |
| 📏 규칙 | 요청 해석 · 규칙 기반 | 사유 | 최종 의도와 대상 |
| 🧠 LLM | 도구 선택 · LLM 2.4초 | 모델이 고른 도구, 인자 | 실행: X / finish / 정해진 순서로 진행 |
| ⚙ 실행 | get_quote, calc_quantity … | 인자 | 결과 요약 (주문서 #N 생성, 모의 체결 …) |
| 📋 결과 | 결과 | 요청 | 주문서 생성 안 함 · 삼성전자 8주 |

## 응답 시간

- 시작할 때 모델을 한 번 불러 둡니다 (첫 호출은 모델을 메모리에 올리느라 로컬에서 약 1분).
- 이후 요청 해석과 도구 선택은 로컬에서 각각 2초 안팎입니다. Colab CPU는 더 느립니다.

## 테스트 (가짜 LLM으로 도구 선택을 흉내냄)

- `test_llm_numbers_checked_against_text`: LLM 숫자보다 원문 숫자가 우선
- `test_llm_invented_qty_dropped`: 지어낸 수량을 버리고 기록에 보정 표시
- `test_estimate_only_no_order`: "계산만" 문장은 `request_order`를 골라도 주문서 없음
- `test_llm_hallucinated_stock_asks_back`: 알 수 없는 종목 → 되묻기
- `test_llm_research_loop`: 조사 루프에서 LLM이 고른 도구 순서로 실행, LLM이 넣은 잘못된 종목코드는 계획 값으로 고정
