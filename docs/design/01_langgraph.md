# LangGraph 설계

- **코드:** `agent/graph.py` (`build_graph`), 실행은 `agent/session.py` (`Session._run`)
- **역할:** 요청 해석부터 실행까지의 순서, 위험 점검 분기, 승인 대기(`interrupt`), 원인 조사 반복을 한 그래프로 제어합니다.

## 왜 그래프인가

- 주문은 "시세 → 수량 → 위험 점검 → 주문서 → **승인 대기** → 체결" 순서를 반드시 지켜야 합니다. 노드와 간선으로 순서를 고정하면 LLM이 단계를 건너뛸 수 없습니다.
- 승인 대기는 사용자가 버튼을 누를 때까지 그래프를 멈춰야 합니다. LangGraph의 `interrupt()`와 체크포인터로 멈춘 자리에서 다시 이어 갑니다.
- 원인 조사는 "도구 하나 실행 → 충분한가?"를 반복하는 루프입니다. 조건부 간선으로 반복과 종료를 정합니다.

## 상태 (`State`)

| 키 | 내용 |
| --- | --- |
| `text` | 사용자 문장 |
| `last_code` | 직전 대화에서 다룬 종목 ("계산만 해줘"처럼 종목을 생략했을 때 사용) |
| `intent` | 해석 결과. `type`과 종목·금액·수량·규칙 값 등 |
| `code`, `side`, `qty`, `price`, `quote` | 주문 값 (`quote` 노드가 채움) |
| `warnings`, `evidence` | 위험 점검 결과 (`risk` 노드) |
| `order_id` | 만든 주문서 번호 (`preview` 노드) |
| `rule` | 등록할 규칙 (`rule_preview` 노드) |
| `decision` | 승인/거절 (`approval` 노드) |
| `steps`, `t0`, `research_done` | 원인 조사 루프의 실행 기록, 시작 시각, 종료 여부 |
| `proposal`, `after` | 다음 행동 선택지와 고른 뒤 갈 노드 |
| `stop` | 중간에 멈춤 (종목 없음, 시세 실패 등) |
| `replies` | 화면에 보낼 메시지. `operator.add`로 노드마다 **누적** |

## 노드

| 노드 | 하는 일 | 실행 기록의 결과 |
| --- | --- | --- |
| `parse` | 요청 해석 (`parse_intent`). 감시 트리거처럼 `intent`가 이미 있으면 건너뜀 | 의도: 주문서 / 원인 조사 … |
| `quote` | 시세 조회(실패하면 1번 재시도), 수량 결정 (수량 > 전량 매도 > 금액÷가격) | 완료 / 중단 → END |
| `risk` | `risk_check`: 예수금, 비중, 투자경고, 위험 공시 | 완료 / 중단 → END |
| `preview` | `preview_order`로 PENDING 주문서 생성, 주문서 메시지 작성. 규칙 발동이면 기준·수량·하락 원인을 붙임 | 주문서 #N |
| `rule_preview` | 규칙 값 검증(퍼센트·비율·보유 여부), 미리보기 메시지 | 완료 |
| `approval` | **`interrupt()`** 로 승인/거절을 기다림 | ⏸ interrupt → (재실행) 선택: 승인/거절 |
| `execute` | 승인 뒤에만: `place_order` 또는 `register_rule` | 완료 |
| `reject` | 주문서를 REJECTED로 기록 (규칙은 등록 안 함) | 완료 |
| `research_step` | 원인 조사 도구를 하나 실행 (LLM이 고르거나 정해진 순서) | get_news 실행 · 조사 끝 |
| `answer` | 조사 결과·보고서 작성. 감시 보고서면 다음 행동 선택지를 만듦 | 완료 / 선택지 제시 |
| `propose` | **`interrupt()`** 로 다음 행동 선택을 기다림 | ⏸ interrupt → (재실행) 다음: 주문서/규칙 미리보기/END |
| `briefing` | 보유 종목 브리핑, 손실 중인데 규칙 없는 종목이 있으면 선택지 | 완료 / 선택지 제시 |
| `estimate` | 금액으로 몇 주인지 계산만 (주문서 없음) | 완료 |
| `portfolio` | 잔고 표 | 완료 |
| `smalltalk` | 인사·감사는 정해진 답, 잡담은 LLM이 짧게 | 완료 |
| `clarify` | 되묻기, 도움말, 소개 | 완료 |

## 흐름

```mermaid
flowchart TD
    S([START]) --> P[parse]
    P -->|order| Q[quote]
    P -->|estimate| E[estimate]
    P -->|rule| RP[rule_preview]
    P -->|research| RS[research_step]
    P -->|briefing| B[briefing]
    P -->|portfolio| PF[portfolio]
    P -->|smalltalk| ST[smalltalk]
    P -->|그 외| C[clarify]

    Q -->|stop| X([END])
    Q --> R[risk]
    R -->|stop| X
    R --> PV[preview]
    PV --> A{{approval<br/>interrupt}}
    RP --> A
    A -->|approve| EX[execute]
    A -->|reject| RJ[reject]

    RS -->|research_done 아님| RS
    RS -->|research_done| AN[answer]
    AN -->|proposal 있음| PR{{propose<br/>interrupt}}
    B -->|proposal 있음| PR
    AN --> X
    B --> X
    PR -->|매도·매수 선택| Q
    PR -->|손절 규칙 선택| RP
    PR -->|계속 보유·사지 않음| X

    EX --> X
    RJ --> X
    E --> X
    PF --> X
    ST --> X
    C --> X
```

## interrupt와 재실행

- `approval`과 `propose`는 `interrupt({...options})`를 부릅니다. 그래프는 여기서 멈추고, 선택지가 `Session.prompt`에 담겨 화면에 버튼으로 나옵니다.
- 버튼을 누르면 `Command(resume=선택값)`으로 같은 스레드를 이어서 실행합니다.
- **이어서 실행할 때 interrupt가 있던 노드는 처음부터 다시 실행됩니다.** 그래서 `approval` 노드는 **선택만 결정하고 장부에는 아무것도 쓰지 않습니다.** 체결은 다음 노드인 `execute`에서만 합니다. 실행 기록의 LangGraph 탭에서 `approval`이 "⏸ interrupt"와 "선택: 승인"으로 두 번 찍히는 것이 이 재실행입니다.
- 승인을 두 번 눌러도 체결은 1번입니다.
  1. 첫 선택에서 `Session.pending`이 비워지므로, 두 번째 선택은 "기다리는 선택이 없습니다"로 끝납니다.
  2. 장부의 `fill_order`는 PENDING 주문서만 체결합니다.
  3. DB 트리거가 APPROVED가 아닌 주문의 체결을 막고, `fills.order_id`는 UNIQUE입니다.

## 체크포인터와 스레드

- `InMemorySaver`를 씁니다. 요청 하나(메시지, 감시 트리거, 브리핑)마다 새 `thread_id`(uuid)로 시작합니다.
- `Session._run`은 실행 뒤 `graph.get_state(cfg).next`가 있으면 그 스레드를 `pending`으로 기억합니다.
- `replies`는 누적되므로, 이미 화면에 보낸 개수(`_seen[thread]`)를 기억해 새 메시지만 돌려줍니다.

## 감시 트리거 대기열 (`Session.deferred`)

- 30분 진행이나 실시간 감시에서 손절 규칙 발동, 급등락이 생기면 그래프 입력(`intent`)을 `deferred`에 넣습니다.
- 선택을 기다리는 스레드가 없을 때 하나씩 꺼내 새 스레드로 시작합니다(`_start_deferred`). 선택을 기다리는 동안에는 다음 트리거를 시작하지 않습니다.
- 규칙 발동 → `{"type": "order", "side": "SELL", "source": "RULE", "rule_info": …}` → `parse`를 건너뛰고 `quote`부터 실행합니다.
- 급등락 → `{"type": "research", "alert": {...}}` → `research_step`부터 실행하고, `answer`가 보고서와 선택지를 만듭니다.

## 원인 조사 루프

- 계획(`plan_for`): 종목이 있으면 `get_quote` → `search_disclosure` → `get_news`, 없으면 `search_disclosure`만.
- 한 걸음에 도구 하나. LLM이 있고 시간 제한(30초) 안이면 LLM이 다음 도구를 고릅니다. 고르지 않거나 계획 밖 도구면 남은 순서대로 진행합니다.
- 끝나는 조건: 남은 도구가 없음, 최대 3번(`research.max_iterations`), 또는 LLM이 `finish`를 고르고 공시·뉴스 중 하나라도 봤을 때. **감시 보고서는 `finish`를 무시하고 공시·뉴스를 모두 봅니다.**
- 시간 제한은 LLM 선택에만 겁니다. 넘으면 남은 도구는 LLM 없이 빠르게 마저 실행합니다 (CPU에서 느려도 공시·뉴스 검색을 건너뛰지 않게).

## 실행 기록

- 모든 노드는 `traced(name, fn)`로 감싸 실행할 때마다 `tool_calls` 테이블에 `node:<이름>`으로 기록합니다.
- interrupt로 멈추면 `GraphInterrupt`를 잡아 "⏸ interrupt — 사용자 선택을 기다림"을 남기고 다시 던집니다.
- 화면 아래 **LangGraph 흐름** 탭이 이 기록을 보여 줍니다.

## 테스트

- `test_stop_loss_flow`: 14:00 손절 주문서, 승인 두 번 → 체결 1건
- `test_stop_loss_order_rejected`, `test_rule_rejected`: 거절 → 체결·등록 0건
- `test_busy_while_pending`, `test_live_paused_while_waiting`: 선택 대기 중엔 다른 요청과 시계가 멈춤
- `test_timeout_still_checks_disclosures_and_news`: 시간 제한을 넘어도 공시·뉴스 검색
