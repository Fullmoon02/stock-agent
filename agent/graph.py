"""LangGraph 에이전트.

요청 해석 → (주문) 시세·수량 → 위험 점검 → 주문서 → 승인 대기(interrupt) → 모의 체결 / 거절 기록
          → (규칙) 규칙 미리보기 → 승인 대기 → 등록
          → (조사) 도구 선택 반복 → 근거 요약 또는 원인 미확인 안내
                 └ 감시가 찾은 급등락이면 → 보고서 → 다음 행동 선택(interrupt) → 매도 주문서 / 규칙 / 보유
          → (브리핑) 계좌·시장 요약 → 손실 중인데 규칙 없는 종목이 있으면 행동 선택(interrupt)
          → (수량 계산) 금액으로 몇 주인지 안내만, 주문서는 만들지 않음
          → (잔고) 보유 현황
          → (일상 대화) 인사·감사는 정해진 답, 잡담은 LLM이 짧게 답하고 할 수 있는 일로 안내
"""
import operator
import time
from typing import Annotated, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.errors import GraphInterrupt
from langgraph.types import interrupt

from .data import josa
from .parser import parse_intent
from .tools import RESEARCH_TOOL_SPECS, ToolError

# 처음 화면과 "뭐 할 수 있어?"에 보내는 소개 메시지 (채팅에 그대로 보이므로 이모지 포함)
INTRO = ("### 👋 충동매매를 막는 모의 매매 비서\n"
         "가상 장부에서만 거래해요 · 매수·매도를 추천하지 않아요 · 버튼으로 승인해야만 체결돼요\n\n"
         "**이런 일을 도와드려요**\n"
         "- 🧾 **주문서** — \"삼성전자 50만원어치 사줘\"\n"
         "- 🛡 **손절·익절 규칙** — \"카카오 -5%면 절반 팔아줘\"\n"
         "- 🔎 **원인 조사** — \"가상테마주 왜 올랐어?\"\n"
         "- 📋 **잔고·브리핑** — \"내 잔고 보여줘\"\n"
         "- 🚨 **실시간 감시** — 아래 [실시간 감시 시작] 버튼\n\n"
         "<sub>주문 전에 위험(비중·투자경고·위험 공시)을 점검하고, 규칙이 발동해도 매도 주문서로 다시 여쭤봐요</sub>")

# 승인 대기에서 보여 주는 버튼 (value는 그래프로 돌아가는 값, label은 화면 글자)
APPROVE_OPTIONS = [{"value": "approve", "label": "✅ 승인"}, {"value": "reject", "label": "❌ 거절"}]
RULE_OPTIONS = [{"value": "approve", "label": "✅ 규칙 등록"}, {"value": "reject", "label": "❌ 등록 안 함"}]
# 급락 보고서에서 '악재 근거가 있다'고 보는 말. 공시·뉴스 제목·본문에 하나라도 있으면 절반 매도를 제안
BAD_WORDS = ("하락", "약세", "우려", "부담", "급락", "유상증자", "전환사채", "소송", "경고", "적자")

# 잡담용 시스템 프롬프트: 짧게, 사람인 척하지 않고, 추천하지 않음
SMALLTALK_SYSTEM = ("너는 모의 주식 매매 비서 챗봇이다. 사용자의 일상적인 말에 친근하고 자연스럽게 한국어 1~2문장으로 "
                    "짧게 답한다. 사용자의 말투에 맞춰 반말이나 존댓말을 쓴다. 실제 사람이라거나 실제로 무언가를 "
                    "했다고 말하지 않는다. 종목 추천이나 매수·매도 권유는 하지 않는다.")
# LLM 없이 바로 답하는 인사·감사
SMALLTALK_FIXED = {
    "greet": "안녕하세요! 😊 모의 매매 비서예요. 무엇을 도와드릴까요?",
    "thanks": "도움이 되었다니 기뻐요! 😊 더 필요한 게 있으면 편하게 말씀해 주세요.",
}
SMALLTALK_HINT = "주식 이야기도 언제든 해 주세요. 예: \"시장 브리핑해줘\", \"내 잔고 보여줘\", \"뭐 할 수 있어?\""

# 해석할 수 없을 때의 도움말
HELP = ("요청을 이해하지 못했습니다. 이렇게 말해 보세요.\n"
        "- 삼성전자 50만원어치 사줘\n- 카카오 -5%면 절반 팔아줘\n- 가상테마주 왜 올랐어?\n- 내 잔고 보여줘")


# 실행 기록(LangGraph 탭)에 보여 줄 노드 설명
NODE_KO = {
    "parse": "요청 해석", "clarify": "되묻기", "smalltalk": "일상 대화", "quote": "시세·수량 계산",
    "risk": "위험 점검", "preview": "주문서 작성", "rule_preview": "규칙 미리보기",
    "approval": "승인 대기 (interrupt)", "execute": "실행 (체결·규칙 등록)", "reject": "거절 기록",
    "research_step": "원인 조사 (도구 1개)", "answer": "보고서·답변 작성", "propose": "다음 행동 선택 (interrupt)",
    "briefing": "보유 종목 브리핑", "portfolio": "잔고 보기", "estimate": "수량 계산만",
}


# 그래프 상태. total=False: 노드마다 필요한 키만 채운다.
# replies만 operator.add로 누적되고, 나머지 키는 노드가 돌려준 값으로 덮어쓴다.
class State(TypedDict, total=False):
    text: str
    last_code: str
    intent: dict
    code: str
    side: str
    qty: int
    price: int
    quote: dict
    warnings: list
    evidence: list
    order_id: int
    rule: dict
    decision: str
    stop: bool
    steps: list
    t0: float
    research_done: bool
    proposal: dict
    after: str
    replies: Annotated[list, operator.add]


def build_graph(tools, llm=None):
    """LangGraph 그래프를 만들어 컴파일한다.

    tools: 도구 모음 (시세·장부·RAG에 접근), llm: Ollama 클라이언트 또는 None(규칙 기반).
    노드 함수들은 이 함수 안에 정의해 tools·llm·market·ledger·settings를 클로저로 공유한다.
    각 노드는 상태(State)를 받아 바꿀 키만 dict로 돌려준다. replies는 노드마다 누적된다.
    체크포인터는 InMemorySaver: interrupt에서 멈춘 스레드를 Command(resume=...)로 이어 간다.
    """
    market, ledger, s = tools.market, tools.ledger, tools.market.settings
    disclaimer = s["disclaimer"]

    def foot(*notes):
        """메시지 맨 아래: 구분선 + 작은 글씨 안내 (매번 같은 자리에 같은 모양)."""
        return ["", "---", "<sub>" + " · ".join([*notes, disclaimer]) + "</sub>"]

    def stop(msg):
        """흐름을 멈추고 안내 한 줄만 보낸다. 다음 분기에서 stop이면 END로 간다."""
        return {"stop": True, "replies": [msg]}

    def ask_stock(it):
        """종목을 알 수 없을 때 되묻기. 종목을 추측해서 진행하지 않는다."""
        if it.get("ambiguous"):
            return stop("여러 종목이 함께 언급되었습니다. 한 번에 한 종목만 말해 주세요.")
        return stop("어떤 종목인지 정확한 이름으로 알려 주세요. 종목을 추측해서 주문하지 않습니다.")

    # ---------- 요청 해석 ----------
    INTENT_KO = {"order": "주문서", "estimate": "수량 계산만", "rule": "규칙 등록", "research": "원인 조사",
                 "portfolio": "잔고", "briefing": "브리핑", "smalltalk": "일상 대화", "clarify": "되묻기"}

    def parse(state):
        """요청 해석 노드. 사용자 문장을 intent로 바꾸고 해석 과정을 실행 기록에 남긴다.

        감시 트리거(규칙 발동, 급등락)처럼 입력에 intent가 이미 있으면 아무것도 하지 않는다.
        실행 기록(Function Calling 탭)에는 누가 해석했는지(LLM/규칙), 모델이 고른 도구와 인자,
        코드가 고친 값, 최종 의도와 대상(종목·금액·수량)을 남긴다.
        """
        if state.get("intent"):  # 감시 트리거처럼 해석이 이미 정해진 경우
            return {}
        it = parse_intent(state["text"], market, llm)
        tr = it.pop("trace", {})
        fixes = list(tr.get("fixes", []))
        # "계산만 해줘"처럼 종목을 생략하면 직전 대화의 종목을 쓴다
        if it["type"] == "estimate" and not it.get("code") and not it.get("ambiguous") and state.get("last_code"):
            it["code"] = state["last_code"]
            it["from_context"] = True
            fixes.append(f"종목 → {market.name(it['code'])} (직전 대화)")
        # 실행 기록: 누가 해석했는지, 모델이 고른 도구·인자, 코드가 고친 값
        if tr.get("parser") == "llm":
            name = f"요청 해석 · LLM {tr['sec']}초"
            args = {"모델이 고른 도구": tr["tool"], "인자": tr["args"]}
        else:
            name = "요청 해석 · 규칙 기반" + (f" {tr['sec']}초" if tr.get("sec") is not None else "")
            args = {"사유": tr.get("why", "")}
        target = []
        if it.get("code"):
            target.append(market.name(it["code"]))
        if it.get("amount"):
            target.append(f"{it['amount']:,}원")
        if it.get("qty"):
            target.append(f"{it['qty']}주")
        summary = (f"보정: {'; '.join(fixes)} · " if fixes else "보정 없음 · ") + \
            f"최종: {INTENT_KO.get(it['type'], it['type'])} {' '.join(target)}".strip()
        ledger.log_tool(market.now, name, args, summary, True)
        return {"intent": it}

    def route_intent(state):
        """의도 종류 → 다음 노드. 모르는 종류는 되묻기(clarify)."""
        return {"order": "quote", "estimate": "estimate", "rule": "rule_preview", "research": "research_step",
                "portfolio": "portfolio", "briefing": "briefing",
                "smalltalk": "smalltalk"}.get(state["intent"]["type"], "clarify")

    def clarify(state):
        """되묻기 노드: 소개 요청이면 소개, LLM이 만든 질문이 있으면 그 질문, 아니면 도움말."""
        it = state["intent"]
        if it.get("intro"):
            return {"replies": [INTRO]}
        return {"replies": [it.get("question") or HELP]}

    # ---------- 일상 대화 ----------
    def smalltalk(state):
        """일상 대화 노드. 인사·감사는 정해진 답, 그 밖의 잡담은 LLM이 짧게 답한다.

        LLM이 없거나 실패하면 정해진 소개 문장으로 대신한다. 끝에 할 수 있는 일을 안내한다.
        """
        it, text = state["intent"], state.get("text", "")
        if it.get("kind") in SMALLTALK_FIXED:
            return {"replies": [SMALLTALK_FIXED[it["kind"]]]}
        reply = None
        if llm is not None:
            try:
                reply = llm.chat([{"role": "system", "content": SMALLTALK_SYSTEM},
                                  {"role": "user", "content": text}], max_tokens=160)["content"].strip()
            except Exception as e:
                print(f"[LLM] 일반 대화 처리 실패: {e}")
        if not reply:
            reply = "저는 주식 모의투자를 도와드리는 AI 비서예요 😊"
        return {"replies": [f"{reply}\n\n{SMALLTALK_HINT}"]}

    # ---------- 주문 ----------
    def quote(state):
        """주문 1단계: 시세 조회와 수량 결정.

        시세 조회가 실패하면 한 번 더 시도하고, 그래도 실패하면 가격을 추측하지 않고 멈춘다.
        수량 우선순위: 원문 수량 > (매도) 전량 > 금액 ÷ 가격(내림).
        매도는 보유 여부와 보유 수량을 넘지 않는지 확인한다.
        """
        it = state["intent"]
        code, side = it.get("code"), it.get("side")
        if not code:
            return ask_stock(it)
        if side not in ("BUY", "SELL"):
            return stop("사실지 파실지 함께 말해 주세요.")
        for _ in range(2):  # 데이터 오류 → 한 번 재시도 후 안내
            try:
                q = tools.get_quote(code=code)
                break
            except ToolError as e:
                err = e
        else:
            return stop(f"{market.name(code)} 시세를 확인할 수 없어 주문서를 만들지 않았습니다. "
                        f"가격을 추측하지 않습니다. (사유: {err})")
        price = q["price"]
        held = ledger.holdings().get(code, {"qty": 0})["qty"]
        if side == "SELL" and held == 0:
            return stop(f"{josa(market.name(code), '을', '를')} 보유하고 있지 않아 팔 수 없습니다.")
        if side == "SELL" and it.get("all"):
            qty = held
        elif it.get("qty"):
            qty = int(it["qty"])
        elif it.get("amount"):
            qty = tools.calc_quantity(amount=int(it["amount"]), price=price)["qty"]
            if qty == 0:
                return stop(f"금액이 1주 가격({price:,}원)보다 적어 주문서를 만들지 않았습니다.")
        else:
            return stop("얼마어치(금액) 또는 몇 주인지 알려 주세요. 예: 삼성전자 50만원어치 사줘")
        if side == "SELL" and qty > held:
            return stop(f"보유 수량({held:,}주)보다 많이 팔 수 없습니다.")
        return {"code": code, "side": side, "qty": qty, "price": price, "quote": q}

    def risk(state):
        """주문 2단계: 위험 점검. 경고와 근거 공시를 상태에 담는다. 예수금 부족이면 멈춘다."""
        try:
            r = tools.risk_check(code=state["code"], side=state["side"], qty=state["qty"], price=state["price"])
        except ToolError as e:
            return stop(f"주문서를 만들지 않았습니다: {e}")
        return {"warnings": r["warnings"], "evidence": r["evidence"]}

    def preview(state):
        """주문 3단계: 주문서를 만들고(PENDING) 사용자에게 보여 준다. 체결은 하지 않는다.

        규칙이 만든 주문서(rule_info 있음)에는 초보자가 판단할 수 있도록
        내가 정한 기준(기준가, 발동 가격), 지금 가격, 보유 중 몇 주를 파는지, 하락 원인(공시·뉴스)을 붙인다.
        """
        it = state["intent"]
        code, side, qty, price, q = state["code"], state["side"], state["qty"], state["price"], state["quote"]
        try:
            res = tools.preview_order(code=code, side=side, qty=qty, price=price, warnings=state["warnings"],
                                      evidence=state["evidence"], source=it.get("source", "USER"),
                                      rule_id=it.get("rule_id"))
        except ToolError as e:
            return stop(f"주문서를 만들지 못했습니다: {e}")
        side_ko = "매수" if side == "BUY" else "매도"
        cost = f"수수료 {res['fee']:,}원" + (f" · 거래세 {res['tax']:,}원" if res["tax"] else "")
        lines = [f"### 🧾 {side_ko} 주문서 #{res['order_id']}",
                 f"**{market.name(code)}** ({code}) · 모의 주문" + (f" · {it['reason']}" if it.get("reason") else ""),
                 "",
                 f"- **수량·가격** {qty:,}주 × {price:,}원 = **{res['amount']:,}원**",
                 f"- **예상 비용** {cost}",
                 f"- **기준 시세** {q['as_of']} · 전일 대비 {q['change_rate']:+.2f}%",
                 "- **위험 점검** " + (f"⚠ 경고 {len(state['warnings'])}건" if state["warnings"] else "✅ 이상 없음")]
        if state["warnings"]:
            lines += ["", "**⚠ 위험 경고**"] + [f"- {w}" for w in state["warnings"]]
        if state["evidence"]:
            lines += ["", "**📄 근거 공시**"]
            lines += [f"- {e['rcept_dt']} [{e['title']}]({e['url']})" for e in state["evidence"]]
        ri = it.get("rule_info")
        if ri:  # 규칙이 만든 주문서: 초보자가 무엇을 기준으로 얼마나 파는지 바로 보이게
            reg = f" · {ri['registered_at']} 등록" if ri.get("registered_at") else ""
            lines += ["", f"**🛡 내가 정한 {ri['label']} 기준**{reg}",
                      f"- 기준가(평단가) **{ri['base']:,.0f}원** 대비 {ri['threshold']:+.1f}% "
                      f"→ **{ri['trigger']:,.0f}원 {'이하' if ri['threshold'] < 0 else '이상'}**이면 매도",
                      f"- 지금 **{ri['price']:,}원** (기준가 대비 {ri['change']:+.1f}%) → ✅ 가격 기준 도달",
                      f"- 보유 **{ri['held']:,}주** 중 {ri['ratio']:.0%} = **{ri['sell_qty']:,}주** 매도 "
                      f"(매도 후 {ri['held'] - ri['sell_qty']:,}주 남음)"]
            lines += cause_lines(code, "하락" if ri["threshold"] < 0 else "상승")
        lines += foot("✅ 승인하면 가상 장부에 모의 체결", "❌ 거절하면 아무 주문도 실행하지 않음")
        return {"order_id": res["order_id"], "replies": ["\n".join(lines)]}

    def cause_lines(code, move):
        """규칙 발동 주문서에 붙이는 원인 확인: 현재 모의 시각까지 발표된 공시(RAG)·뉴스만 근거로 쓴다."""
        name = market.name(code)
        try:
            discl = tools.search_disclosure(code=code, query=f"{name} 주가 {move} 원인",
                                            days=s["risk"]["disclosure_lookback_days"])
            news = tools.get_news(code=code)
        except ToolError:
            discl, news = [], []
        out = ["", f"**🔎 {move} 원인** · {market.now}까지 발표된 공시·뉴스"]
        for d in discl:
            out += [f"- 📄 공시 {d['published_at']} [{d['title']}]({d['url']})",
                    f"  <br>{d['body'].replace('[더미 데이터] ', '')}"]
        for n in news:
            out.append(f"- 📰 뉴스 {n['published_at']} [{n['title']}]({n['link']})")
        if not discl and not news:
            out.append(f"- ❓ 현재 시각까지 확인된 자료로는 {move} 원인을 알 수 없습니다. 원인을 추측하지 않습니다.")
        cause = "근거 자료 확인됨" if discl or news else "**미확인**"
        out += ["", f"> 📌 {move} 원인은 {cause} · 내가 정한 가격 기준에는 **도달**  ",
                "> 이 규칙은 원인과 상관없이 가격만으로 발동합니다. 근거를 읽고 승인할지 직접 정해 주세요."]
        return out

    # ---------- 수량 계산만 (주문서 없음) ----------
    def estimate(state):
        """수량 계산만 하는 노드 (주문서를 만들지 않음).

        종목이 있으면 그 종목, 없으면 보유·관심 종목 각각에 대해 금액으로 몇 주인지 계산한다.
        주문서를 만들지 않았다는 사실을 메시지와 실행 기록(결과) 양쪽에 남긴다.
        """
        it = state["intent"]
        amount = it.get("amount")
        if not amount:
            return stop("얼마로 계산할지 금액을 알려 주세요. 예: 50만 원이면 몇 주야?")
        if it.get("ambiguous"):
            return ask_stock(it)
        codes = [it["code"]] if it.get("code") else sorted(set(ledger.holdings()) | set(s["watch"].get("watchlist", [])))
        lines = ["### 🧮 수량 계산 (주문 아님)", f"{amount:,}원 기준 · {market.now} 시세", ""]
        results = []
        for code in codes:
            try:
                price = tools.get_quote(code=code)["price"]
                c = tools.calc_quantity(amount=amount, price=price)
            except ToolError as e:
                lines.append(f"- {market.name(code)}: 시세를 확인하지 못했습니다 ({e})")
                continue
            results.append(f"{market.name(code)} {c['qty']}주")
            fee = int(c["amount"] * s["trade"]["fee_rate"])
            lines.append(f"- {market.name(code)}: {amount:,}원 ÷ {price:,}원 = **{c['qty']:,}주** "
                         f"· 남는 돈 {c['remainder']:,}원 · 수수료 약 {fee:,}원 별도")
        if it.get("from_context"):
            lines[1] += f" · 종목을 말하지 않아 직전 대화의 {market.name(it['code'])} 기준"
        name = market.name(codes[0]) if len(codes) == 1 else "삼성전자"
        lines += ["", "🧾 **주문서는 만들지 않았습니다.** 장부에도 아무 변화가 없습니다."]
        lines += foot(f"사려면 \"{name} {amount // 10_000}만원어치 사줘\"처럼 말해 주세요")
        ledger.log_tool(market.now, "결과", {"요청": "수량 계산만"},
                        "주문서 생성 안 함 · " + ", ".join(results), True)
        return {"replies": ["\n".join(lines)]}

    # ---------- 규칙 ----------
    def rule_preview(state):
        """손절·익절 규칙 미리보기. 값을 검증하고 등록할 규칙을 상태에 담는다 (등록은 승인 뒤).

        기준가는 등록 시점의 평단가, 발동 가격 = 기준가 × (1 + 퍼센트/100), 팔 수량 = 보유 × 비율(최소 1주).
        """
        it = state["intent"]
        code = it.get("code")
        if not code:
            return ask_stock(it)
        th, ratio = it.get("threshold_pct"), it.get("sell_ratio")
        example = "예: 카카오 -5%면 절반 팔아줘"
        if th is None or th == 0:
            return stop(f"몇 % 기준인지 알려 주세요. {example}")
        if ratio is None or not 0 < ratio <= 1:
            return stop(f"얼마나 팔지(절반, 전부 등)를 한 문장에 함께 말해 주세요. {example}")
        held = ledger.holdings().get(code)
        if not held:
            return stop(f"{josa(market.name(code), '을', '를')} 보유하고 있지 않아 손절·익절 규칙을 걸 수 없습니다.")
        rule_type = "STOP_LOSS" if th < 0 else "TAKE_PROFIT"
        base = held["avg_price"]
        trigger = base * (1 + th / 100)
        sell_qty = max(1, int(held["qty"] * ratio))
        label = "손절" if rule_type == "STOP_LOSS" else "익절"
        lines = [f"### 🛡 {label} 규칙 미리보기",
                 f"**{market.name(code)}** ({code}) · 보유 {held['qty']:,}주 · 아직 등록 전",
                 "",
                 f"- **조건** 평단가 {base:,.0f}원 대비 {th:+.1f}% → **{trigger:,.0f}원 {'이하' if th < 0 else '이상'}**",
                 f"- **실행** {held['qty']:,}주 중 {ratio:.0%} = **{sell_qty:,}주** 매도 주문서를 만들어 승인 요청"]
        try:
            q = tools.get_quote(code=code)
            lines.append(f"- **지금** {q['price']:,}원 (평단가 대비 {(q['price'] - base) / base * 100:+.1f}%)")
        except ToolError:
            lines.append("- **지금** 시세를 확인하지 못했습니다.")
        lines += ["", "조건이 되어도 바로 팔지 않고, 매도 주문서를 다시 보여 드립니다."]
        lines += foot("✅ 규칙 등록을 누르면 저장")
        rule = {"code": code, "rule_type": rule_type, "threshold_pct": th, "base_price": base, "sell_ratio": ratio}
        return {"rule": rule, "replies": ["\n".join(lines)]}

    # ---------- 승인 ----------
    def approval(state):
        """승인 대기 노드. interrupt()로 멈추고 사용자가 고른 값을 decision에 담는다.

        이어서 실행할 때 이 노드는 처음부터 다시 실행되므로 장부에는 아무것도 쓰지 않는다.
        실제 체결·등록은 다음 노드(execute)에서만 한다.
        """
        kind = "rule" if state["intent"]["type"] == "rule" else "order"
        decision = interrupt({"kind": kind, "order_id": state.get("order_id"),
                              "options": RULE_OPTIONS if kind == "rule" else APPROVE_OPTIONS})
        return {"decision": "approve" if decision == "approve" else "reject"}

    def execute(state):
        """승인 뒤 실행 노드: 규칙이면 등록, 주문이면 모의 체결.

        체결은 장부의 한 트랜잭션으로 처리된다. 실패하면 주문서는 FAILED로 남고 안내만 보낸다.
        """
        it = state["intent"]
        if it["type"] == "rule":
            r = tools.register_rule(**state["rule"])
            return {"replies": [f"🛡 **규칙 #{r['rule_id']} 등록 완료**  \n"
                                "실시간 감시나 [다음 시각 ▶]으로 시세가 움직이면 조건을 확인합니다."]}
        oid = state["order_id"]
        try:
            f = tools.place_order(order_id=oid, reason=it.get("reason") or state.get("text", ""),
                                  evidence=state.get("evidence", []))
        except ToolError as e:
            return {"replies": [f"체결하지 못했습니다 (주문서 #{oid}): {e} 실패로 기록했습니다."]}
        held = ledger.holdings().get(f["code"], {"qty": 0})["qty"]
        cost = f"수수료 {f['fee']:,}원" + (f" · 거래세 {f['tax']:,}원" if f["tax"] else "")
        return {"replies": [
            f"✅ **모의 체결 완료** · 주문서 #{oid}\n"
            f"- **{market.name(f['code'])}** {f['qty']:,}주 {'매수' if f['side'] == 'BUY' else '매도'} "
            f"× {f['price']:,}원 · {cost}\n"
            f"- 남은 보유 {held:,}주 · 예수금 {f['cash_after']:,}원"]}

    def reject(state):
        """거절 노드: 주문서는 REJECTED로 기록, 규칙은 등록하지 않는다. 체결은 없다."""
        if state["intent"]["type"] == "rule":
            return {"replies": ["규칙을 등록하지 않았습니다."]}
        ledger.reject_order(state["order_id"], market.now)
        return {"replies": [f"❌ **거절** · 주문서 #{state['order_id']}  \n"
                            "아무 주문도 실행하지 않았고 거절 기록만 남겼습니다."]}

    # ---------- 원인 조사 루프 ----------
    def plan_for(it):
        """원인 조사 계획: 실행할 수 있는 도구와 고정 인자 목록.

        종목이 있으면 시세 → 공시 → 뉴스, 없으면 공시 검색만. LLM은 이 안에서만 고를 수 있다.
        """
        code, question = it.get("code"), it.get("question") or ""
        days = s["risk"]["disclosure_lookback_days"]
        if code:
            return [("get_quote", {"code": code}),
                    ("search_disclosure", {"code": code, "query": question, "days": days}),
                    ("get_news", {"code": code})]
        return [("search_disclosure", {"query": question, "days": days})]

    def llm_choose(it, steps, plan):
        """LLM에게 다음 조사 도구 하나를 고르게 한다 (Function Calling).

        반환: (도구 이름, 인자) / "finish" / None(고르지 않았거나 계획 밖 도구).
        계획 밖 도구는 무시하고, 인자는 계획 값으로 고정한다 (검색어만 모델 값을 씀).
        고른 결과와 응답 시간을 실행 기록에 남긴다.
        """
        name = market.name(it["code"]) if it.get("code") else "(지정 안 됨)"
        done = "\n".join(f"- {st['tool']}: {str(st['result'])[:300]}" for st in steps) or "(아직 없음)"
        msgs = [{"role": "system", "content": "너는 주가 변동 원인을 조사한다. 도구를 한 번에 하나만 호출한다. "
                                              "공시와 뉴스를 확인해 근거가 충분하면 finish를 호출한다."},
                {"role": "user", "content": f"질문: {it.get('question')}\n종목: {name} {it.get('code') or ''}\n"
                                            f"지금까지 결과:\n{done}"}]
        t = time.time()
        out = llm.chat(msgs, tools=RESEARCH_TOOL_SPECS, max_tokens=96)
        sec = round(time.time() - t, 1)
        call = out["tool_calls"][0] if out["tool_calls"] else None

        def log(result):
            """조사 도구 선택 결과를 실행 기록에 남긴다."""
            ledger.log_tool(market.now, f"도구 선택 · LLM {sec}초",
                            {"모델이 고른 도구": call["name"] if call else "없음",
                             "인자": call["arguments"] if call else {}}, result, True)

        if call is None:
            log("도구를 고르지 않음 → 정해진 순서로 진행")
            return None
        if call["name"] == "finish":
            log("finish (조사 끝내기)")
            return "finish"
        for name_, args in plan:  # 계획에 있는 도구만 허용, 종목코드는 계획 값으로 고정
            if name_ == call["name"]:
                if name_ == "search_disclosure" and call["arguments"].get("query"):
                    args = {**args, "query": str(call["arguments"]["query"])}
                fixed = {k: v for k, v in args.items() if call["arguments"].get(k) != v}
                log(f"실행: {name_}" + (f" · 코드가 고정한 값 {fixed}" if fixed else ""))
                return (name_, args)
        log("계획에 없는 도구 → 무시하고 정해진 순서로 진행")
        return None

    def research_step(state):
        """원인 조사 한 걸음: 도구 하나를 실행하고 계속할지 정한다.

        LLM이 있고 시간 제한 안이면 LLM이 고르고, 아니면 계획에 남은 순서대로 실행한다.
        끝나는 조건: 남은 도구 없음, 최대 반복 횟수, 또는 (감시 보고서가 아닐 때) LLM이 finish를 고르고 공시·뉴스를 봤음.
        """
        it = state["intent"]
        steps = list(state.get("steps") or [])
        t0 = state.get("t0") or time.time()
        called = {st["tool"] for st in steps}
        plan = plan_for(it)
        remaining = [p for p in plan if p[0] not in called]
        choice = None
        # 시간 제한은 LLM 선택에만 건다. 넘으면 남은 도구는 정해진 순서로 빠르게 마저 호출한다
        # (CPU에서 LLM이 느려도 공시·뉴스 검색을 건너뛰지 않게)
        in_time = time.time() - t0 <= s["research"]["timeout_seconds"]
        if llm is not None and remaining and in_time:
            try:
                c = llm_choose(it, steps, plan)
            except Exception as e:
                print(f"[LLM] 도구 선택 실패, 순서대로 진행: {e}")
                c = None
            looked = called & {"search_disclosure", "get_news"}
            if c == "finish" and looked and not it.get("alert"):  # 급등락 보고서는 공시·뉴스를 모두 본다
                remaining = []
            elif c not in (None, "finish") and c[0] not in called:
                choice = c
        if choice is None and remaining:
            choice = remaining[0]
        if choice is not None:
            name, args = choice
            try:
                result = getattr(tools, name)(**args)
            except ToolError as e:
                result = {"error": str(e)}
            steps.append({"tool": name, "args": args, "result": result})
        done = (choice is None or len(steps) >= s["research"]["max_iterations"]
                or not [p for p in plan if p[0] not in {st["tool"] for st in steps}])
        return {"steps": steps, "t0": t0, "research_done": done}

    def answer(state):
        """조사 결과 메시지를 만든다. 감시가 만든 조사(alert)면 보고서 형식과 다음 행동 선택지를 붙인다.

        근거(공시·뉴스)가 있으면 LLM이 근거만으로 요약하고 근거 목록과 링크를 붙인다.
        근거가 없으면 원인을 알 수 없다고 말하고 추측하지 않는다.
        """
        it = state["intent"]
        steps = state.get("steps") or []
        q = next((st["result"] for st in steps if st["tool"] == "get_quote" and "error" not in st["result"]), None)
        discl = [d for st in steps if st["tool"] == "search_disclosure" and isinstance(st["result"], list)
                 for d in st["result"]]
        news = [n for st in steps if st["tool"] == "get_news" and isinstance(st["result"], list)
                for n in st["result"]]
        title = market.name(it["code"]) if it.get("code") else "공시 검색"
        alert = it.get("alert")
        if alert:
            icon = "📈" if alert["word"] == "급등" else "📉"
            lines = [f"### 🚨 {title} {alert['word']} 보고서", f"{market.now} · {icon} {alert['detail']}", ""]
        else:
            lines = [f"### 🔎 {title} 조사 결과", f"{market.now} 기준", ""]
        if q:
            lines.append(f"- **현재가** {q['price']:,}원 · 전일 대비 {q['change_rate']:+.2f}%")
        acct = account(it["code"]) if alert else None
        if acct:
            lines.append(f"- **내 계좌** {acct['qty']:,}주 · 평단 {acct['avg']:,.0f}원 · 평가손익 "
                         f"{acct['pnl']:+,.0f}원 ({acct['pnl_pct']:+.1f}%) · 비중 {acct['weight']:.1%}")
        elif alert:
            lines.append("- **내 계좌** 보유하지 않은 관심 종목")
        lines += ["", "**🔎 원인**"]
        if not discl and not news:
            move = ("상승" if alert["word"] == "급등" else "하락") if alert else "변동"
            lines += [f"현재 시각({market.now})까지 확인된 자료(최근 {s['risk']['disclosure_lookback_days']}일 공시·뉴스)로는 "
                      f"{move} 원인을 알 수 없습니다. "
                      + ("원인을 추측하지 않습니다." if alert else "추측하지 않으며, 근거가 없어 행동 제안도 하지 않습니다.")]
        else:
            summary = None
            if llm is not None:
                ev = "\n".join([f"[공시 {d['published_at']}] {d['title']}: {d['body'][:300]}" for d in discl] +
                               [f"[뉴스 {n['published_at']}] {n['title']}: {n['summary']}" for n in news])
                try:
                    summary = llm.chat([
                        {"role": "system", "content": "너는 주식 정보 안내 도우미다. 아래 근거만 사용해 한국어 2~3문장으로 "
                                                      "요약한다. 근거에 없는 내용은 쓰지 않고, 매수·매도를 권유하지 않는다."},
                        {"role": "user", "content": f"질문: {it.get('question')}\n근거:\n{ev}"}],
                        max_tokens=200)["content"].strip()
                except Exception as e:
                    print(f"[LLM] 요약 실패: {e}")
            lines += [summary or "확인된 근거는 아래와 같습니다.", ""]
            lines += [f"- 📄 공시 {d['published_at']} [{d['title']}]({d['url']})" for d in discl]
            lines += [f"- 📰 뉴스 {n['published_at']} [{n['title']}]({n['link']}) · {n['source']}" for n in news]
        lines += foot("🔧 조사에 쓴 도구: " + (" → ".join(st["tool"] for st in steps) or "없음"))
        replies = ["\n".join(lines)]
        if not alert:
            return {"replies": replies}
        if acct:
            p = alert_proposal(it["code"], alert, acct, discl, news)
        else:
            p = buy_proposal(it["code"], alert, discl, news)
        return {"replies": replies + [p["text"]], "proposal": p}

    # ---------- 다음 행동 제안 ----------
    def account(code):
        """보유 종목의 계좌 정보: 수량, 평단, 현재가, 평가손익(원·%), 비중. 보유하지 않으면 None."""
        holdings = ledger.holdings()
        h = holdings.get(code)
        if not h:
            return None
        total = ledger.cash() + sum(x["qty"] * market.price_at_now(c)["price"] for c, x in holdings.items())
        price = market.price_at_now(code)["price"]
        return {"qty": h["qty"], "avg": h["avg_price"], "price": price,
                "pnl": (price - h["avg_price"]) * h["qty"],
                "pnl_pct": (price - h["avg_price"]) / h["avg_price"] * 100,
                "weight": h["qty"] * price / total}

    def has_rule(code):
        """이 종목에 활성 손절·익절 규칙이 있는지."""
        return any(r["code"] == code for r in ledger.rules(active_only=True))

    def stop_rule_option(code, acct, label):
        """손절 규칙 선택지 하나를 만든다.

        하한선은 항상 지금 가격보다 아래에 둔다: 지금 손실이 -4.5%보다 작으면 -5%, 아니면 (지금 손실 - 3%p).
        절반 매도로 제안한다.
        """
        th = -5.0 if acct["pnl_pct"] > -4.5 else float(int(acct["pnl_pct"]) - 3)  # 지금 가격보다 아래에 하한선
        trigger = acct["avg"] * (1 + th / 100)
        return {"value": "rule", "label": f"{label} ({trigger:,.0f}원 이하면 절반 매도)",
                "intent": {"type": "rule", "code": code, "rule_type": "STOP_LOSS", "threshold_pct": th,
                           "sell_ratio": 0.5}}

    def sell_option(code, qty, label, why):
        """매도 주문서 선택지 하나를 만든다 (고르면 주문서 흐름으로, 체결 전에 다시 승인)."""
        return {"value": f"sell_{qty}", "label": label,
                "intent": {"type": "order", "code": code, "side": "SELL", "qty": qty, "source": "USER",
                           "reason": why}}

    def buy_proposal(code, alert, discl, news):
        """보유하지 않은 관심 종목: 매수할지 말지 묻는다. 기본 제안은 '사지 않음'(추격 매수 방지)."""
        name, word = market.name(code), alert["word"]
        price = market.price_at_now(code)["price"]
        risky = [d["report_type"] for d in discl if d["report_type"] in s["risk"]["risk_report_types"]]
        if word == "급등":
            view = "보유하지 않은 종목이 짧은 시간에 급등했습니다. 급등 직후 따라 사는 추격 매수는 충동매매가 되기 쉬워요."
        else:
            view = "보유하지 않은 종목이 짧은 시간에 급락했습니다. 떨어졌다고 바로 사는 것도 근거 없는 매매가 되기 쉬워요."
        if market.stocks[code]["invest_warning"] == "Y":
            view += " 이 종목은 투자경고 종목입니다."
        if risky:
            view += f" 최근 위험 공시({', '.join(dict.fromkeys(risky))})가 있습니다."
        view += " 사더라도 주문서에서 위험 점검을 한 번 더 보여 드립니다."
        why = f"{word} 보고서 확인 후 선택 ({alert['detail']})"
        opts = []
        for amount in (500_000, 1_000_000):
            if amount >= price:
                label = f"🧾 매수 주문서 ({amount // 10_000}만원어치, 약 {amount // price:,}주)"
                opts.append({"value": f"buy_{amount}", "label": label,
                             "intent": {"type": "order", "code": code, "side": "BUY", "amount": amount,
                                        "source": "USER", "reason": why + f", {amount // 10_000}만원어치 매수"}})
        opts.append({"value": "skip", "label": "🙅 사지 않음 · 제안",
                     "reply": f"{josa(name, '을', '를')} 사지 않았습니다. 아무 주문도 하지 않았고 감시는 이어집니다."})
        lines = [f"### 🤔 다음 행동을 골라 주세요", f"**{name}** · 보유하지 않음", "",
                 f"> 💬 **에이전트 의견**  ", f"> {view}"]
        lines += foot("매수를 골라도 바로 체결되지 않고, 주문서를 한 번 더 승인해야 해요")
        return {"text": "\n".join(lines), "options": opts}

    def alert_proposal(code, alert, acct, discl, news):
        """보고서 뒤에 붙는 다음 행동 선택지. 규칙 기반 의견 + 선택지 하나에 '제안' 표시."""
        name, word = market.name(code), alert["word"]
        text_all = " ".join([d["title"] + d["body"] for d in discl] + [n["title"] + n["summary"] for n in news])
        bad = (any(w in text_all for w in BAD_WORDS)
               or any(d["report_type"] in s["risk"]["risk_report_types"] for d in discl))
        over = acct["weight"] > s["risk"]["max_weight"]
        if word == "급락" and bad:
            view = (f"악재로 볼 수 있는 근거(공시·뉴스)가 확인됐습니다. 평가손익은 {acct['pnl_pct']:+.1f}%입니다. "
                    "원인이 실적이나 업황에 관한 것이면 비중을 줄일지 검토해 볼 만합니다.")
            pick = "sell_half"
        elif word == "급락":
            view = ("원인이 확인되지 않은 단기 급락입니다. 근거 없이 바로 파는 것은 충동매매가 될 수 있어요. "
                    "팔지 않고 하한선(손절 규칙)을 정해 두면, 더 떨어질 때 매도 주문서로 다시 여쭤봅니다.")
            pick = "rule"
            if has_rule(code):
                view += " 이미 손절 규칙이 있어 그 기준에 닿으면 매도 주문서로 다시 여쭤봅니다."
                pick = "hold"
        else:
            view = (f"짧은 시간에 크게 올랐습니다 (평가손익 {acct['pnl_pct']:+.1f}%). 급등 직후에는 변동이 큽니다. "
                    "일부 이익을 실현하거나 그대로 두는 것 모두 가능합니다.")
            pick = "sell_half" if over else "hold"
        if over:
            view += f" 이 종목 비중이 {acct['weight']:.1%}로 한도({s['risk']['max_weight']:.0%})를 넘습니다."
        half = acct["qty"] // 2
        why = f"{word} 보고서 확인 후 선택 ({alert['detail']})"
        opts = []
        if half >= 1:
            opts.append(("sell_half", sell_option(code, half, f"📉 절반 매도 주문서 ({half:,}주)", why + ", 절반 매도")))
        opts.append(("sell_all", sell_option(code, acct["qty"], f"📉 전량 매도 주문서 ({acct['qty']:,}주)",
                                             why + ", 전량 매도")))
        if word == "급락" and not has_rule(code):
            opts.append(("rule", stop_rule_option(code, acct, "🛡 손절 규칙 등록")))
        opts.append(("hold", {"value": "hold", "label": "✋ 계속 보유",
                              "reply": f"{josa(name, '을', '를')} 계속 보유합니다. 아무 주문도 하지 않았고 감시는 이어집니다."}))
        for key, o in opts:
            if key == pick:
                o["label"] += " · 제안"
        lines = [f"### 🤔 다음 행동을 골라 주세요", f"**{name}** · 보유 {acct['qty']:,}주", "",
                 f"> 💬 **에이전트 의견**  ", f"> {view}"]
        lines += foot("어느 것을 골라도 바로 체결되지 않고, 매도는 주문서를 한 번 더 승인해야 해요")
        return {"text": "\n".join(lines), "options": [o for _, o in opts]}

    def propose(state):
        """다음 행동 선택 노드. interrupt()로 멈추고, 고른 선택지에 따라 다음 노드를 정한다.

        선택지에 intent가 있으면 주문서(quote) 또는 규칙 미리보기(rule_preview)로 이어 가고,
        없으면(계속 보유, 사지 않음, 괜찮아요) 정해진 답을 보내고 끝낸다.
        """
        p = state["proposal"]
        choice = interrupt({"kind": "action",
                            "options": [{"value": o["value"], "label": o["label"]} for o in p["options"]]})
        opt = next((o for o in p["options"] if o["value"] == choice), p["options"][-1])
        if opt.get("intent"):
            nxt = "quote" if opt["intent"]["type"] == "order" else "rule_preview"
            return {"intent": opt["intent"], "proposal": None, "after": nxt}
        return {"proposal": None, "after": END, "replies": [opt.get("reply", "알겠습니다.")]}

    # ---------- 브리핑 (에이전트가 먼저 말하기) ----------
    def briefing(state):
        """보유 종목 브리핑 (에이전트가 먼저 말하기).

        범위는 보유 종목의 변화: 총자산·손익, 종목별 표, 현재 모의 시각까지 나온 오늘 공시·뉴스.
        평단 대비 -3% 이하인데 손절 규칙이 없는 종목이 있으면 손실이 가장 큰 종목 하나에 대해 규칙을 제안한다.
        처음 화면(intro)이면 소개 메시지를 먼저 보낸다.
        """
        replies = [INTRO] if state["intent"].get("intro") else []
        holdings = ledger.holdings()
        cash = ledger.cash()
        rows, total, cost = [], cash, 0
        for code, h in holdings.items():
            q = market.price_at_now(code)
            total += h["qty"] * q["price"]
            cost += h["qty"] * h["avg_price"]
            rows.append((code, h, q))
        # 범위: 지금 데이터로 설명할 수 있는 '보유 종목의 변화' (가격·손익 + 현재 모의 시각까지 나온 오늘 공시·뉴스)
        lines = ["### 📋 보유 종목 브리핑", f"{market.now} 기준", "",
                 f"총자산 **{total:,}원** · 평가손익 **{total - cash - cost:+,.0f}원** · 예수금 {cash:,}원", "",
                 "| 종목 | 수량 | 현재가 | 오늘 | 평단 대비 | 비중 |",
                 "| --- | ---: | ---: | ---: | ---: | ---: |"]
        news = {}  # 같은 기사가 여러 종목에 걸리면 한 번만 보여 준다
        for code, h, q in rows:
            pnl = (q["price"] - h["avg_price"]) / h["avg_price"] * 100
            rule = " 🛡" if has_rule(code) else ""
            lines.append(f"| **{market.name(code)}**{rule} | {h['qty']:,}주 | {q['price']:,}원 | {q['change_rate']:+.2f}% "
                         f"| {pnl:+.1f}% | {h['qty'] * q['price'] / total:.1%} |")
            today = [("📄 공시", d["published_at"], d["title"], d["url"]) for d in market.disclosures
                     if d["stock_code"] == code and d["rcept_dt"] == market.today and d["published_at"] <= market.now]
            today += [("📰 뉴스", n["published_at"], n["title"], n["link"]) for n in market.news
                      if code in n["stock_codes"].split("|") and n["published_at"][:10] == market.today
                      and n["published_at"] <= market.now]
            for item in today:
                news.setdefault(item, []).append(market.name(code))
        lines += ["", "**오늘 나온 소식**"]
        if news:
            for (kind, at, title, url), names in sorted(news.items(), key=lambda x: x[0][1]):
                lines.append(f"- {kind} {at[11:] or at} [{title}]({url}) · {', '.join(names)}")
        else:
            lines.append("- 보유 종목에 오늘 나온 공시·뉴스가 없습니다.")
        if any(has_rule(code) for code, _, _ in rows):
            lines.append("<sub>🛡 손절·익절 규칙이 걸린 종목</sub>")
        # 손실 중인데 하한선(손절 규칙)이 없는 종목이 있으면 에이전트가 먼저 행동을 제안한다
        weak = sorted(((c, account(c)) for c, _, _ in rows if not has_rule(c)), key=lambda x: x[1]["pnl_pct"])
        weak = [x for x in weak if x[1]["pnl_pct"] <= -3]
        if not weak:
            lines += ["", "지금 바로 챙길 일은 없습니다. 무엇을 도와드릴까요?"]
            return {"replies": replies + ["\n".join(lines)]}
        code, acct = weak[0]
        name = market.name(code)
        lines += ["", f"> ⚠ **{josa(name, '은', '는')}** 평단가 대비 {acct['pnl_pct']:+.1f}% ({acct['pnl']:+,.0f}원)인데 "
                      "손절 규칙이 없습니다.  ", "> 더 떨어질 때 감정적으로 팔지 않도록 하한선을 미리 정해 둘까요?"]
        opts = [stop_rule_option(code, acct, f"🛡 {name} 손절 규칙 만들기"),
                {"value": "skip", "label": "괜찮아요", "reply": "알겠습니다. 규칙 없이 지켜보겠습니다."}]
        return {"replies": replies + ["\n".join(lines)], "proposal": {"options": opts}}

    # ---------- 잔고 ----------
    def portfolio(state):
        """잔고 노드: 보유 종목 표, 예수금·총자산, 등록된 규칙 목록."""
        cash = ledger.cash()
        rows, total = [], cash
        for code, h in ledger.holdings().items():
            p = market.price_at_now(code)["price"]
            total += h["qty"] * p
            rows.append((code, h, p))
        lines = [f"**보유 현황** ({market.now})", "", "| 종목 | 수량 | 평단가 | 현재가 | 평가액 | 수익률 | 비중 |",
                 "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for code, h, p in rows:
            v = h["qty"] * p
            lines.append(f"| {market.name(code)} | {h['qty']:,} | {h['avg_price']:,.0f} | {p:,} | {v:,} | "
                         f"{(p - h['avg_price']) / h['avg_price'] * 100:+.1f}% | {v / total:.1%} |")
        lines += ["", f"예수금 {cash:,}원 · 총자산 {total:,}원"]
        rules = ledger.rules(active_only=True)
        if rules:
            lines.append("등록된 규칙: " + ", ".join(
                f"#{r['rule_id']} {market.name(r['code'])} {r['threshold_pct']:+.1f}% → {r['sell_ratio']:.0%} 매도"
                for r in rules))
        return {"replies": ["\n".join(lines)]}

    def node_summary(name, out):
        """실행 기록(LangGraph 탭)의 결과 칸: 노드가 돌려준 값을 한 줄로 요약한다."""
        out = out or {}
        if out.get("stop"):
            return "중단 → END"
        if name == "parse":
            return "의도: " + INTENT_KO.get((out.get("intent") or {}).get("type"), "?")
        if name in ("approval",):
            return "선택: " + ("승인" if out.get("decision") == "approve" else "거절")
        if name == "propose":
            return "다음: " + {"quote": "주문서", "rule_preview": "규칙 미리보기"}.get(out.get("after"), "END")
        if name == "research_step":
            st = (out.get("steps") or [{}])[-1]
            return f"{st.get('tool', '-')} 실행" + (" · 조사 끝" if out.get("research_done") else "")
        if name == "preview" and out.get("order_id"):
            return f"주문서 #{out['order_id']}"
        if out.get("proposal"):
            return "선택지 제시"
        return "완료"

    def traced(name, fn):
        """LangGraph 노드 실행을 기록: 어떤 노드가 돌았고, interrupt로 멈췄는지, 무엇을 넘겼는지."""
        def run(state):
            try:
                out = fn(state)
            except GraphInterrupt:
                ledger.log_tool(market.now, f"node:{name}", {"하는 일": NODE_KO.get(name, name)},
                                "⏸ interrupt — 사용자 선택을 기다림", True)
                raise
            ledger.log_tool(market.now, f"node:{name}", {"하는 일": NODE_KO.get(name, name)},
                            node_summary(name, out), True)
            return out
        return run

    # ---------- 그래프 조립 ----------
    # 노드를 등록하고 간선(다음 노드)을 잇는다. 조건부 간선은 상태를 보고 다음 노드를 고른다.
    # 모든 노드는 traced로 감싸 실행할 때마다 실행 기록에 남긴다.
    g = StateGraph(State)
    for name, fn in [("parse", parse), ("clarify", clarify), ("quote", quote), ("risk", risk),
                     ("preview", preview), ("rule_preview", rule_preview), ("approval", approval),
                     ("execute", execute), ("reject", reject), ("research_step", research_step),
                     ("answer", answer), ("portfolio", portfolio), ("briefing", briefing),
                     ("propose", propose), ("smalltalk", smalltalk), ("estimate", estimate)]:
        g.add_node(name, traced(name, fn))
    # 시작은 항상 parse (감시 트리거는 parse가 아무것도 하지 않고 넘김)
    g.add_edge(START, "parse")
    g.add_conditional_edges("parse", route_intent,
                            ["quote", "rule_preview", "research_step", "portfolio", "clarify", "briefing",
                             "smalltalk", "estimate"])
    # 주문: quote → risk → preview → approval. 중간에 stop이면 END
    g.add_conditional_edges("quote", lambda st: END if st.get("stop") else "risk", ["risk", END])
    g.add_conditional_edges("risk", lambda st: END if st.get("stop") else "preview", ["preview", END])
    g.add_conditional_edges("preview", lambda st: END if st.get("stop") else "approval", ["approval", END])
    g.add_conditional_edges("rule_preview", lambda st: END if st.get("stop") else "approval", ["approval", END])
    # 승인이면 execute, 거절이면 reject
    g.add_conditional_edges("approval", lambda st: "execute" if st["decision"] == "approve" else "reject",
                            ["execute", "reject"])
    # 원인 조사 루프: research_done이 될 때까지 research_step을 반복
    g.add_conditional_edges("research_step", lambda st: "answer" if st["research_done"] else "research_step",
                            ["research_step", "answer"])
    # 보고서·브리핑에 선택지가 있으면 propose(interrupt)로, 고른 뒤에는 주문서·규칙 미리보기·END
    for n in ("answer", "briefing"):
        g.add_conditional_edges(n, lambda st: "propose" if st.get("proposal") else END, ["propose", END])
    g.add_conditional_edges("propose", lambda st: st["after"], ["quote", "rule_preview", END])
    for n in ("execute", "reject", "portfolio", "clarify", "smalltalk", "estimate"):
        g.add_edge(n, END)
    return g.compile(checkpointer=InMemorySaver())
