"""LangGraph 에이전트.

요청 해석 → (주문) 시세·수량 → 위험 점검 → 주문서 → 승인 대기(interrupt) → 모의 체결 / 거절 기록
          → (규칙) 규칙 미리보기 → 승인 대기 → 등록
          → (조사) 도구 선택 반복 → 근거 요약 또는 원인 미확인 안내
                 └ 감시가 찾은 급등락이면 → 보고서 → 다음 행동 선택(interrupt) → 매도 주문서 / 규칙 / 보유
          → (브리핑) 계좌·시장 요약 → 손실 중인데 규칙 없는 종목이 있으면 행동 선택(interrupt)
          → (잔고) 보유 현황
          → (일상 대화) 인사·감사는 정해진 답, 잡담은 LLM이 짧게 답하고 할 수 있는 일로 안내
"""
import operator
import time
from typing import Annotated, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from .data import josa
from .parser import parse_intent
from .tools import RESEARCH_TOOL_SPECS, ToolError

INTRO = ("안녕하세요, **충동매매를 막는 모의 매매 비서**입니다.\n"
         "실제 계좌와 연결되지 않은 **가상 장부**에서만 거래하고, 매수·매도를 추천하지 않습니다. "
         "주문 전에 위험을 점검하고, 버튼으로 승인을 받은 뒤에만 체결합니다.\n\n"
         "**이런 걸 도와드려요**\n"
         "- 🧾 **주문서**: \"삼성전자 50만원어치 사줘\" → 수량 계산, 위험 점검(비중·투자경고·위험 공시), 승인 후 모의 체결\n"
         "- 🛡 **손절·익절 규칙**: \"카카오 -5%면 절반 팔아줘\" → 조건이 되면 매도 주문서를 보여 드리고 다시 승인을 받아요\n"
         "- 🔎 **원인 조사**: \"가상테마주 왜 올랐어?\" → 공시(RAG)와 뉴스를 찾아 근거와 함께 요약\n"
         "- 📋 **잔고·브리핑**: \"내 잔고 보여줘\", \"시장 브리핑해줘\"\n"
         "- 🚨 **실시간 감시**: [실시간 감시 시작]을 누르면 초단위 시세를 지켜보다가 급등·급락이 나오면 "
         "보고서를 쓰고 다음 행동을 여쭤봐요")

APPROVE_OPTIONS = [{"value": "approve", "label": "✅ 승인"}, {"value": "reject", "label": "❌ 거절"}]
RULE_OPTIONS = [{"value": "approve", "label": "✅ 규칙 등록"}, {"value": "reject", "label": "❌ 등록 안 함"}]
BAD_WORDS = ("하락", "약세", "우려", "부담", "급락", "유상증자", "전환사채", "소송", "경고", "적자")

SMALLTALK_SYSTEM = ("너는 모의 주식 매매 비서 챗봇이다. 사용자의 일상적인 말에 친근하고 자연스럽게 한국어 1~2문장으로 "
                    "짧게 답한다. 사용자의 말투에 맞춰 반말이나 존댓말을 쓴다. 실제 사람이라거나 실제로 무언가를 "
                    "했다고 말하지 않는다. 종목 추천이나 매수·매도 권유는 하지 않는다.")
SMALLTALK_FIXED = {
    "greet": "안녕하세요! 😊 모의 매매 비서예요. 무엇을 도와드릴까요?",
    "thanks": "도움이 되었다니 기뻐요! 😊 더 필요한 게 있으면 편하게 말씀해 주세요.",
}
SMALLTALK_HINT = "주식 이야기도 언제든 해 주세요. 예: \"시장 브리핑해줘\", \"내 잔고 보여줘\", \"뭐 할 수 있어?\""

HELP = ("요청을 이해하지 못했습니다. 이렇게 말해 보세요.\n"
        "- 삼성전자 50만원어치 사줘\n- 카카오 -5%면 절반 팔아줘\n- 가상테마주 왜 올랐어?\n- 내 잔고 보여줘")


class State(TypedDict, total=False):
    text: str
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
    market, ledger, s = tools.market, tools.ledger, tools.market.settings
    disclaimer = s["disclaimer"]

    def stop(msg):
        return {"stop": True, "replies": [msg]}

    def ask_stock(it):
        if it.get("ambiguous"):
            return stop("여러 종목이 함께 언급되었습니다. 한 번에 한 종목만 말해 주세요.")
        return stop("어떤 종목인지 정확한 이름으로 알려 주세요. 종목을 추측해서 주문하지 않습니다.")

    # ---------- 요청 해석 ----------
    def parse(state):
        if state.get("intent"):  # 감시 트리거처럼 해석이 이미 정해진 경우
            return {}
        return {"intent": parse_intent(state["text"], market, llm)}

    def route_intent(state):
        return {"order": "quote", "rule": "rule_preview", "research": "research_step",
                "portfolio": "portfolio", "briefing": "briefing",
                "smalltalk": "smalltalk"}.get(state["intent"]["type"], "clarify")

    def clarify(state):
        it = state["intent"]
        if it.get("intro"):
            return {"replies": [INTRO]}
        return {"replies": [it.get("question") or HELP]}

    # ---------- 일상 대화 ----------
    def smalltalk(state):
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
        try:
            r = tools.risk_check(code=state["code"], side=state["side"], qty=state["qty"], price=state["price"])
        except ToolError as e:
            return stop(f"주문서를 만들지 않았습니다: {e}")
        return {"warnings": r["warnings"], "evidence": r["evidence"]}

    def preview(state):
        it = state["intent"]
        code, side, qty, price, q = state["code"], state["side"], state["qty"], state["price"], state["quote"]
        try:
            res = tools.preview_order(code=code, side=side, qty=qty, price=price, warnings=state["warnings"],
                                      evidence=state["evidence"], source=it.get("source", "USER"),
                                      rule_id=it.get("rule_id"))
        except ToolError as e:
            return stop(f"주문서를 만들지 못했습니다: {e}")
        lines = [f"**주문서 (모의) #{res['order_id']}**"]
        if it.get("reason"):
            lines.append(f"- 사유: {it['reason']}")
        cost = f"수수료 {res['fee']:,}원" + (f", 거래세 {res['tax']:,}원" if res["tax"] else "")
        lines += [f"- 종목: {market.name(code)} ({code})",
                  f"- 구분: {'매수' if side == 'BUY' else '매도'}",
                  f"- 수량·가격: {qty:,}주 × {price:,}원 = **{res['amount']:,}원**",
                  f"- 예상 비용: {cost}",
                  f"- 기준 시세: {q['as_of']} (전일 대비 {q['change_rate']:+.2f}%)"]
        if state["warnings"]:
            lines.append(f"- 위험 점검: ⚠ 경고 {len(state['warnings'])}건")
            lines += [f"  - ⚠ {w}" for w in state["warnings"]]
        else:
            lines.append("- 위험 점검: 이상 없음")
        if state["evidence"]:
            lines.append("- 근거 공시:")
            lines += [f"  - [{e['title']}]({e['url']}) ({e['rcept_dt']})" for e in state["evidence"]]
        lines += ["", "아래 **✅ 승인** 버튼을 누르면 가상 장부에 모의 체결되고, **❌ 거절** 버튼을 누르면 아무 주문도 실행하지 않습니다.",
                  f"_{disclaimer}_"]
        return {"order_id": res["order_id"], "replies": ["\n".join(lines)]}

    # ---------- 규칙 ----------
    def rule_preview(state):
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
        lines = [f"**{label} 규칙 미리보기**",
                 f"- 종목: {market.name(code)} ({code})",
                 f"- 조건: 평단가 {base:,.0f}원 대비 {th:+.1f}% "
                 f"({trigger:,.0f}원 {'이하' if th < 0 else '이상'})",
                 f"- 실행: 보유 {held['qty']:,}주 중 {ratio:.0%}({sell_qty:,}주) 매도 주문서를 만들어 승인을 요청"]
        try:
            q = tools.get_quote(code=code)
            lines.append(f"- 지금: {q['price']:,}원 (평단가 대비 {(q['price'] - base) / base * 100:+.1f}%)")
        except ToolError:
            lines.append("- 지금: 시세를 확인하지 못했습니다.")
        lines += ["", "아래 **✅ 규칙 등록** 버튼을 누르면 규칙을 저장합니다. 조건이 충족돼도 바로 팔지 않고, 매도 주문서를 다시 보여 드립니다.",
                  f"_{disclaimer}_"]
        rule = {"code": code, "rule_type": rule_type, "threshold_pct": th, "base_price": base, "sell_ratio": ratio}
        return {"rule": rule, "replies": ["\n".join(lines)]}

    # ---------- 승인 ----------
    def approval(state):
        kind = "rule" if state["intent"]["type"] == "rule" else "order"
        decision = interrupt({"kind": kind, "order_id": state.get("order_id"),
                              "options": RULE_OPTIONS if kind == "rule" else APPROVE_OPTIONS})
        return {"decision": "approve" if decision == "approve" else "reject"}

    def execute(state):
        it = state["intent"]
        if it["type"] == "rule":
            r = tools.register_rule(**state["rule"])
            return {"replies": [f"규칙을 등록했습니다 (#{r['rule_id']}). 실시간 감시나 [다음 시각 ▶]으로 시세가 움직이면 조건을 확인합니다."]}
        oid = state["order_id"]
        try:
            f = tools.place_order(order_id=oid, reason=it.get("reason") or state.get("text", ""),
                                  evidence=state.get("evidence", []))
        except ToolError as e:
            return {"replies": [f"체결하지 못했습니다 (주문서 #{oid}): {e} 실패로 기록했습니다."]}
        held = ledger.holdings().get(f["code"], {"qty": 0})["qty"]
        cost = f"수수료 {f['fee']:,}원" + (f", 거래세 {f['tax']:,}원" if f["tax"] else "")
        return {"replies": [
            f"✅ 모의 체결 완료 (주문서 #{oid}): {market.name(f['code'])} {f['qty']:,}주 "
            f"{'매수' if f['side'] == 'BUY' else '매도'}, {f['price']:,}원, {cost}\n"
            f"- 보유 {held:,}주 · 예수금 {f['cash_after']:,}원"]}

    def reject(state):
        if state["intent"]["type"] == "rule":
            return {"replies": ["규칙을 등록하지 않았습니다."]}
        ledger.reject_order(state["order_id"], market.now)
        return {"replies": [f"거절했습니다 (주문서 #{state['order_id']}). 아무 주문도 실행하지 않았고 거절 기록만 남겼습니다."]}

    # ---------- 원인 조사 루프 ----------
    def plan_for(it):
        code, question = it.get("code"), it.get("question") or ""
        days = s["risk"]["disclosure_lookback_days"]
        if code:
            return [("get_quote", {"code": code}),
                    ("search_disclosure", {"code": code, "query": question, "days": days}),
                    ("get_news", {"code": code})]
        return [("search_disclosure", {"query": question, "days": days})]

    def llm_choose(it, steps, plan):
        name = market.name(it["code"]) if it.get("code") else "(지정 안 됨)"
        done = "\n".join(f"- {st['tool']}: {str(st['result'])[:300]}" for st in steps) or "(아직 없음)"
        msgs = [{"role": "system", "content": "너는 주가 변동 원인을 조사한다. 도구를 한 번에 하나만 호출한다. "
                                              "공시와 뉴스를 확인해 근거가 충분하면 finish를 호출한다."},
                {"role": "user", "content": f"질문: {it.get('question')}\n종목: {name} {it.get('code') or ''}\n"
                                            f"지금까지 결과:\n{done}"}]
        out = llm.chat(msgs, tools=RESEARCH_TOOL_SPECS, max_tokens=96)
        if not out["tool_calls"]:
            return None
        call = out["tool_calls"][0]
        if call["name"] == "finish":
            return "finish"
        for name_, args in plan:  # 계획에 있는 도구만 허용, 종목코드는 계획 값으로 고정
            if name_ == call["name"]:
                if name_ == "search_disclosure" and call["arguments"].get("query"):
                    args = {**args, "query": str(call["arguments"]["query"])}
                return (name_, args)
        return None

    def research_step(state):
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
            lines = [f"**🚨 {title} {alert['word']} 보고서** ({market.now})", f"- 감지: {alert['detail']}"]
        else:
            lines = [f"**{title} 조사 결과** ({market.now})"]
        if q:
            lines.append(f"- 현재가 {q['price']:,}원, 전일 대비 {q['change_rate']:+.2f}%")
        acct = account(it["code"]) if alert else None
        if acct:
            lines.append(f"- 내 계좌: {acct['qty']:,}주 보유, 평단가 {acct['avg']:,.0f}원, 평가손익 "
                         f"{acct['pnl']:+,.0f}원 ({acct['pnl_pct']:+.1f}%), 비중 {acct['weight']:.1%}")
        elif alert:
            lines.append("- 내 계좌: 보유하지 않은 관심 종목입니다.")
        if not discl and not news:
            lines += ["", f"최근 {s['risk']['disclosure_lookback_days']}일 공시와 뉴스에서 원인을 확인하지 못했습니다. "
                          + ("원인을 추측하지 않습니다." if alert else "추측하지 않으며, 근거가 없어 행동 제안도 하지 않습니다.")]
        else:
            summary = None
            if llm is not None:
                ev = "\n".join([f"[공시 {d['rcept_dt']}] {d['title']}: {d['body'][:300]}" for d in discl] +
                               [f"[뉴스 {n['published_at']}] {n['title']}: {n['summary']}" for n in news])
                try:
                    summary = llm.chat([
                        {"role": "system", "content": "너는 주식 정보 안내 도우미다. 아래 근거만 사용해 한국어 2~3문장으로 "
                                                      "요약한다. 근거에 없는 내용은 쓰지 않고, 매수·매도를 권유하지 않는다."},
                        {"role": "user", "content": f"질문: {it.get('question')}\n근거:\n{ev}"}],
                        max_tokens=200)["content"].strip()
                except Exception as e:
                    print(f"[LLM] 요약 실패: {e}")
            lines += ["", summary or "확인된 근거는 아래와 같습니다.", "", "**근거**"]
            lines += [f"- 공시 {d['rcept_dt']} [{d['title']}]({d['url']})" for d in discl]
            lines += [f"- 뉴스 {n['published_at']} [{n['title']}]({n['link']}) · {n['source']}" for n in news]
        lines += ["", "조사에 쓴 도구: " + (" → ".join(st["tool"] for st in steps) or "없음"), f"_{disclaimer}_"]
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
        return any(r["code"] == code for r in ledger.rules(active_only=True))

    def stop_rule_option(code, acct, label):
        th = -5.0 if acct["pnl_pct"] > -4 else float(int(acct["pnl_pct"]) - 3)  # 지금 가격보다 아래에 하한선
        trigger = acct["avg"] * (1 + th / 100)
        return {"value": "rule", "label": f"{label} ({trigger:,.0f}원 이하면 절반 매도)",
                "intent": {"type": "rule", "code": code, "rule_type": "STOP_LOSS", "threshold_pct": th,
                           "sell_ratio": 0.5}}

    def sell_option(code, qty, label, why):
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
        lines = [f"**다음 행동을 골라 주세요** ({name}, 보유하지 않음)", f"- 에이전트 의견: {view}",
                 "- 매수를 골라도 바로 체결되지 않습니다. 주문서를 확인하고 한 번 더 승인해야 해요.",
                 f"_{disclaimer}_"]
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
        lines = [f"**다음 행동을 골라 주세요** ({name})", f"- 에이전트 의견: {view}",
                 "- 어느 것을 골라도 바로 체결되지 않습니다. 매도는 주문서를 한 번 더 승인해야 해요.",
                 f"_{disclaimer}_"]
        return {"text": "\n".join(lines), "options": [o for _, o in opts]}

    def propose(state):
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
        replies = [INTRO] if state["intent"].get("intro") else []
        holdings = ledger.holdings()
        watchlist = s["watch"].get("watchlist", [])
        cash = ledger.cash()
        rows, total, cost = [], cash, 0
        for code, h in holdings.items():
            q = market.price_at_now(code)
            total += h["qty"] * q["price"]
            cost += h["qty"] * h["avg_price"]
            rows.append((code, h, q))
        lines = [f"**📋 {market.now} 브리핑**",
                 f"- 총자산 {total:,}원 (예수금 {cash:,}원), 평가손익 {total - cash - cost:+,.0f}원"]
        for code, h, q in rows:
            pnl = (q["price"] - h["avg_price"]) / h["avg_price"] * 100
            rule = " · 🛡 규칙 있음" if has_rule(code) else ""
            lines.append(f"- {market.name(code)}: {q['price']:,}원 (오늘 {q['change_rate']:+.2f}%), "
                         f"평단 대비 {pnl:+.1f}%, 비중 {h['qty'] * q['price'] / total:.1%}{rule}")
        th = s["watch"]["surge_threshold_pct"]
        for code in watchlist:
            q = market.price_at_now(code)
            if q and code not in holdings:
                big = f" · ±{th:.0f}% 넘는 큰 변동" if abs(q["change_rate"]) >= th else ""
                warn = " · ⚠ 투자경고 종목" if market.stocks[code]["invest_warning"] == "Y" else ""
                lines.append(f"- 관심 종목 {market.name(code)}: {q['price']:,}원 (오늘 {q['change_rate']:+.2f}%){big}{warn}")
        mine = set(holdings) | set(watchlist)
        news = [n for n in market.news if n["published_at"][:10] == market.today and n["published_at"] <= market.now
                and set(n["stock_codes"].split("|")) & mine]
        if news:
            lines.append("- 오늘 관련 뉴스: " + " / ".join(f"[{n['title']}]({n['link']})" for n in news[-3:]))
        # 손실 중인데 하한선(손절 규칙)이 없는 종목이 있으면 에이전트가 먼저 행동을 제안한다
        weak = sorted(((c, account(c)) for c, _, _ in rows if not has_rule(c)), key=lambda x: x[1]["pnl_pct"])
        weak = [x for x in weak if x[1]["pnl_pct"] <= -3]
        if not weak:
            lines += ["", "지금 바로 챙길 일은 없습니다. 무엇을 도와드릴까요?"]
            return {"replies": replies + ["\n".join(lines)]}
        code, acct = weak[0]
        name = market.name(code)
        lines += ["", f"⚠ **{josa(name, '은', '는')}** 평단가 대비 {acct['pnl_pct']:+.1f}% ({acct['pnl']:+,.0f}원)인데 "
                      "손절 규칙이 없습니다. 더 떨어질 때 감정적으로 팔지 않도록 하한선을 미리 정해 둘까요?"]
        opts = [stop_rule_option(code, acct, f"🛡 {name} 손절 규칙 만들기"),
                {"value": "skip", "label": "괜찮아요", "reply": "알겠습니다. 규칙 없이 지켜보겠습니다."}]
        return {"replies": replies + ["\n".join(lines)], "proposal": {"options": opts}}

    # ---------- 잔고 ----------
    def portfolio(state):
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

    g = StateGraph(State)
    for name, fn in [("parse", parse), ("clarify", clarify), ("quote", quote), ("risk", risk),
                     ("preview", preview), ("rule_preview", rule_preview), ("approval", approval),
                     ("execute", execute), ("reject", reject), ("research_step", research_step),
                     ("answer", answer), ("portfolio", portfolio), ("briefing", briefing),
                     ("propose", propose), ("smalltalk", smalltalk)]:
        g.add_node(name, fn)
    g.add_edge(START, "parse")
    g.add_conditional_edges("parse", route_intent,
                            ["quote", "rule_preview", "research_step", "portfolio", "clarify", "briefing",
                             "smalltalk"])
    g.add_conditional_edges("quote", lambda st: END if st.get("stop") else "risk", ["risk", END])
    g.add_conditional_edges("risk", lambda st: END if st.get("stop") else "preview", ["preview", END])
    g.add_conditional_edges("preview", lambda st: END if st.get("stop") else "approval", ["approval", END])
    g.add_conditional_edges("rule_preview", lambda st: END if st.get("stop") else "approval", ["approval", END])
    g.add_conditional_edges("approval", lambda st: "execute" if st["decision"] == "approve" else "reject",
                            ["execute", "reject"])
    g.add_conditional_edges("research_step", lambda st: "answer" if st["research_done"] else "research_step",
                            ["research_step", "answer"])
    for n in ("answer", "briefing"):
        g.add_conditional_edges(n, lambda st: "propose" if st.get("proposal") else END, ["propose", END])
    g.add_conditional_edges("propose", lambda st: st["after"], ["quote", "rule_preview", END])
    for n in ("execute", "reject", "portfolio", "clarify", "smalltalk"):
        g.add_edge(n, END)
    return g.compile(checkpointer=InMemorySaver())
