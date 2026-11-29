"""LangGraph 에이전트.

요청 해석 → (주문) 시세·수량 → 위험 점검 → 주문서 → 승인 대기(interrupt) → 모의 체결 / 거절 기록
          → (규칙) 규칙 미리보기 → 승인 대기 → 등록
          → (조사) 도구 선택 반복 → 근거 요약 또는 원인 미확인 안내
          → (잔고) 보유 현황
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
                "portfolio": "portfolio"}.get(state["intent"]["type"], "clarify")

    def clarify(state):
        return {"replies": [state["intent"].get("question") or HELP]}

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
        lines += ["", "[승인]하면 가상 장부에 모의 체결되고, [거절]하면 아무 주문도 실행하지 않습니다.",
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
        lines += ["", "[승인]하면 규칙을 등록합니다. 조건이 충족돼도 바로 팔지 않고, 매도 주문서를 다시 보여 드립니다.",
                  f"_{disclaimer}_"]
        rule = {"code": code, "rule_type": rule_type, "threshold_pct": th, "base_price": base, "sell_ratio": ratio}
        return {"rule": rule, "replies": ["\n".join(lines)]}

    # ---------- 승인 ----------
    def approval(state):
        kind = "rule" if state["intent"]["type"] == "rule" else "order"
        decision = interrupt({"kind": kind, "order_id": state.get("order_id")})
        return {"decision": "approve" if decision == "approve" else "reject"}

    def execute(state):
        it = state["intent"]
        if it["type"] == "rule":
            r = tools.register_rule(**state["rule"])
            return {"replies": [f"규칙을 등록했습니다 (#{r['rule_id']}). [다음 시각 ▶]으로 시세를 진행하면 조건을 확인합니다."]}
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
        if llm is not None and remaining:
            try:
                c = llm_choose(it, steps, plan)
            except Exception as e:
                print(f"[LLM] 도구 선택 실패, 순서대로 진행: {e}")
                c = None
            looked = called & {"search_disclosure", "get_news"}
            if c == "finish" and looked:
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
                or time.time() - t0 > s["research"]["timeout_seconds"]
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
        lines = [f"**{title} 조사 결과** ({market.now})"]
        if q:
            lines.append(f"- 현재가 {q['price']:,}원, 전일 대비 {q['change_rate']:+.2f}%")
        if not discl and not news:
            lines += ["", f"최근 {s['risk']['disclosure_lookback_days']}일 공시와 뉴스에서 원인을 확인하지 못했습니다. "
                          "추측하지 않으며, 근거가 없어 행동 제안도 하지 않습니다."]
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
        return {"replies": ["\n".join(lines)]}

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
                     ("answer", answer), ("portfolio", portfolio)]:
        g.add_node(name, fn)
    g.add_edge(START, "parse")
    g.add_conditional_edges("parse", route_intent,
                            ["quote", "rule_preview", "research_step", "portfolio", "clarify"])
    g.add_conditional_edges("quote", lambda st: END if st.get("stop") else "risk", ["risk", END])
    g.add_conditional_edges("risk", lambda st: END if st.get("stop") else "preview", ["preview", END])
    g.add_conditional_edges("preview", lambda st: END if st.get("stop") else "approval", ["approval", END])
    g.add_conditional_edges("rule_preview", lambda st: END if st.get("stop") else "approval", ["approval", END])
    g.add_conditional_edges("approval", lambda st: "execute" if st["decision"] == "approve" else "reject",
                            ["execute", "reject"])
    g.add_conditional_edges("research_step", lambda st: "answer" if st["research_done"] else "research_step",
                            ["research_step", "answer"])
    for n in ("execute", "reject", "answer", "portfolio", "clarify"):
        g.add_edge(n, END)
    return g.compile(checkpointer=InMemorySaver())
