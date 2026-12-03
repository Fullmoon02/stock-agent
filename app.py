"""충동매매를 막는 모의 매매 비서 — Gradio 화면.

실행: python app.py   (Colab에서는 공유 링크가 자동으로 열림)
모든 주문은 가상 장부(SQLite)에서만 체결되며 실계좌와 연결하지 않는다.

- 승인·거절, 다음 행동 선택은 채팅 메시지 안의 버튼(ChatMessage options)으로 받는다.
- [실시간 감시 시작]을 누르면 gr.Timer가 1초마다 시세를 몇 초씩 진행하며 급등·급락을 감시한다.
- 채팅의 공시·뉴스 링크는 /dummy/... 의 한국어 더미 기사 페이지로 연결된다 (FastAPI 경로).
"""
import html
import inspect
import json
import os

import gradio as gr
import pandas as pd
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse

from agent.session import Session

S = Session()

EXAMPLES = ["내 보유 종목에 무슨 일이 있었어?", "50만 원이면 몇 주 살 수 있어?"]


def _holdings_df():
    rows = []
    for code, h in S.ledger.holdings().items():
        p = S.market.price_at_now(code)["price"]
        rows.append([S.market.name(code), h["qty"], round(h["avg_price"]), p, h["qty"] * p,
                     f"{(p - h['avg_price']) / h['avg_price'] * 100:+.1f}%"])
    rows.append(["예수금", "", "", "", S.ledger.cash(), ""])
    return pd.DataFrame(rows, columns=["종목", "수량", "평단가", "현재가", "평가액", "수익률"])


_LAST = {}  # 종목별 직전 화면 갱신 때 가격 (바로 전 대비 변화 표시용)


def _market_df():
    """전체 종목 시세판: 모의 시각의 가격·전일 대비·직전 갱신 대비. 상승 빨강, 하락 파랑."""
    held = set(S.ledger.holdings())
    watch = set(S.market.settings["watch"].get("watchlist", []))
    rows, moves = [], []
    for code in sorted(S.market.stocks):
        q = S.market.price_at_now(code)
        if not q:
            continue
        prev = _LAST.get(code)
        step = q["price"] - prev if prev else 0
        _LAST[code] = q["price"]
        tag = "보유" if code in held else ("관심" if code in watch else "")
        arrow = "▲" if step > 0 else ("▼" if step < 0 else "")
        rows.append([q["name"], tag, q["price"], q["price"] - q["prev_close"], f"{q['change_rate']:+.2f}%",
                     f"{arrow} {abs(step):,}" if step else "-"])
        moves.append((q["change_rate"], step))
    df = pd.DataFrame(rows, columns=["종목", "구분", "현재가", "전일비", "등락률", "직전비"])

    def color(row):
        rate, step = moves[row.name]
        base = "color:#d62828" if rate > 0 else ("color:#1d4ed8" if rate < 0 else "")
        flash = ("background-color:#ffe3e3" if step > 0 else "background-color:#dbe7ff") if step else ""
        return [";".join(x for x in (base, flash if col in ("현재가", "직전비") else "") if x)
                if col != "종목" and col != "구분" else "" for col in row.index]

    return df.style.apply(color, axis=1).format({"현재가": "{:,}", "전일비": "{:+,}"})


def _orders_df():
    status = {"PENDING": "승인 대기", "APPROVED": "승인", "REJECTED": "거절", "FILLED": "체결", "FAILED": "실패"}
    rows = [[o["order_id"], S.market.name(o["code"]), "매수" if o["side"] == "BUY" else "매도", o["qty"],
             o["price"], status[o["status"]], len(json.loads(o["warnings"]))] for o in S.ledger.orders()]
    return pd.DataFrame(rows, columns=["#", "종목", "구분", "수량", "가격", "상태", "경고"])


def _result(name, raw):
    """도구 결과를 한 줄로 (어떤 값이 나왔고 무엇이 만들어졌는지)."""
    r = json.loads(raw) if raw else None
    if isinstance(r, str):
        return r
    if name == "get_quote":
        return f"{r['price']:,}원 ({r['change_rate']:+.2f}%)"
    if name == "calc_quantity":
        return f"{r['qty']}주 (남는 돈 {r['remainder']:,}원)"
    if name == "preview_order":
        return f"주문서 #{r['order_id']} 생성 ({r['amount']:,}원)"
    if name == "place_order":
        return f"모의 체결 {r['qty']}주 × {r['price']:,}원"
    if name == "register_rule":
        return f"규칙 #{r['rule_id']} 등록"
    if name == "risk_check":
        return f"경고 {len(r['warnings'])}건"
    if name in ("search_disclosure", "get_news"):
        return f"{len(r)}건" + (": " + " / ".join(x["title"][:20] for x in r) if r else "")
    return "✓"


def _log_split(n=30):
    """실행 기록을 세 갈래로: LangGraph 노드 / 함수 호출(LLM이 고른 도구·실행된 도구) / RAG 공시 검색."""
    graph, fc, rag = [], [], []
    for c in S.ledger.tool_calls(400):
        name = c["tool_name"]
        if name.startswith("node:"):
            graph.append(c)
        elif name == "search_disclosure":
            rag.append(c)
        else:
            fc.append(c)
    return graph[:n], fc[:n], rag[:n]


def _graph_df(rows):
    out = []
    for c in rows:
        what = json.loads(c["args"]).get("하는 일", "")
        out.append([c["called_at"][11:], c["tool_name"][5:], what, json.loads(c["result"])])
    return pd.DataFrame(out, columns=["시각", "노드", "하는 일", "결과"])


def _fc_df(rows):
    out = []
    for c in rows:
        name = c["tool_name"]
        if "LLM" in name:
            who = "🧠 LLM"
        elif "규칙 기반" in name:
            who = "📏 규칙"
        elif name == "결과":
            who = "📋 결과"
        else:
            who = "⚙ 실행"
        res = _result(name, c["result"]) if c["ok"] else "✗ " + (c["error"] or "")
        out.append([c["called_at"][11:], who, name, c["args"][:120], res])
    return pd.DataFrame(out, columns=["시각", "구분", "함수", "인자", "결과"])


def _rag_df(rows):
    out = []
    for c in rows:
        a = json.loads(c["args"])
        scope = " · ".join(x for x in [
            S.market.name(a["code"]) if a.get("code") else "전체 종목",
            f"최근 {a['days']}일" if a.get("days") else "",
            "발표 시각 ≤ 모의 시각"] if x)
        if not c["ok"]:
            hits = "✗ " + (c["error"] or "")
        else:
            r = json.loads(c["result"]) or []
            hits = " / ".join(f"{h['title'][:24]} ({h.get('published_at', '')[5:]}, 유사도 {h['score']})"
                              if h.get("score") is not None else h["title"][:24] for h in r) or "검색 결과 없음"
        out.append([c["called_at"][11:], a.get("query") or "(검색어 없음)", scope, hits])
    return pd.DataFrame(out, columns=["시각", "검색어", "검색 범위", "찾은 공시 (유사도 순)"])


HEADER_CSS = """
<style>
.hd{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap;margin:4px 0 2px}
.hd h1{font-size:24px;margin:0;font-weight:700}
.hd .sub{opacity:.65;font-size:13px;margin-top:4px}
.mock{border:1px solid rgba(245,158,11,.55);color:#f59e0b;border-radius:999px;padding:3px 12px;font-size:12px;font-weight:600}
.bar{display:flex;gap:10px;flex-wrap:wrap;margin:6px 0 2px}
.card{border:1px solid rgba(128,128,128,.28);border-radius:10px;padding:8px 14px;min-width:120px}
.card .k{font-size:11px;opacity:.6;margin-bottom:2px}
.card .v{font-size:16px;font-weight:700;font-variant-numeric:tabular-nums}
.card .s{font-size:12px;opacity:.7;font-weight:400}
</style>"""


def _header():
    return (HEADER_CSS +
            '<div class="hd"><div><h1>충동매매를 막는 모의 매매 비서</h1>'
            '<div class="sub">모든 주문은 가상 장부에서만 체결됩니다 · 매수·매도를 추천하지 않으며, '
            '투자 판단과 책임은 본인에게 있습니다</div></div>'
            '<span class="mock">🧪 모의 투자 · 실계좌 미연결</span></div>')


def _info(live=False):
    """상단 상태 바: 모의 시각 · 상태 · 내 자산 · 사용 중인 자료와 모델."""
    date, _, time_ = S.market.now.partition(" ")
    if S.pending:
        state = '<span style="color:#f59e0b">⏳ 선택 대기 중</span>'
        sub = "감시 일시정지" if live else "아래 버튼으로 골라 주세요"
    elif live:
        state, sub = '<span style="color:#ef4444">● 실시간 감시 중</span>', f"남은 시나리오 {S.market.live_left}초"
    else:
        state, sub = '<span>⏸ 대기</span>', "실시간 감시 또는 다음 시각 ▶"
    stock = sum(h["qty"] * S.market.price_at_now(c)["price"] for c, h in S.ledger.holdings().items())
    cost = sum(h["qty"] * h["avg_price"] for h in S.ledger.holdings().values())
    pnl = stock - cost
    color = "#ef4444" if pnl > 0 else ("#3b82f6" if pnl < 0 else "inherit")
    llm = S.llm.model if S.llm else "없음 (규칙 기반)"

    def card(k, v, s=""):
        return f'<div class="card"><div class="k">{k}</div><div class="v">{v}</div><div class="s">{s}</div></div>'

    return ('<div class="bar">'
            + card("🕒 모의 시각", time_, date)
            + card("상태", state, sub)
            + card("총자산", f"{stock + S.ledger.cash():,.0f}원",
                   f'평가손익 <span style="color:{color};font-weight:600">{pnl:+,.0f}원</span> · 예수금 {S.ledger.cash():,.0f}원')
            + card("🧪 모의 자료", "더미 데이터", "시세·공시·뉴스 CSV·JSON · 장부 SQLite")
            + card("모델", llm, f"RAG: {S.rag.backend}")
            + "</div>")


def _tables():
    g, f, r = _log_split()
    return _market_df(), _holdings_df(), _orders_df(), _graph_df(g), _fc_df(f), _rag_df(r)


def _chat(history, replies):
    """답장을 붙이고, 기다리는 선택이 있으면 마지막 메시지에 버튼을 단다 (이전 버튼은 지운다)."""
    history = [{k: v for k, v in m.items() if k != "options"} for m in (history or [])]
    history += [{"role": "assistant", "content": r} for r in replies]
    opts = S.options()
    if opts:
        if not history or history[-1]["role"] != "assistant":
            history.append({"role": "assistant", "content": "아래에서 골라 주세요."})
        history[-1]["options"] = [{"value": o["value"], "label": o["label"]} for o in opts]
    return history


def on_send(text, history, live):
    history = list(history or [])
    if text and text.strip():
        history.append({"role": "user", "content": text})
        history = _chat(history, S.send(text))
    return ("", history, _info(live), *_tables())


def on_option(history, live, evt: gr.SelectData):
    value = evt.value
    label = next((o["label"] for o in S.options() if o["value"] == value), str(value))
    history = list(history or []) + [{"role": "user", "content": label}]
    return (_chat(history, S.decide(value)), _info(live), *_tables())


def on_tick(history, live):
    return (_chat(history, S.tick()), _info(live), *_tables())


def on_reset():
    S.reset()
    _LAST.clear()
    return (_chat([], S.greet()), _info(False), *_tables(), False, gr.Timer(active=False),
            gr.Button("🚨 실시간 감시 시작", variant="secondary"))


def on_load():
    # 페이지를 새로 열면 시연을 처음부터 (시계·장부·감시 기록 초기화)
    S.reset()
    _LAST.clear()
    return (_chat([], S.greet()), _info(False), *_tables())


def on_live_toggle(history, live):
    live = not live
    notes = []
    if live and S.market.live_left == 0:
        live = False
        notes.append("⏹ 실시간 감시 시나리오가 이미 끝났습니다. [초기화]를 누르면 처음부터 다시 볼 수 있습니다.")
    elif live and S.pending:
        notes.append("⏳ 위에서 기다리는 선택을 먼저 골라 주세요. 고르는 순간 실시간 감시가 이어집니다.")
    label = "⏸ 실시간 감시 멈춤" if live else "🚨 실시간 감시 시작"
    chat_out = _chat(history, notes) if notes else gr.skip()
    return (live, gr.Timer(active=live), gr.Button(label, variant="primary" if live else "secondary"),
            _info(live), chat_out)


def on_live_step(history, live):
    if not live:
        return (gr.skip(),) * 11
    out = S.live_step()
    if out is None:  # 초단위 시나리오 끝
        msg = (f"⏹ 실시간 감시 시나리오가 끝났습니다 ({S.market.now}). "
               "[다음 시각 ▶]으로 30분 단위 진행을 이어갈 수 있습니다.")
        return (_chat(history, [msg]), _info(False), *_tables(), False, gr.Timer(active=False),
                gr.Button("🚨 실시간 감시 시작", variant="secondary"))
    if not out:  # 알림 없음: 상태 바·시세판·보유 현황만 갱신
        return (gr.skip(), _info(True), _market_df(), _holdings_df()) + (gr.skip(),) * 7
    return (_chat(history, out), _info(True), *_tables(), gr.skip(), gr.skip(), gr.skip())


# group_consecutive_messages=False: 연달아 온 답변도 메시지 박스를 따로 그린다
chat_kwargs = {"label": "모의 매매 비서", "height": 600, "group_consecutive_messages": False}
if "type" in inspect.signature(gr.Chatbot.__init__).parameters:
    chat_kwargs["type"] = "messages"

with gr.Blocks(title="모의 매매 비서") as demo:
    gr.HTML(_header())
    info = gr.HTML()
    live_state = gr.State(False)
    timer = gr.Timer(1.0, active=False)
    with gr.Row():
        with gr.Column(scale=3):
            chat = gr.Chatbot(**chat_kwargs)
            msg = gr.Textbox(placeholder="예: 삼성전자 50만원어치 사줘  (선택 대기 중엔 '승인'/'거절' 입력도 가능)",
                             show_label=False)
            gr.Examples(EXAMPLES, inputs=msg)
            with gr.Row():
                live_btn = gr.Button("🚨 실시간 감시 시작")
                tick = gr.Button("다음 시각 ▶ (30분)")
                reset = gr.Button("초기화")
        with gr.Column(scale=2):
            gr.Markdown("#### 전체 시세 (모의 시각 기준 · 실시간 감시 중엔 1초마다 갱신)")
            market = gr.Dataframe(interactive=False, max_height=420)
            gr.Markdown("#### 보유 현황")
            holdings = gr.Dataframe(interactive=False)
            gr.Markdown("#### 주문 기록")
            orders = gr.Dataframe(interactive=False)
    gr.Markdown("#### 실행 기록 (최근 30건씩, 최신이 위)")
    with gr.Tabs():
        with gr.Tab("LangGraph 흐름"):
            gr.Markdown("그래프의 어느 노드가 실행됐는지. **interrupt**로 멈춘 뒤 승인·거절을 고르면 그 노드가 다시 실행됩니다.")
            log_graph = gr.Dataframe(interactive=False, wrap=True, column_widths=["9%", "16%", "30%", "45%"])
        with gr.Tab("Function Calling"):
            gr.Markdown("🧠 LLM이 고른 도구와 인자 · 📏 LLM 대신 규칙으로 해석 · ⚙ 실제로 실행된 함수 · 코드가 보정한 값과 주문서 생성 여부")
            log_fc = gr.Dataframe(interactive=False, wrap=True, column_widths=["8%", "9%", "18%", "35%", "30%"])
        with gr.Tab("RAG 검색"):
            gr.Markdown(f"공시 검색 (임베딩: {S.rag.backend}) · 현재 모의 시각보다 늦게 발표된 공시는 찾지 않습니다.")
            log_rag = gr.Dataframe(interactive=False, wrap=True, column_widths=["8%", "27%", "20%", "45%"])

    tables = [market, holdings, orders, log_graph, log_fc, log_rag]
    msg.submit(on_send, [msg, chat, live_state], [msg, chat, info, *tables])
    chat.option_select(on_option, [chat, live_state], [chat, info, *tables])
    tick.click(on_tick, [chat, live_state], [chat, info, *tables])
    reset.click(on_reset, None, [chat, info, *tables, live_state, timer, live_btn])
    live_btn.click(on_live_toggle, [chat, live_state], [live_state, timer, live_btn, info, chat])
    timer.tick(on_live_step, [chat, live_state], [chat, info, *tables, live_state, timer, live_btn],
               trigger_mode="once", show_progress="hidden")
    demo.load(on_load, None, [chat, info, *tables])

# ---------- 더미 기사 페이지 (한국어) ----------
PAGE = """<!doctype html><html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>{title}</title>
<style>body{{font-family:system-ui,'Malgun Gothic',sans-serif;max-width:720px;margin:40px auto;padding:0 20px;
line-height:1.7;color:#222}} .note{{background:#fff4d6;border:1px solid #f0c36d;padding:12px 16px;border-radius:8px}}
.meta{{color:#666;font-size:14px}} h1{{font-size:24px;margin:24px 0 8px}}</style></head><body>
<div class="note">⚠ <b>시연용 더미 데이터</b>입니다. 실제 {kind}가 아니며, 모의 매매 비서 시연을 위해 만든 가상의 내용입니다.</div>
<h1>{title}</h1><p class="meta">{meta}</p>{body}</body></html>"""


def _page(kind, title, meta, body):
    return HTMLResponse(PAGE.format(kind=kind, title=html.escape(title), meta=html.escape(meta), body=body))


FIGURE_LABELS = {"new_shares": "신주 수(주)", "existing_shares": "기존 발행주식 수(주)", "issue_price": "발행가(원)",
                 "amount": "금액(원)", "conversion_price": "전환가(원)", "contract_amount": "계약금액(원)",
                 "revenue_ratio_pct": "매출액 대비(%)"}

api = FastAPI()


@api.get("/dummy/news/{news_id}")
def news_page(news_id: str):
    n = next((x for x in S.market.news if x["news_id"] == news_id), None)
    if n is None:
        raise HTTPException(404)
    names = ", ".join(S.market.name(c) for c in n["stock_codes"].split("|") if c in S.market.stocks) or "시장 전체"
    return _page("뉴스 기사", n["title"], f"{n['source']} · {n['published_at']} · 관련 종목: {names}",
                 f"<p>{html.escape(n['summary'])}</p>")


@api.get("/dummy/dart/{rcept_no}")
def disclosure_page(rcept_no: str):
    d = next((x for x in S.market.disclosures if x["rcept_no"] == rcept_no), None)
    if d is None:
        raise HTTPException(404)
    figures = "".join(f"<li>{FIGURE_LABELS.get(k, k)}: {html.escape(f'{v:,}' if isinstance(v, int) else str(v))}</li>"
                      for k, v in (d.get("figures") or {}).items())
    body = f"<p>{html.escape(d['body'])}</p>" + (f"<h3>주요 수치</h3><ul>{figures}</ul>" if figures else "")
    return _page("공시", d["title"], f"{d['corp_name']} ({d['stock_code']}) · {d['report_type']} · 발표 {d['published_at']}"
                 f" · 접수번호 {d['rcept_no']}", body)


app = gr.mount_gradio_app(api, demo, path="")

if __name__ == "__main__":
    # Colab에서는 proxyPort 링크로 접속한다 (Gradio 공유 링크는 쓰지 않음)
    port = int(os.environ.get("PORT", 7860))
    print(f"* Running on local URL: http://127.0.0.1:{port}", flush=True)
    uvicorn.run(app, host="0.0.0.0", port=port, log_level="warning")
