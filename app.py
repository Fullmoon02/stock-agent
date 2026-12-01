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

EXAMPLES = ["시장 브리핑해줘", "삼성전자 50만원어치 사줘", "SK하이닉스 500만원어치 사줘", "가상바이오 100만원어치 사줘",
            "카카오 -5%면 절반 팔아줘", "가상테마주 왜 올랐어?", "가상시세오류 10만원어치 사줘", "내 잔고 보여줘"]


def _holdings_df():
    rows = []
    for code, h in S.ledger.holdings().items():
        p = S.market.price_at_now(code)["price"]
        rows.append([S.market.name(code), h["qty"], round(h["avg_price"]), p, h["qty"] * p,
                     f"{(p - h['avg_price']) / h['avg_price'] * 100:+.1f}%"])
    rows.append(["예수금", "", "", "", S.ledger.cash(), ""])
    return pd.DataFrame(rows, columns=["종목", "수량", "평단가", "현재가", "평가액", "수익률"])


def _orders_df():
    status = {"PENDING": "승인 대기", "APPROVED": "승인", "REJECTED": "거절", "FILLED": "체결", "FAILED": "실패"}
    rows = [[o["order_id"], S.market.name(o["code"]), "매수" if o["side"] == "BUY" else "매도", o["qty"],
             o["price"], status[o["status"]], len(json.loads(o["warnings"]))] for o in S.ledger.orders()]
    return pd.DataFrame(rows, columns=["#", "종목", "구분", "수량", "가격", "상태", "경고"])


def _tools_df():
    rows = [[c["called_at"][11:], c["tool_name"], c["args"][:80], "✓" if c["ok"] else "✗ " + (c["error"] or "")]
            for c in S.ledger.tool_calls(30)]
    return pd.DataFrame(rows, columns=["시각", "도구", "인자", "결과"])


def _info(live=False):
    llm = f"LLM: {S.llm.model}" if S.llm else "LLM: 없음 (규칙 기반)"
    state = ""
    if S.pending:
        state = " · ⏳ 선택 대기 중" + (" (감시 일시정지)" if live else "")
    elif live:
        state = f" · 🔴 실시간 감시 중 (남은 시나리오 {S.market.live_left}초)"
    ticker = []
    for code in S._watch_codes():
        q = S.market.price_at_now(code)
        if q:
            arrow = "🔺" if q["change_rate"] > 0 else ("🔻" if q["change_rate"] < 0 else "")
            ticker.append(f"{q['name']} **{q['price']:,}** {arrow}{q['change_rate']:+.2f}%")
    return (f"**시연 시각 {S.market.now}** · {llm} · RAG: {S.rag.backend}{state}\n\n"
            f"📈 " + " · ".join(ticker))


def _tables():
    return _holdings_df(), _orders_df(), _tools_df()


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
    return (_chat([], S.greet()), _info(False), *_tables(), False, gr.Timer(active=False),
            gr.Button("🚨 실시간 감시 시작", variant="secondary"))


def on_load():
    return (_chat([], S.greet()), _info(False), *_tables())


def on_live_toggle(live):
    live = not live
    if live and S.market.live_left == 0:
        live = False
    label = "⏸ 실시간 감시 멈춤" if live else "🚨 실시간 감시 시작"
    return live, gr.Timer(active=live), gr.Button(label, variant="primary" if live else "secondary"), _info(live)


def on_live_step(history, live):
    if not live:
        return (gr.skip(),) * 8
    out = S.live_step()
    if out is None:  # 초단위 시나리오 끝
        msg = (f"⏹ 실시간 감시 시나리오가 끝났습니다 ({S.market.now}). "
               "[다음 시각 ▶]으로 30분 단위 진행을 이어갈 수 있습니다.")
        return (_chat(history, [msg]), _info(False), *_tables(), False, gr.Timer(active=False),
                gr.Button("🚨 실시간 감시 시작", variant="secondary"))
    if not out:  # 알림 없음: 시각·시세 줄과 보유 현황만 갱신
        return (gr.skip(), _info(True), _holdings_df()) + (gr.skip(),) * 5
    return (_chat(history, out), _info(True), *_tables(), gr.skip(), gr.skip(), gr.skip())


# group_consecutive_messages=False: 연달아 온 답변도 메시지 박스를 따로 그린다
chat_kwargs = {"label": "모의 매매 비서", "height": 600, "group_consecutive_messages": False}
if "type" in inspect.signature(gr.Chatbot.__init__).parameters:
    chat_kwargs["type"] = "messages"

with gr.Blocks(title="모의 매매 비서") as demo:
    gr.Markdown("## 충동매매를 막는 모의 매매 비서\n"
                "모든 주문은 **가상 장부**에서만 체결됩니다. 매수·매도를 추천하지 않으며, "
                "투자 판단과 책임은 본인에게 있습니다.")
    info = gr.Markdown()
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
            gr.Markdown("#### 보유 현황")
            holdings = gr.Dataframe(interactive=False)
            gr.Markdown("#### 주문 기록")
            orders = gr.Dataframe(interactive=False)
            gr.Markdown("#### 도구 호출 기록 (최근 30건)")
            tools = gr.Dataframe(interactive=False)

    tables = [holdings, orders, tools]
    msg.submit(on_send, [msg, chat, live_state], [msg, chat, info, *tables])
    chat.option_select(on_option, [chat, live_state], [chat, info, *tables])
    tick.click(on_tick, [chat, live_state], [chat, info, *tables])
    reset.click(on_reset, None, [chat, info, *tables, live_state, timer, live_btn])
    live_btn.click(on_live_toggle, [live_state], [live_state, timer, live_btn, info])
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
    return _page("공시", d["title"], f"{d['corp_name']} ({d['stock_code']}) · {d['report_type']} · 접수일 {d['rcept_dt']}"
                 f" · 접수번호 {d['rcept_no']}", body)


app = gr.mount_gradio_app(api, demo, path="")

if __name__ == "__main__":
    # Colab에서는 proxyPort 링크로 접속한다 (Gradio 공유 링크는 쓰지 않음)
    port = int(os.environ.get("PORT", 7860))
    print(f"* Running on local URL: http://127.0.0.1:{port}", flush=True)
    uvicorn.run(app, host="0.0.0.0", port=port, log_level="warning")
