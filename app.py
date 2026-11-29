"""충동매매를 막는 모의 매매 비서 — Gradio 화면.

실행: python app.py   (Colab에서는 공유 링크가 자동으로 열림)
모든 주문은 가상 장부(SQLite)에서만 체결되며 실계좌와 연결하지 않는다.
"""
import inspect
import json
import os
import sys

import gradio as gr
import pandas as pd

from agent.session import Session

S = Session()

EXAMPLES = ["삼성전자 50만원어치 사줘", "SK하이닉스 500만원어치 사줘", "가상바이오 100만원어치 사줘",
            "카카오 -5%면 절반 팔아줘", "가상테마주 왜 올랐어?", "그 종목 사줘", "가상시세오류 10만원어치 사줘",
            "내 잔고 보여줘"]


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


def _status():
    waiting = S.pending is not None
    llm = f"LLM: {S.llm.model}" if S.llm else "LLM: 없음 (규칙 기반)"
    info = f"**시연 시각 {S.market.now}** · {llm} · RAG: {S.rag.backend}" + (" · ⏳ 승인 대기 중" if waiting else "")
    return (info, gr.Button(interactive=waiting), gr.Button(interactive=waiting),
            _holdings_df(), _orders_df(), _tools_df())


def _add(history, replies):
    return history + [{"role": "assistant", "content": r} for r in replies]


def on_send(text, history):
    history = list(history or [])
    if text and text.strip():
        history.append({"role": "user", "content": text})
        history = _add(history, S.send(text))
    return ("", history, *_status())


def on_approve(history):
    return (_add(list(history or []), S.decide(True)), *_status())


def on_reject(history):
    return (_add(list(history or []), S.decide(False)), *_status())


def on_tick(history):
    return (_add(list(history or []), S.tick()), *_status())


def on_reset():
    S.reset()
    return ([], *_status())


chat_kwargs = {"label": "모의 매매 비서", "height": 560}
if "type" in inspect.signature(gr.Chatbot.__init__).parameters:
    chat_kwargs["type"] = "messages"

with gr.Blocks(title="모의 매매 비서") as demo:
    gr.Markdown("## 충동매매를 막는 모의 매매 비서\n"
                "모든 주문은 **가상 장부**에서만 체결됩니다. 매수·매도를 추천하지 않으며, "
                "투자 판단과 책임은 본인에게 있습니다.")
    info = gr.Markdown()
    with gr.Row():
        with gr.Column(scale=3):
            chat = gr.Chatbot(**chat_kwargs)
            msg = gr.Textbox(placeholder="예: 삼성전자 50만원어치 사줘", show_label=False)
            gr.Examples(EXAMPLES, inputs=msg)
            with gr.Row():
                approve = gr.Button("승인", variant="primary", interactive=False)
                reject = gr.Button("거절", variant="stop", interactive=False)
                tick = gr.Button("다음 시각 ▶ (30분)")
                reset = gr.Button("초기화")
        with gr.Column(scale=2):
            gr.Markdown("#### 보유 현황")
            holdings = gr.Dataframe(interactive=False)
            gr.Markdown("#### 주문 기록")
            orders = gr.Dataframe(interactive=False)
            gr.Markdown("#### 도구 호출 기록 (최근 30건)")
            tools = gr.Dataframe(interactive=False)

    status_out = [info, approve, reject, holdings, orders, tools]
    msg.submit(on_send, [msg, chat], [msg, chat, *status_out])
    approve.click(on_approve, [chat], [chat, *status_out])
    reject.click(on_reject, [chat], [chat, *status_out])
    tick.click(on_tick, [chat], [chat, *status_out])
    reset.click(on_reset, None, [chat, *status_out])
    demo.load(lambda: _status(), None, status_out)

if __name__ == "__main__":
    # Colab은 !python app.py 로 실행해도 COLAB_RELEASE_TAG 환경 변수가 있다
    in_colab = "google.colab" in sys.modules or "COLAB_RELEASE_TAG" in os.environ
    demo.launch(share=in_colab or os.environ.get("GRADIO_SHARE") == "1")
