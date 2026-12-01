"""충동매매를 막는 모의 매매 비서 — Gradio 화면.

실행: python app.py   (Colab에서는 공유 링크가 자동으로 열림)
모든 주문은 가상 장부(SQLite)에서만 체결되며 실계좌와 연결하지 않는다.

- 승인·거절, 다음 행동 선택은 채팅 메시지 안의 버튼(ChatMessage options)으로 받는다.
- [실시간 감시 시작]을 누르면 gr.Timer가 1초마다 시세를 몇 초씩 진행하며 급등·급락을 감시한다.
"""
import inspect
import json
import os
import sys

import gradio as gr
import pandas as pd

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
    return f"**시연 시각 {S.market.now}** · {llm} · RAG: {S.rag.backend}{state}"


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
    if not out:  # 변화 없음: 시각 표시만 갱신
        return (gr.skip(), _info(True)) + (gr.skip(),) * 6
    return (_chat(history, out), _info(True), *_tables(), gr.skip(), gr.skip(), gr.skip())


chat_kwargs = {"label": "모의 매매 비서", "height": 600}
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

if __name__ == "__main__":
    # Colab은 !python app.py 로 실행해도 COLAB_RELEASE_TAG 환경 변수가 있다
    in_colab = "google.colab" in sys.modules or "COLAB_RELEASE_TAG" in os.environ
    demo.launch(share=in_colab or os.environ.get("GRADIO_SHARE") == "1")
