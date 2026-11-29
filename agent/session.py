"""UI와 테스트가 쓰는 진입점: 메시지 처리, 승인·거절, 시세 진행(감시 트리거)."""
import uuid

from langgraph.types import Command

from .data import DATA_DIR, Market, josa
from .graph import build_graph
from .ledger import Ledger
from .llm import make_llm
from .rag import DisclosureIndex
from .tools import Tools

BUSY = "먼저 대기 중인 주문서(또는 규칙)를 [승인]하거나 [거절]해 주세요."


class Session:
    def __init__(self, db_path=None, llm="auto", embed_backend=None):
        self.market = Market()
        self.db_path = str(db_path or DATA_DIR / "ledger.db")
        self.llm = make_llm() if llm == "auto" else llm
        self.rag = DisclosureIndex(self.market.disclosures, backend=embed_backend)
        self.reset()

    def reset(self):
        self.market.reset_clock()
        if getattr(self, "ledger", None):
            self.ledger.db.close()
        self.ledger = Ledger(self.db_path, self.market.portfolio, self.market.now)
        self.tools = Tools(self.market, self.ledger, self.rag)
        self.graph = build_graph(self.tools, self.llm)
        self.pending = None      # 승인을 기다리는 스레드 ID
        self.deferred = []       # 승인 대기 중이라 아직 시작하지 않은 감시 트리거
        self.alerted = set()     # 오늘 이미 알린 급등락 종목
        self._seen = {}

    # ---------- 내부 ----------
    def _run(self, inp, thread):
        cfg = {"configurable": {"thread_id": thread}}
        state = self.graph.invoke(inp, cfg)
        replies = state.get("replies", [])
        new = replies[self._seen.get(thread, 0):]
        self._seen[thread] = len(replies)
        if self.graph.get_state(cfg).next:
            self.pending = thread
        return new

    def _start(self, inp):
        return self._run({"replies": [], **inp}, uuid.uuid4().hex)

    def _start_deferred(self):
        out = []
        while self.deferred and self.pending is None:
            out += self._start(self.deferred.pop(0))
        return out

    # ---------- 공개 ----------
    def send(self, text):
        text = (text or "").strip()
        if not text:
            return []
        if self.pending:
            return [BUSY]
        return self._start({"text": text})

    def decide(self, approve):
        if not self.pending:
            return ["승인을 기다리는 주문서가 없습니다."]
        thread, self.pending = self.pending, None
        out = self._run(Command(resume="approve" if approve else "reject"), thread)
        return out + self._start_deferred()

    def tick(self):
        """시세를 한 칸(30분) 진행하고 손절·익절 규칙과 급등락을 확인한다."""
        if self.pending:
            return [BUSY]
        if not self.market.advance():
            return ["오늘 장이 끝났습니다 (15:30). [초기화]로 처음부터 다시 시작할 수 있습니다."]
        out = [f"⏱ {self.market.now} 시세로 진행했습니다."]

        holdings = self.ledger.holdings()
        for r in self.ledger.rules(active_only=True):
            q = self.market.price_at_now(r["code"])
            held = holdings.get(r["code"])
            if q is None or held is None:
                continue
            change = (q["price"] - r["base_price"]) / r["base_price"] * 100
            hit = change <= r["threshold_pct"] if r["rule_type"] == "STOP_LOSS" else change >= r["threshold_pct"]
            if not hit:
                continue
            self.ledger.trigger_rule(r["rule_id"], self.market.now)
            label = "손절" if r["rule_type"] == "STOP_LOSS" else "익절"
            out.append(f"🔔 {josa(self.market.name(r['code']), '이', '가')} {label} 기준({r['threshold_pct']:+.1f}%)에 도달했습니다 "
                       f"(평단가 대비 {change:+.1f}%). 매도 주문서를 만들었습니다.")
            self.deferred.append({"intent": {
                "type": "order", "code": r["code"], "side": "SELL",
                "qty": max(1, int(held["qty"] * r["sell_ratio"])), "source": "RULE", "rule_id": r["rule_id"],
                "reason": f"{label} 규칙 #{r['rule_id']} 발동 ({r['threshold_pct']:+.1f}%, 평단가 대비 {change:+.1f}%)"}})

        watch = set(holdings) | set(self.market.settings["watch"].get("watchlist", []))
        th = self.market.settings["watch"]["surge_threshold_pct"]
        for code in sorted(watch - self.alerted):
            q = self.market.price_at_now(code)
            if q and abs(q["change_rate"]) >= th:
                self.alerted.add(code)
                word = "급등" if q["change_rate"] > 0 else "급락"
                out.append(f"🔔 {q['name']} {word} 감지 (전일 대비 {q['change_rate']:+.2f}%). 원인을 조사합니다.")
                out += self._start({"intent": {"type": "research", "code": code,
                                               "question": f"{q['name']} 주가가 왜 {word}했어?"}})
        return out + self._start_deferred()
