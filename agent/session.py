"""UI와 테스트가 쓰는 진입점: 메시지 처리, 선택(승인·거절 등), 시세 진행과 감시 트리거."""
import re
import uuid
from datetime import timedelta

from langgraph.types import Command

from .data import DATA_DIR, Market, josa
from .graph import build_graph
from .ledger import Ledger
from .llm import make_llm
from .rag import DisclosureIndex
from .tools import Tools

BUSY = "먼저 위 메시지의 선택 버튼(승인·거절 등)을 눌러 주세요. '승인' 또는 '거절'이라고 입력해도 됩니다."
YES_RE = re.compile(r"^\s*(승인|예|네|응|ㅇㅇ|좋아|확인|ok|yes)\s*[.!]?\s*$", re.I)
NO_RE = re.compile(r"^\s*(거절|아니|아니요|아뇨|취소|ㄴㄴ|no)\s*[.!]?\s*$", re.I)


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
        self.pending = None      # 선택을 기다리는 스레드 ID
        self.prompt = {}         # 기다리는 선택의 종류와 선택지 (interrupt 값)
        self.deferred = []       # 선택 대기 중이라 아직 시작하지 않은 감시 트리거
        self.alerted = set()     # 30분 진행에서 오늘 이미 알린 급등락 종목
        self.cooldown = {}       # 실시간 감시: 종목별 다음 알림 가능 시각
        self._seen = {}

    # ---------- 내부 ----------
    def _run(self, inp, thread):
        cfg = {"configurable": {"thread_id": thread}}
        state = self.graph.invoke(inp, cfg)
        replies = state.get("replies", [])
        new = replies[self._seen.get(thread, 0):]
        self._seen[thread] = len(replies)
        snap = self.graph.get_state(cfg)
        if snap.next:
            self.pending = thread
            self.prompt = snap.interrupts[0].value if snap.interrupts else {}
        return new

    def _start(self, inp):
        return self._run({"replies": [], **inp}, uuid.uuid4().hex)

    def _start_deferred(self):
        out = []
        while self.deferred and self.pending is None:
            out += self._start(self.deferred.pop(0))
        return out

    def _check_rules(self):
        """손절·익절 규칙 확인. 조건이 된 규칙은 매도 주문서를 대기열에 넣는다."""
        out, hit_codes = [], set()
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
            hit_codes.add(r["code"])
            label = "손절" if r["rule_type"] == "STOP_LOSS" else "익절"
            out.append(f"🔔 {josa(self.market.name(r['code']), '이', '가')} {label} 기준({r['threshold_pct']:+.1f}%)에 "
                       f"도달했습니다 (평단가 대비 {change:+.1f}%). 매도 주문서를 만들었습니다.")
            self.deferred.append({"intent": {
                "type": "order", "code": r["code"], "side": "SELL",
                "qty": max(1, int(held["qty"] * r["sell_ratio"])), "source": "RULE", "rule_id": r["rule_id"],
                "reason": f"{label} 규칙 #{r['rule_id']} 발동 ({r['threshold_pct']:+.1f}%, 평단가 대비 {change:+.1f}%)"}})
        return out, hit_codes

    def _alert(self, code, word, detail):
        name = self.market.name(code)
        self.deferred.append({"intent": {"type": "research", "code": code, "question": f"{name} 주가가 왜 {word}했어?",
                                         "alert": {"word": word, "detail": detail}}})

    def _watch_codes(self):
        return sorted(set(self.ledger.holdings()) | set(self.market.settings["watch"].get("watchlist", [])))

    # ---------- 공개 ----------
    def options(self):
        """지금 기다리는 선택지 [{value, label}]. 없으면 []."""
        return self.prompt.get("options", []) if self.pending else []

    def greet(self):
        """처음 화면: 자기소개 + 브리핑 (+ 필요하면 행동 제안)."""
        if self.pending:
            return ["대기 중인 선택이 있습니다. 아래 버튼으로 골라 주세요."]
        return self._start({"intent": {"type": "briefing", "intro": True}})

    def send(self, text):
        text = (text or "").strip()
        if not text:
            return []
        if self.pending:
            values = [o["value"] for o in self.options()]
            for o in self.options():
                if text in (o["value"], o["label"]):
                    return self.decide(o["value"])
            if YES_RE.match(text) and values:
                return self.decide("approve" if "approve" in values else values[0])
            if NO_RE.match(text):
                for v in ("reject", "hold", "skip"):
                    if v in values:
                        return self.decide(v)
            return [BUSY]
        return self._start({"text": text})

    def decide(self, choice):
        """선택 처리. True/False는 승인/거절, 문자열은 선택지 value."""
        if not self.pending:
            return ["기다리는 선택이 없습니다."]
        if choice is True or choice is False:
            choice = "approve" if choice else "reject"
        values = [o["value"] for o in self.options()]
        if values and choice not in values:
            return ["선택지 중에서 골라 주세요: " + ", ".join(o["label"] for o in self.options())]
        thread, self.pending, self.prompt = self.pending, None, {}
        out = self._run(Command(resume=choice), thread)
        return out + self._start_deferred()

    def tick(self):
        """시세를 30분 진행하고 손절·익절 규칙과 하루 급등락(전일 대비)을 확인한다."""
        if self.pending:
            return [BUSY]
        if not self.market.advance():
            return ["오늘 장이 끝났습니다 (15:30). [초기화]로 처음부터 다시 시작할 수 있습니다."]
        out = [f"⏱ {self.market.now} 시세로 진행했습니다."]
        rule_out, _ = self._check_rules()
        out += rule_out
        th = self.market.settings["watch"]["surge_threshold_pct"]
        for code in self._watch_codes():
            if code in self.alerted:
                continue
            q = self.market.price_at_now(code)
            if q and abs(q["change_rate"]) >= th:
                self.alerted.add(code)
                word = "급등" if q["change_rate"] > 0 else "급락"
                out.append(f"🔔 {q['name']} {word} 감지 (전일 대비 {q['change_rate']:+.2f}%). 원인을 조사합니다.")
                self._alert(code, word, f"전일 대비 {q['change_rate']:+.2f}% (기준 ±{th:.0f}%)")
        return out + self._start_deferred()

    def live_step(self):
        """실시간 감시 한 걸음: 시계를 몇 초 진행하고 단기 급등락(최근 N초 대비)을 확인한다.

        선택 대기 중이면 시계를 멈추고 []를 돌려준다. 초단위 시나리오가 끝났으면 None.
        """
        cfg = self.market.settings["watch"]["live"]
        if self.pending:
            return []
        if not self.market.advance_seconds(cfg["step_seconds"]):
            return None
        out, rule_hit = self._check_rules()
        win, th = cfg["window_seconds"], cfg["spike_pct"]
        for code in self._watch_codes():
            q = self.market.price_at_now(code)
            ago = self.market.price_ago(code, win)
            if not q or not ago or code in rule_hit:
                continue
            change = (q["price"] - ago) / ago * 100
            if abs(change) < th or self.cooldown.get(code, self.market.clock) > self.market.clock:
                continue
            self.cooldown[code] = self.market.clock + timedelta(seconds=cfg["cooldown_seconds"])
            word = "급등" if change > 0 else "급락"
            detail = f"최근 {win}초 동안 {ago:,}원 → {q['price']:,}원 ({change:+.2f}%, 기준 ±{th:.1f}%)"
            out.append(f"🚨 {q['name']} {word} 신호: {detail}. 원인을 찾아 보고서를 작성합니다.")
            self._alert(code, word, detail)
        return out + self._start_deferred()
