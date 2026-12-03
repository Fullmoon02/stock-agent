"""UI와 테스트가 쓰는 진입점: 메시지 처리, 선택(승인·거절 등), 시세 진행과 감시 트리거.

Session 하나가 시연 한 번의 모든 상태를 가진다.
- market : 더미 데이터와 모의 시계
- ledger : 가상 장부 (SQLite)
- rag    : 공시 검색 색인
- tools  : 도구 모음
- graph  : LangGraph 그래프 (InMemorySaver 체크포인터)

화면(app.py)과 테스트는 이 클래스의 공개 메서드만 부른다.
- greet()     : 처음 화면 (소개 + 브리핑)
- send(text)  : 사용자 메시지
- decide(v)   : 버튼 선택 (승인·거절·다음 행동)
- options()   : 지금 기다리는 선택지
- tick()      : [다음 시각] 30분 진행
- live_step() : 실시간 감시 한 걸음
- reset()     : 처음 상태로

모든 메서드는 화면에 보낼 메시지(문자열 목록)를 돌려준다.
"""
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

# 선택을 기다리는 동안 다른 요청이 오면 보내는 안내
BUSY = "먼저 위 메시지의 선택 버튼(승인·거절 등)을 눌러 주세요. '승인' 또는 '거절'이라고 입력해도 됩니다."
# 버튼 대신 입력으로 승인·거절할 때 알아듣는 말 (문장 전체가 이 말일 때만)
YES_RE = re.compile(r"^\s*(승인|예|네|응|ㅇㅇ|좋아|확인|ok|yes)\s*[.!]?\s*$", re.I)
NO_RE = re.compile(r"^\s*(거절|아니|아니요|아뇨|취소|ㄴㄴ|no)\s*[.!]?\s*$", re.I)


class Session:
    def __init__(self, db_path=None, llm="auto", embed_backend=None):
        """시연 세션을 만든다.

        db_path      : 장부 파일 경로. 기본 data/ledger.db, 테스트는 ':memory:'
        llm          : 'auto'면 make_llm()으로 Ollama 연결을 시도, None이면 규칙 기반, 객체면 그대로 (테스트의 가짜 LLM)
        embed_backend: RAG 임베딩 방식 ('st' 또는 'tfidf'). None이면 환경 변수
        시장 데이터·LLM·RAG 색인은 무거우므로 한 번만 만들고, reset()은 장부·그래프·대기 상태만 새로 만든다.
        """
        self.market = Market()
        self.db_path = str(db_path or DATA_DIR / "ledger.db")
        self.llm = make_llm() if llm == "auto" else llm
        self.rag = DisclosureIndex(self.market.disclosures, backend=embed_backend)
        self.reset()

    def reset(self):
        """처음 상태로: 시계 12:00, 장부 초기 포트폴리오, 대기 중인 선택과 감시 기록을 모두 비운다."""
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
        self.last_code = None    # 직전 대화에서 다룬 종목
        self._seen = {}          # 스레드별로 이미 화면에 보낸 메시지 수 (replies는 누적되므로)

    # ---------- 내부 ----------
    def _run(self, inp, thread):
        """그래프를 한 번 실행(또는 interrupt에서 이어서 실행)하고 새 메시지만 돌려준다.

        실행이 interrupt에서 멈췄으면(snap.next가 있음) 그 스레드를 pending으로 기억하고,
        interrupt에 넘긴 값(선택지 등)을 prompt에 담는다. 화면은 prompt의 선택지로 버튼을 만든다.
        """
        cfg = {"configurable": {"thread_id": thread}}
        state = self.graph.invoke(inp, cfg)
        code = (state.get("intent") or {}).get("code")
        if code:
            self.last_code = code  # "계산만 해줘"처럼 종목을 생략한 다음 요청에 쓴다
        replies = state.get("replies", [])
        new = replies[self._seen.get(thread, 0):]
        self._seen[thread] = len(replies)
        snap = self.graph.get_state(cfg)
        if snap.next:
            self.pending = thread
            self.prompt = snap.interrupts[0].value if snap.interrupts else {}
        return new

    def _start(self, inp):
        """새 스레드(요청 하나)로 그래프를 시작한다. replies는 빈 목록에서 시작."""
        return self._run({"replies": [], **inp}, uuid.uuid4().hex)

    def _start_deferred(self):
        """대기열의 감시 트리거를 차례로 시작한다. 그중 하나가 선택을 기다리면 거기서 멈춘다."""
        out = []
        while self.deferred and self.pending is None:
            out += self._start(self.deferred.pop(0))
        return out

    def _check_rules(self):
        """손절·익절 규칙 확인. 조건이 된 규칙은 매도 주문서를 대기열에 넣는다.

        변동률은 등록 때의 기준가(평단가) 대비로 계산한다.
        발동한 규칙은 바로 비활성화하고, 매도 주문 의도에 rule_info(기준가, 발동 가격, 보유·매도 수량 등)를 담는다.
        그래프는 이 의도를 해석 단계 없이 quote부터 실행하고, 주문서에 기준과 하락 원인을 붙인다.
        반환: (알림 메시지 목록, 발동한 종목코드 집합)
        """
        out, hit_codes = [], set()
        holdings = self.ledger.holdings()
        for r in self.ledger.rules(active_only=True):
            q = self.market.price_at_now(r["code"])
            held = holdings.get(r["code"])
            if q is None or held is None:  # 시세가 없거나 이미 다 판 종목은 건너뜀
                continue
            change = (q["price"] - r["base_price"]) / r["base_price"] * 100
            hit = change <= r["threshold_pct"] if r["rule_type"] == "STOP_LOSS" else change >= r["threshold_pct"]
            if not hit:
                continue
            self.ledger.trigger_rule(r["rule_id"], self.market.now)
            hit_codes.add(r["code"])
            label = "손절" if r["rule_type"] == "STOP_LOSS" else "익절"
            trigger = r["base_price"] * (1 + r["threshold_pct"] / 100)  # 발동 가격 (예: 45,000 × 0.95 = 42,750)
            sell_qty = max(1, int(held["qty"] * r["sell_ratio"]))      # 지금 보유 수량 기준, 최소 1주
            out.append(f"🔔 {josa(self.market.name(r['code']), '이', '가')} 내가 정한 {label} 기준에 도달했습니다: "
                       f"기준가 {r['base_price']:,.0f}원 대비 {r['threshold_pct']:+.1f}%({trigger:,.0f}원) → "
                       f"현재 {q['price']:,}원({change:+.1f}%). 매도 주문서를 만들었습니다.")
            self.deferred.append({"intent": {
                "type": "order", "code": r["code"], "side": "SELL", "qty": sell_qty, "source": "RULE",
                "rule_id": r["rule_id"],
                "reason": f"{label} 규칙 #{r['rule_id']} 발동",
                "rule_info": {"label": label, "base": r["base_price"], "threshold": r["threshold_pct"],
                              "trigger": trigger, "price": q["price"], "change": change,
                              "held": held["qty"], "ratio": r["sell_ratio"], "sell_qty": sell_qty,
                              "registered_at": r.get("created_at")}}})
        return out, hit_codes

    def _alert(self, code, word, detail):
        """급등·급락 보고서를 대기열에 넣는다. 그래프는 조사 단계부터 실행하고 보고서와 다음 행동 선택지를 만든다."""
        name = self.market.name(code)
        self.deferred.append({"intent": {"type": "research", "code": code, "question": f"{name} 주가가 왜 {word}했어?",
                                         "alert": {"word": word, "detail": detail}}})

    def _watch_codes(self):
        """감시 대상: 보유 종목 + 관심 종목(settings의 watchlist)."""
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
        """사용자 메시지 처리.

        선택을 기다리는 중이면 새 요청을 시작하지 않는다. 대신
        선택지 이름·값과 같은 말, 또는 승인/거절에 해당하는 말이면 그 선택으로 처리하고,
        그 밖의 말이면 먼저 고르라고 안내한다.
        """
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
                # 거절에 해당하는 선택지: 거절 / 계속 보유 / 사지 않음·괜찮아요
                for v in ("reject", "hold", "skip"):
                    if v in values:
                        return self.decide(v)
            return [BUSY]
        return self._start({"text": text, "last_code": self.last_code})

    def decide(self, choice):
        """선택 처리. True/False는 승인/거절, 문자열은 선택지 value.

        pending을 먼저 비우고 이어서 실행하므로, 같은 버튼을 두 번 눌러도 두 번째는
        "기다리는 선택이 없습니다"로 끝난다. 선택이 끝나면 대기열의 감시 트리거를 이어서 시작한다.
        """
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
        """시세를 30분 진행하고 손절·익절 규칙과 하루 급등락(전일 대비)을 확인한다.

        급등락은 감시 종목마다 하루 한 번만 알린다 (alerted).
        보유 종목이면 보고서를 만들고, 보유하지 않은 관심 종목이면 알림 한 줄만 낸다.
        """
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
                if code not in self.ledger.holdings():
                    # 보유하지 않은 관심 종목은 알림만 (30분 진행 중 보유 종목 흐름을 끊지 않게)
                    out.append(f"🔔 관심 종목 {q['name']} {word} (전일 대비 {q['change_rate']:+.2f}%). "
                               f"보유하지 않아 알림만 드립니다. 궁금하면 \"{q['name']} 왜 {'올랐어' if word == '급등' else '내렸어'}?\"라고 물어보세요.")
                    continue
                out.append(f"🔔 {q['name']} {word} 감지 (전일 대비 {q['change_rate']:+.2f}%). 원인을 조사합니다.")
                self._alert(code, word, f"전일 대비 {q['change_rate']:+.2f}% (기준 ±{th:.0f}%)")
        # 시각 진행 줄과 그때 생긴 알림은 말풍선 하나로 묶는다
        head = "**" + out[0] + "**" + ("" if len(out) == 1 else "\n" + "\n".join(f"- {o}" for o in out[1:]))
        return [head] + self._start_deferred()

    def live_step(self):
        """실시간 감시 한 걸음: 시계를 몇 초 진행하고 단기 급등락(최근 N초 대비)을 확인한다.

        선택 대기 중이면 시계를 멈추고 []를 돌려준다. 초단위 시나리오가 끝났으면 None.

        신호 조건 (settings의 watch.live)
        - 지금 가격과 window_seconds(60초) 전 가격의 변동이 spike_pct(2%) 이상
        - 같은 종목은 cooldown_seconds(모의 5분) 동안 다시 알리지 않음
        - 이번 걸음에 손절·익절 규칙이 발동한 종목은 보고서 대신 매도 주문서가 먼저이므로 건너뜀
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
