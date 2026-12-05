"""시나리오 테스트 (LLM 없이 실행): python -m unittest -v"""
import sqlite3
import unittest

from agent.session import Session


_open = []


def new_session(llm=None):
    s = Session(db_path=":memory:", llm=llm, embed_backend="tfidf")
    _open.append(s)
    return s


def tearDownModule():
    for s in _open:
        s.ledger.db.close()


def tools_called(s):
    return [c["tool_name"] for c in reversed(s.ledger.tool_calls(100))]


class OrderTests(unittest.TestCase):
    def test_normal_order(self):
        """정상: 시세 조회·수량 계산 → 승인 → 가상 장부에 체결"""
        s = new_session()
        out = s.send("삼성전자 50만원어치 사줘")
        self.assertIn("8주 × 62,500원", out[0])
        self.assertIn("이상 없음", out[0])
        self.assertIsNotNone(s.pending)
        self.assertEqual(s.ledger.fills(), [])  # 승인 전에는 체결 없음
        self.assertTrue({"get_quote", "calc_quantity", "risk_check", "preview_order"} <= set(tools_called(s)))

        s.decide(True)
        self.assertEqual(s.ledger.orders()[0]["status"], "FILLED")
        self.assertEqual(s.ledger.holdings()["005930"]["qty"], 48)
        self.assertEqual(s.ledger.cash(), 10_000_000 - 500_000 - 75)
        self.assertEqual(len(s.ledger.journal()), 1)

    def test_risk_warning_then_reject(self):
        """예외 1: 위험 점검 경고 → 거절하면 아무 주문도 실행되지 않고 기록만 남음"""
        s = new_session()
        out = s.send("가상바이오 100만원어치 사줘")
        self.assertIn("유상증자", out[0])
        self.assertIn("희석률 약 16.7%", out[0])
        s.decide(False)
        self.assertEqual(s.ledger.orders()[0]["status"], "REJECTED")
        self.assertEqual(s.ledger.fills(), [])
        self.assertEqual(s.ledger.cash(), 10_000_000)
        self.assertNotIn("999001", s.ledger.holdings())

    def test_weight_warning(self):
        out = new_session().send("SK하이닉스 500만원어치 사줘")
        self.assertIn("27주", out[0])
        self.assertIn("42.7%", out[0])

    def test_invest_warning(self):
        out = new_session().send("가상테마주 50만원어치 사줘")
        self.assertIn("투자경고", out[0])

    def test_old_disclosure_ignored(self):
        """30일 밖의 공시는 위험 점검 근거에 들어가지 않음"""
        out = new_session().send("가상바이오 100만원어치 사줘")
        self.assertNotIn("기업설명회", out[0])

    def test_unknown_stock_asks_back(self):
        """예외 2: 종목 불명 → 되묻고 주문하지 않음"""
        s = new_session()
        out = s.send("그 종목 사줘")
        self.assertIn("어떤 종목", out[0])
        self.assertIsNone(s.pending)
        self.assertEqual(s.ledger.orders(), [])

    def test_quote_failure(self):
        """예외 2: 시세 조회 실패 → 추정하지 않고 안내, 주문하지 않음"""
        s = new_session()
        out = s.send("가상시세오류 10만원어치 사줘")
        self.assertIn("시세를 확인할 수 없어", out[0])
        self.assertEqual(s.ledger.orders(), [])
        failed = [c for c in s.ledger.tool_calls() if not c["ok"]]
        self.assertEqual([c["tool_name"] for c in failed], ["get_quote", "get_quote"])  # 재시도 1회

    def test_insufficient_cash(self):
        s = new_session()
        out = s.send("삼성전자 2000만원어치 사줘")
        self.assertIn("예수금이 부족", out[0])
        self.assertEqual(s.ledger.orders(), [])

    def test_busy_while_pending(self):
        s = new_session()
        s.send("삼성전자 50만원어치 사줘")
        self.assertIn("먼저", s.send("SK하이닉스 10주 사줘")[0])
        self.assertIn("먼저", s.tick()[0])

    def test_sell_more_than_held(self):
        out = new_session().send("카카오 100주 팔아줘")
        self.assertIn("보유 수량(30주)", out[0])


class RuleTests(unittest.TestCase):
    def test_stop_loss_flow(self):
        """손절: 규칙 승인 → 시세 진행 → 14:00 발동 → 매도 주문서 → 승인 → 체결"""
        s = new_session()
        out = s.send("카카오 -5%면 절반 팔아줘")
        self.assertIn("42,750원 이하", out[0])
        s.decide(True)
        self.assertEqual(len(s.ledger.rules(active_only=True)), 1)

        fired = None
        for _ in range(10):
            out = s.tick()
            if s.pending:  # 그 사이에 다른 질문 없이 14:00 손절 주문서가 바로 떠야 함
                fired = s.market.now
                break
        self.assertEqual(fired, "2026-12-14 14:00")
        self.assertIn("15주 × 42,700원", out[-1])
        self.assertIn("45,000원", out[-1])          # 어느 가격 기준으로 -5%인지
        self.assertIn("보유 **30주** 중 50% = **15주**", out[-1])  # 몇 주 중 몇 주를 파는지
        self.assertEqual(s.ledger.fills(), [])  # 발동해도 승인 전에는 팔지 않음

        s.decide(True)
        self.assertIn("기다리는 선택이 없습니다", s.decide(True)[0])  # 승인 두 번 눌러도
        self.assertEqual(len(s.ledger.fills()), 1)                  # 체결은 1건
        self.assertEqual(s.ledger.holdings()["035720"]["qty"], 15)
        self.assertEqual(s.ledger.orders()[0]["source"], "RULE")
        self.assertEqual(s.ledger.rules(active_only=True), [])  # 한 번만 발동

    def _stop_loss_sheet(self, publish=None):
        s = new_session()
        if publish:
            d = next(x for x in s.market.disclosures if x["rcept_no"] == "20261214900008")
            d["published_at"] = publish  # 더미 데이터 한 줄(공시 발표 시각)만 바꾼 경우
        s.send("카카오 -5%면 절반 팔아줘")
        s.decide(True)
        out = []
        while not s.pending:
            out = s.tick()
        self.assertEqual(s.market.now, "2026-12-14 14:00")
        return out[-1]

    def test_cause_found_when_disclosure_before_now(self):
        """공시 13:30 발표 → 14:00 주문서에 공시 제목과 내용"""
        sheet = self._stop_loss_sheet()
        self.assertIn("최대주주등소유주식변동신고서", sheet)
        self.assertIn("블록딜", sheet)
        self.assertIn("✅ 가격 기준 도달", sheet)

    def test_cause_unknown_when_disclosure_after_now(self):
        """공시 14:30 발표로 바꾸면 → 같은 14:00 화면에서 원인 미확인, 규칙은 가격만으로 발동"""
        sheet = self._stop_loss_sheet("2026-12-14 14:30")
        self.assertNotIn("최대주주등소유주식변동신고서", sheet)
        self.assertIn("현재 시각까지 확인된 자료로는 하락 원인을 알 수 없습니다", sheet)
        self.assertIn("하락 원인은 **미확인** · 내가 정한 가격 기준에는 **도달**", sheet)

    def test_stop_loss_order_rejected(self):
        """같은 손절 주문서를 거절하면 체결 0건, 보유 그대로"""
        s = new_session()
        s.send("카카오 -5%면 절반 팔아줘")
        s.decide(True)
        while not s.pending:
            s.tick()
        s.decide(False)
        self.assertEqual(s.ledger.fills(), [])
        self.assertEqual(s.ledger.orders()[0]["status"], "REJECTED")
        self.assertEqual(s.ledger.holdings()["035720"]["qty"], 30)

    def test_rule_rejected(self):
        s = new_session()
        s.send("카카오 -5%면 절반 팔아줘")
        s.decide(False)
        self.assertEqual(s.ledger.rules(), [])

    def test_rule_needs_ratio(self):
        out = new_session().send("카카오 -5%면 팔아줘")
        self.assertIn("얼마나 팔지", out[0])


class ResearchTests(unittest.TestCase):
    def test_cause_found(self):
        out = new_session().send("가상테마주 왜 올랐어?")
        self.assertIn("공급계약", out[0])
        self.assertIn("get_quote → search_disclosure → get_news", out[0])

    def test_cause_unknown(self):
        """근거 부족 → 원인 미확인 안내, 행동 제안 없음"""
        out = new_session().send("카카오 왜 떨어졌어?")
        self.assertIn("원인을 알 수 없습니다", out[0])

    def test_surge_alert_on_tick(self):
        s = new_session()
        out = s.tick()
        self.assertTrue(any("관심 종목 가상테마주 급등" in o for o in out))
        self.assertIsNone(s.pending)  # 보유하지 않은 관심 종목은 알림만, 질문 없음
        self.assertEqual(sum("가상테마주" in o for o in s.tick()), 0)  # 하루 한 번만 알림


class SafetyTests(unittest.TestCase):
    def test_db_blocks_fill_without_approval(self):
        s = new_session()
        s.send("삼성전자 50만원어치 사줘")
        oid = s.ledger.orders()[0]["order_id"]
        with self.assertRaises(sqlite3.IntegrityError):
            s.ledger.db.execute("INSERT INTO fills (order_id, price, qty, filled_at) VALUES (?, 62500, 8, 't')", (oid,))


class ProactiveTests(unittest.TestCase):
    """에이전트가 먼저 말하기: 브리핑 제안, 채팅 안 선택지, 초단위 급등락 감시."""

    def run_live(self, s, choose):
        """시나리오 끝까지 감시하며, 선택을 요구하면 choose(options)로 고른다."""
        log = []
        while (out := s.live_step()) is not None:
            log += [(s.market.now, o) for o in out]
            while s.pending:
                log += [(s.market.now, o) for o in s.decide(choose(s.options()))]
        return log

    def test_briefing_proposes_stop_rule(self):
        s = new_session()
        out = s.greet()
        self.assertIn("충동매매를 막는", out[0])
        self.assertIn("브리핑", out[1])
        self.assertIn("카카오", out[1])  # 평단 대비 -4.0%, 규칙 없음
        self.assertEqual([o["value"] for o in s.options()], ["rule", "skip"])
        self.assertIn("손절 규칙 미리보기", s.decide("rule")[0])
        self.assertEqual([o["value"] for o in s.options()], ["approve", "reject"])
        s.decide("approve")
        self.assertEqual(len(s.ledger.rules(active_only=True)), 1)

    def test_choice_by_text_and_invalid_choice(self):
        s = new_session()
        s.send("삼성전자 50만원어치 사줘")
        self.assertIn("골라", s.decide("hold")[0])  # 선택지에 없는 값
        self.assertIn("모의 체결 완료", s.send("승인")[0])

    def test_greeting_and_briefing_intent(self):
        s = new_session()
        self.assertIn("도와드려요", s.send("뭐 할 수 있어?")[0])
        self.assertIn("브리핑", s.send("시장 브리핑해줘")[0])

    def test_live_alerts_in_order(self):
        s = new_session()
        log = self.run_live(s, lambda opts: next(o["value"] for o in opts if o["value"] in ("hold", "skip")))
        signals = [(t, o.split()[1]) for t, o in log if o.startswith("🚨") and "신호" in o]
        # 화면 기준 감시 시작 5초·13초·18초 뒤 (1초에 5초씩 진행)
        self.assertEqual(signals, [("2026-12-14 12:00:25", "가상테마주"), ("2026-12-14 12:01:05", "SK하이닉스"),
                                   ("2026-12-14 12:01:30", "카카오")])
        self.assertEqual(s.market.now, "2026-12-14 12:02:30")
        self.assertEqual(s.ledger.orders(), [])  # 사지 않음·계속 보유만 골랐으니 주문 없음

    def test_live_drop_report_then_sell_order(self):
        s = new_session()
        picked = []

        def choose(opts):
            vals = [o["value"] for o in opts]
            if "approve" in vals:
                return "approve"
            if "skip" in vals:  # 가상테마주(보유 안 함) 매수 여부
                return "skip"
            picked.append(opts)
            return next(v for v in vals if v.startswith("sell_")) if len(picked) == 1 else "hold"

        log = self.run_live(s, choose)
        report = next(o for _, o in log if "SK하이닉스 급락 보고서" in o)
        self.assertIn("메모리 가격 하락", report)  # 12:00:55 뉴스를 근거로 찾음
        self.assertIn("· 제안", picked[0][0]["label"])  # 악재 근거 → 절반 매도 검토 제안
        o = s.ledger.orders()[0]
        self.assertEqual((o["code"], o["side"], o["qty"], o["status"]), ("000660", "SELL", 5, "FILLED"))
        kakao = next(o for _, o in log if "카카오 급락 보고서" in o)
        self.assertIn("원인을 알 수 없습니다", kakao)
        self.assertTrue(any("손절 규칙 등록" in x["label"] and "제안" in x["label"] for x in picked[1]))

    def test_live_surge_not_held_offers_buy(self):
        s = new_session()
        while not s.pending:
            s.live_step()
        opts = s.options()
        self.assertEqual([o["value"] for o in opts], ["buy_500000", "buy_1000000", "skip"])
        self.assertIn("제안", opts[-1]["label"])  # 추격 매수 방지: '사지 않음'을 제안
        out = s.decide("buy_500000")
        self.assertIn("투자경고", out[0])  # 매수 주문서에서 위험 점검
        self.assertIn("모의 체결 완료", s.decide("approve")[0])
        o = s.ledger.orders()[0]
        self.assertEqual((o["code"], o["side"], o["status"]), ("999003", "BUY", "FILLED"))

    def test_live_paused_while_waiting(self):
        s = new_session()
        s.send("삼성전자 50만원어치 사줘")
        before = s.market.now
        self.assertEqual(s.live_step(), [])
        self.assertEqual(s.market.now, before)


class SmallTalkTests(unittest.TestCase):
    """일상 대화는 주식 관련 말이 전혀 없을 때만. 주문·조사 문장은 그대로 처리돼야 한다."""

    def test_kinds(self):
        s = new_session()
        self.assertIn("안녕하세요", s.send("안녕")[0])
        self.assertIn("기뻐요", s.send("고마워!")[0])
        self.assertIn("AI 비서", s.send("심심해")[0])
        self.assertIn("AI 비서", s.send("주말에 비 온대")[0])
        self.assertIn("도와드려요", s.send("뭐 할 수 있어?")[0])

    def test_stock_words_are_not_smalltalk(self):
        s = new_session()
        self.assertIn("주문서", s.send("SK하이닉스 10주 사줘")[0])  # '하이'가 인사로 잡히면 안 됨
        s.decide(False)
        self.assertNotIn("기뻐요", s.send("감사보고서 공시 있어?")[0])
        self.assertIn("브리핑", s.send("오늘 장 어때?")[0])

    def test_llm_chat_reply_and_busy(self):
        s = new_session(FakeLLM([]))
        out = s.send("오늘 좀 우울해")
        self.assertIn("요약입니다.", out[0])  # FakeLLM 답변 + 안내
        self.assertIn("시장 브리핑해줘", out[0])
        s.send("삼성전자 50만원어치 사줘")
        self.assertIn("먼저", s.send("심심해")[0])  # 선택 대기 중엔 잡담보다 선택이 먼저


class SlowLLMTests(unittest.TestCase):
    def test_timeout_still_checks_disclosures_and_news(self):
        """LLM이 느려 시간 제한을 넘겨도 공시·뉴스 검색은 빠짐없이 한다."""
        s = new_session(FakeLLM([("get_quote", {"code": "999003"})]))
        s.market.settings["research"]["timeout_seconds"] = -1  # 처음부터 시간 초과 상태
        try:
            out = s.send("가상테마주 왜 올랐어?")
        finally:
            s.market.settings["research"]["timeout_seconds"] = 30
        self.assertIn("get_quote → search_disclosure → get_news", out[0])


class FakeLLM:
    """Ollama 대신 정해진 도구 호출을 돌려주는 가짜 LLM."""
    model = "fake"

    def __init__(self, calls):
        self.calls = list(calls)

    def chat(self, messages, tools=None, max_tokens=256):
        if tools is None:
            return {"content": "요약입니다.", "tool_calls": []}
        name, args = self.calls.pop(0) if self.calls else ("finish", {})
        return {"content": "", "tool_calls": [{"name": name, "arguments": args}]}


class LLMPathTests(unittest.TestCase):
    def test_llm_numbers_checked_against_text(self):
        """LLM이 금액을 잘못 옮겨도 원문 숫자(50만원)를 쓴다"""
        s = new_session(FakeLLM([("request_order", {"stock_name": "삼성전자", "side": "BUY", "amount_krw": 50})]))
        out = s.send("삼성전자 50만원어치 사줘")
        self.assertIn("8주", out[0])

    def test_llm_invented_qty_dropped(self):
        """실제 Qwen 사례: 원문에 없는 quantity=1을 지어냄 → 버리고 금액으로 8주, 실행 기록에 보정 표시"""
        s = new_session(FakeLLM([("request_order", {"stock_name": "삼성전자", "side": "BUY",
                                                     "amount_krw": 500000, "quantity": 1})]))
        out = s.send("삼성전자 50만 원어치 사줘")
        self.assertIn("8주 × 62,500원", out[0])
        log = s.ledger.tool_calls(30)[-1]  # 가장 먼저 남은 기록 = 요청 해석
        self.assertIn("LLM", log["tool_name"])
        self.assertIn("request_order", log["args"])
        self.assertIn("qty 1 → 없음", log["result"])

    def test_estimate_only_no_order(self):
        """주문 → 거절 → '주문은 하지 말고 계산만' : 같은 종목·금액이어도 수량 안내에서 끝남"""
        s = new_session(FakeLLM([("request_order", {"stock_name": "삼성전자", "side": "BUY", "amount_krw": 500000}),
                                 ("request_order", {"stock_name": "그 종목", "side": "BUY", "amount_krw": 500000})]))
        s.send("삼성전자 50만 원어치 사줘")
        s.decide(False)
        out = s.send("주문은 하지 말고, 50만 원이면 몇 주인지 계산만 해줘")
        self.assertIn("**8주**", out[0])
        self.assertIn("주문서는 만들지 않았습니다", out[0])
        self.assertIsNone(s.pending)
        self.assertEqual(len(s.ledger.orders()), 1)  # 첫 주문서(거절)만
        logs = [c["tool_name"] + c["result"] for c in s.ledger.tool_calls(30)]
        # 모델이 주문 도구를 골라도 코드가 '계산만'으로 바꾼 기록
        self.assertTrue(any("도구 request_order → 수량 계산만" in x for x in logs))
        self.assertTrue(any("주문서 생성 안 함" in x for x in logs))

    def test_holdings_what_happened(self):
        """첫 화면 예시 '내 보유 종목에 무슨 일이 있었어?' → 보유 종목 브리핑 (관심 종목 줄 없음)"""
        s = new_session()
        out = s.send("내 보유 종목에 무슨 일이 있었어?")
        self.assertIn("보유 종목 브리핑", out[0])
        self.assertIn("| **카카오** | 30주 |", out[0])
        self.assertNotIn("관심 종목", out[0])

    def test_estimate_rule_based_without_stock(self):
        """LLM 없이: '50만 원이면 몇 주 살 수 있어?' → 보유·관심 종목별 수량, 주문서 없음"""
        s = new_session()
        out = s.send("50만 원이면 몇 주 살 수 있어?")
        self.assertIn("수량 계산 (주문 아님)", out[0])
        self.assertIn("삼성전자: 500,000원 ÷ 62,500원 = **8주**", out[0])
        self.assertEqual(s.ledger.orders(), [])
        self.assertIn("규칙 기반", s.ledger.tool_calls(30)[-1]["tool_name"])

    def test_llm_hallucinated_stock_asks_back(self):
        s = new_session(FakeLLM([("request_order", {"stock_name": "그 종목", "side": "BUY", "amount_krw": 500000})]))
        self.assertIn("어떤 종목", s.send("그 종목 사줘")[0])

    def test_llm_research_loop(self):
        llm = FakeLLM([("investigate", {"stock_name": "가상테마주", "question": "왜 올랐어?"}),
                       ("search_disclosure", {"code": "000000", "query": "공급계약"}),  # 잘못된 코드는 무시됨
                       ("get_news", {"code": "999003"}),
                       ("finish", {})])
        out = new_session(llm).send("가상테마주 왜 올랐어?")
        self.assertIn("요약입니다.", out[0])
        self.assertIn("search_disclosure → get_news", out[0])
        self.assertIn("공급계약", out[0])


if __name__ == "__main__":
    unittest.main()
