"""가상 장부 (SQLite). 실계좌와 연결하지 않는다.

예수금(account), 보유 종목(holdings), 주문서(orders), 체결(fills), 매매 일지(journal),
손절·익절 규칙(rules), 실행 기록(tool_calls)을 저장한다. 스키마는 data/schema.sql.

안전장치
- 체결(fill_order)은 PENDING 주문서만, 한 트랜잭션으로 처리하고 실패하면 전부 되돌린다.
- DB 트리거가 APPROVED가 아닌 주문의 체결 행 추가를 막는다 (코드에 버그가 있어도 한 번 더 막음).
- CHECK 제약이 예수금·보유 수량이 음수가 되는 것을 막는다.

Gradio는 여러 스레드에서 부를 수 있으므로 모든 접근을 RLock으로 감싼다.
"""
import json
import sqlite3
import threading
from pathlib import Path

from .data import DATA_DIR


class LedgerError(Exception):
    """장부 규칙 위반 (대기 중이 아닌 주문 체결, 보유 수량 초과 매도, 예수금 부족 등)."""
    pass


class Ledger:
    def __init__(self, path, portfolio, now):
        """장부를 새로 만들고 초기 포트폴리오로 채운다.

        path가 파일이면 기존 파일을 지우고 다시 만든다 (시연은 매번 같은 상태에서 시작).
        테스트는 ':memory:'를 넘겨 파일을 만들지 않는다.
        """
        if path != ":memory:" and Path(path).exists():
            Path(path).unlink()  # 시연은 매번 초기 포트폴리오에서 시작
        # check_same_thread=False: Gradio 작업 스레드에서도 같은 연결을 쓴다 (대신 lock으로 직렬화)
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.lock = threading.RLock()
        with open(DATA_DIR / "schema.sql", encoding="utf-8") as f:
            self.db.executescript(f.read())
        with self.db:
            self.db.execute("INSERT INTO account VALUES (1, ?, ?)", (portfolio["cash"], now))
            for h in portfolio["holdings"]:
                self.db.execute(
                    "INSERT INTO holdings VALUES (?, ?, ?, ?)",
                    (h["code"], h["qty"], h["avg_price"], now),
                )

    def _q(self, sql, args=()):
        """조회 쿼리를 실행하고 행들을 dict 목록으로 돌려준다."""
        with self.lock:
            return [dict(r) for r in self.db.execute(sql, args).fetchall()]

    # ---- 조회 ----
    def cash(self):
        """예수금 (원)."""
        return self._q("SELECT cash FROM account WHERE id = 1")[0]["cash"]

    def holdings(self):
        """보유 종목 {종목코드: {code, qty, avg_price, updated_at}}. 전부 판 종목(qty 0)은 빼고 돌려준다."""
        return {r["code"]: r for r in self._q("SELECT * FROM holdings WHERE qty > 0 ORDER BY code")}

    def order(self, order_id):
        """주문서 한 건. 없으면 None."""
        rows = self._q("SELECT * FROM orders WHERE order_id = ?", (order_id,))
        return rows[0] if rows else None

    def orders(self, limit=20):
        """최근 주문서 (최신이 앞)."""
        return self._q("SELECT * FROM orders ORDER BY order_id DESC LIMIT ?", (limit,))

    def fills(self):
        """체결 내역 (오래된 것이 앞)."""
        return self._q("SELECT * FROM fills ORDER BY fill_id")

    def rules(self, active_only=False):
        """손절·익절 규칙. active_only면 아직 발동하지 않은 규칙만."""
        sql = "SELECT * FROM rules" + (" WHERE active = 1" if active_only else "") + " ORDER BY rule_id"
        return self._q(sql)

    def tool_calls(self, limit=50):
        """실행 기록 (최신이 앞). 화면의 실행 기록 3탭이 이것을 나눠 보여 준다."""
        return self._q("SELECT * FROM tool_calls ORDER BY call_id DESC LIMIT ?", (limit,))

    def journal(self):
        """매매 일지: 체결마다 이유와 근거 공시."""
        return self._q("SELECT * FROM journal ORDER BY journal_id")

    # ---- 기록 ----
    def log_tool(self, now, name, args, result, ok, error=None):
        """실행 기록 한 줄.

        도구 호출(get_quote 등)뿐 아니라 요청 해석, 조사 도구 선택, 그래프 노드('node:이름')도 여기에 남긴다.
        args·result는 JSON 문자열로 저장한다 (한글 그대로, 직렬화할 수 없는 값은 문자열로).
        """
        with self.lock, self.db:
            self.db.execute(
                "INSERT INTO tool_calls (called_at, tool_name, args, result, ok, error) VALUES (?, ?, ?, ?, ?, ?)",
                (now, name, json.dumps(args, ensure_ascii=False, default=str),
                 json.dumps(result, ensure_ascii=False, default=str) if result is not None else None,
                 1 if ok else 0, error),
            )

    def create_order(self, now, code, side, qty, price, warnings, evidence, source, rule_id=None):
        """주문서를 PENDING 상태로 만든다. 체결은 하지 않는다. 새 주문서 번호를 돌려준다.

        source: USER(채팅·보고서 선택), RULE(손절·익절 규칙 발동) 등
        """
        with self.lock, self.db:
            cur = self.db.execute(
                "INSERT INTO orders (code, side, qty, price, amount, warnings, evidence, source, rule_id, created_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (code, side, qty, price, qty * price,
                 json.dumps(warnings, ensure_ascii=False), json.dumps(evidence, ensure_ascii=False),
                 source, rule_id, now),
            )
            return cur.lastrowid

    def reject_order(self, order_id, now):
        """거절: PENDING인 주문서만 REJECTED로 바꾼다 (이미 처리된 주문서는 그대로)."""
        with self.lock, self.db:
            self.db.execute(
                "UPDATE orders SET status = 'REJECTED', decided_at = ? WHERE order_id = ? AND status = 'PENDING'",
                (now, order_id),
            )

    def fill_order(self, order_id, now, fee_rate, tax_rate, reason, evidence):
        """승인된 주문을 체결한다. 하나라도 어긋나면 전부 되돌리고 FAILED로 남긴다.

        순서 (한 트랜잭션):
        1. 주문서 APPROVED  2. 체결 행 추가 (트리거가 APPROVED인지 확인)
        3. 보유 수량·평단가 갱신  4. 예수금 갱신 (CHECK가 음수를 막음)
        5. 주문서 FILLED  6. 매매 일지에 이유와 근거
        PENDING이 아닌 주문서는 체결하지 않으므로, 같은 주문서를 두 번 승인해도 체결은 한 번이다.
        """
        with self.lock:
            o = self.order(order_id)
            if o is None or o["status"] != "PENDING":
                raise LedgerError("대기 중인 주문서가 아닙니다.")
            if o["amount"] != o["qty"] * o["price"]:
                raise LedgerError("주문서 금액이 수량 × 가격과 다릅니다.")
            amount = o["amount"]
            fee = int(amount * fee_rate)                              # 수수료: 매수·매도 모두, 원 단위 내림
            tax = int(amount * tax_rate) if o["side"] == "SELL" else 0  # 거래세: 매도만
            try:
                with self.db:
                    self.db.execute(
                        "UPDATE orders SET status = 'APPROVED', decided_at = ? WHERE order_id = ?", (now, order_id))
                    cur = self.db.execute(
                        "INSERT INTO fills (order_id, price, qty, fee, tax, filled_at) VALUES (?, ?, ?, ?, ?, ?)",
                        (order_id, o["price"], o["qty"], fee, tax, now))
                    fill_id = cur.lastrowid
                    held = self.db.execute("SELECT qty, avg_price FROM holdings WHERE code = ?", (o["code"],)).fetchone()
                    if o["side"] == "BUY":
                        cash_delta = -(amount + fee)
                        if held:
                            # 평단가 = (기존 수량 × 기존 평단 + 이번 매수 금액) ÷ 합친 수량
                            q = held["qty"] + o["qty"]
                            avg = (held["qty"] * held["avg_price"] + amount) / q
                            self.db.execute("UPDATE holdings SET qty = ?, avg_price = ?, updated_at = ? WHERE code = ?",
                                            (q, avg, now, o["code"]))
                        else:
                            self.db.execute("INSERT INTO holdings VALUES (?, ?, ?, ?)", (o["code"], o["qty"], o["price"], now))
                    else:
                        if not held or held["qty"] < o["qty"]:
                            raise LedgerError("보유 수량보다 많이 팔 수 없습니다.")
                        cash_delta = amount - fee - tax
                        # 매도는 평단가를 바꾸지 않는다
                        self.db.execute("UPDATE holdings SET qty = qty - ?, updated_at = ? WHERE code = ?",
                                        (o["qty"], now, o["code"]))
                    # CHECK (cash >= 0) 이 예수금 부족을 막는다
                    self.db.execute("UPDATE account SET cash = cash + ?, updated_at = ? WHERE id = 1", (cash_delta, now))
                    self.db.execute("UPDATE orders SET status = 'FILLED' WHERE order_id = ?", (order_id,))
                    self.db.execute(
                        "INSERT INTO journal (fill_id, reason, evidence, price, created_at) VALUES (?, ?, ?, ?, ?)",
                        (fill_id, reason, json.dumps(evidence, ensure_ascii=False), o["price"], now))
            except (sqlite3.IntegrityError, LedgerError) as e:
                # 위 트랜잭션은 이미 되돌려졌다. 실패 사실만 따로 남긴다
                with self.db:
                    self.db.execute("UPDATE orders SET status = 'FAILED', decided_at = ? WHERE order_id = ?",
                                    (now, order_id))
                msg = "예수금이 부족합니다." if "CHECK" in str(e) else str(e)
                raise LedgerError(msg) from e
            return {"order_id": order_id, "fill_id": fill_id, "side": o["side"], "code": o["code"],
                    "qty": o["qty"], "price": o["price"], "amount": amount, "fee": fee, "tax": tax,
                    "cash_after": self.cash()}

    def add_rule(self, now, code, rule_type, threshold_pct, base_price, sell_ratio):
        """손절·익절 규칙을 활성 상태로 저장하고 규칙 번호를 돌려준다."""
        with self.lock, self.db:
            cur = self.db.execute(
                "INSERT INTO rules (code, rule_type, threshold_pct, base_price, sell_ratio, created_at)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                (code, rule_type, threshold_pct, base_price, sell_ratio, now))
            return cur.lastrowid

    def trigger_rule(self, rule_id, now):
        """발동한 규칙을 비활성화한다. 같은 규칙이 매도 주문서를 계속 만들지 않게."""
        with self.lock, self.db:
            self.db.execute("UPDATE rules SET active = 0, triggered_at = ? WHERE rule_id = ?", (now, rule_id))
