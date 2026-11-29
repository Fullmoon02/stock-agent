"""가상 장부 (SQLite). 실계좌와 연결하지 않는다."""
import json
import sqlite3
import threading
from pathlib import Path

from .data import DATA_DIR


class LedgerError(Exception):
    pass


class Ledger:
    def __init__(self, path, portfolio, now):
        if path != ":memory:" and Path(path).exists():
            Path(path).unlink()  # 시연은 매번 초기 포트폴리오에서 시작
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
        with self.lock:
            return [dict(r) for r in self.db.execute(sql, args).fetchall()]

    # ---- 조회 ----
    def cash(self):
        return self._q("SELECT cash FROM account WHERE id = 1")[0]["cash"]

    def holdings(self):
        return {r["code"]: r for r in self._q("SELECT * FROM holdings WHERE qty > 0 ORDER BY code")}

    def order(self, order_id):
        rows = self._q("SELECT * FROM orders WHERE order_id = ?", (order_id,))
        return rows[0] if rows else None

    def orders(self, limit=20):
        return self._q("SELECT * FROM orders ORDER BY order_id DESC LIMIT ?", (limit,))

    def fills(self):
        return self._q("SELECT * FROM fills ORDER BY fill_id")

    def rules(self, active_only=False):
        sql = "SELECT * FROM rules" + (" WHERE active = 1" if active_only else "") + " ORDER BY rule_id"
        return self._q(sql)

    def tool_calls(self, limit=50):
        return self._q("SELECT * FROM tool_calls ORDER BY call_id DESC LIMIT ?", (limit,))

    def journal(self):
        return self._q("SELECT * FROM journal ORDER BY journal_id")

    # ---- 기록 ----
    def log_tool(self, now, name, args, result, ok, error=None):
        with self.lock, self.db:
            self.db.execute(
                "INSERT INTO tool_calls (called_at, tool_name, args, result, ok, error) VALUES (?, ?, ?, ?, ?, ?)",
                (now, name, json.dumps(args, ensure_ascii=False, default=str),
                 json.dumps(result, ensure_ascii=False, default=str) if result is not None else None,
                 1 if ok else 0, error),
            )

    def create_order(self, now, code, side, qty, price, warnings, evidence, source, rule_id=None):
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
        with self.lock, self.db:
            self.db.execute(
                "UPDATE orders SET status = 'REJECTED', decided_at = ? WHERE order_id = ? AND status = 'PENDING'",
                (now, order_id),
            )

    def fill_order(self, order_id, now, fee_rate, tax_rate, reason, evidence):
        """승인된 주문을 체결한다. 하나라도 어긋나면 전부 되돌리고 FAILED로 남긴다."""
        with self.lock:
            o = self.order(order_id)
            if o is None or o["status"] != "PENDING":
                raise LedgerError("대기 중인 주문서가 아닙니다.")
            if o["amount"] != o["qty"] * o["price"]:
                raise LedgerError("주문서 금액이 수량 × 가격과 다릅니다.")
            amount = o["amount"]
            fee = int(amount * fee_rate)
            tax = int(amount * tax_rate) if o["side"] == "SELL" else 0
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
                        self.db.execute("UPDATE holdings SET qty = qty - ?, updated_at = ? WHERE code = ?",
                                        (o["qty"], now, o["code"]))
                    # CHECK (cash >= 0) 이 예수금 부족을 막는다
                    self.db.execute("UPDATE account SET cash = cash + ?, updated_at = ? WHERE id = 1", (cash_delta, now))
                    self.db.execute("UPDATE orders SET status = 'FILLED' WHERE order_id = ?", (order_id,))
                    self.db.execute(
                        "INSERT INTO journal (fill_id, reason, evidence, price, created_at) VALUES (?, ?, ?, ?, ?)",
                        (fill_id, reason, json.dumps(evidence, ensure_ascii=False), o["price"], now))
            except (sqlite3.IntegrityError, LedgerError) as e:
                with self.db:
                    self.db.execute("UPDATE orders SET status = 'FAILED', decided_at = ? WHERE order_id = ?",
                                    (now, order_id))
                msg = "예수금이 부족합니다." if "CHECK" in str(e) else str(e)
                raise LedgerError(msg) from e
            return {"order_id": order_id, "fill_id": fill_id, "side": o["side"], "code": o["code"],
                    "qty": o["qty"], "price": o["price"], "amount": amount, "fee": fee, "tax": tax,
                    "cash_after": self.cash()}

    def add_rule(self, now, code, rule_type, threshold_pct, base_price, sell_ratio):
        with self.lock, self.db:
            cur = self.db.execute(
                "INSERT INTO rules (code, rule_type, threshold_pct, base_price, sell_ratio, created_at)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                (code, rule_type, threshold_pct, base_price, sell_ratio, now))
            return cur.lastrowid

    def trigger_rule(self, rule_id, now):
        with self.lock, self.db:
            self.db.execute("UPDATE rules SET active = 0, triggered_at = ? WHERE rule_id = ?", (now, rule_id))
