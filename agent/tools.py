"""에이전트 도구. 모든 호출은 tool_calls 테이블에 기록한다.

읽기·계산 도구는 LLM이 고를 수 있고(RESEARCH_TOOL_SPECS),
상태를 바꾸는 place_order·register_rule은 그래프의 승인 노드 뒤에서만 부른다.
"""
import functools

from .ledger import LedgerError
from .rag import since_date


class ToolError(Exception):
    pass


def logged(fn):
    @functools.wraps(fn)
    def wrapper(self, **kwargs):
        try:
            result = fn(self, **kwargs)
        except (ToolError, LedgerError) as e:
            self.ledger.log_tool(self.market.now, fn.__name__, kwargs, None, False, str(e))
            raise ToolError(str(e)) from e
        self.ledger.log_tool(self.market.now, fn.__name__, kwargs, result, True)
        return result
    return wrapper


class Tools:
    def __init__(self, market, ledger, rag):
        self.market = market
        self.ledger = ledger
        self.rag = rag
        self.s = market.settings

    # ---------- 읽기 ----------
    @logged
    def get_quote(self, code):
        if code not in self.market.stocks:
            raise ToolError(f"종목코드 {code}를 찾을 수 없습니다.")
        q = self.market.price_at_now(code)
        if q is None:
            raise ToolError(f"{self.market.name(code)}({code}) 시세를 받지 못했습니다.")
        return q

    @logged
    def search_disclosure(self, query="", code=None, days=None):
        since = since_date(self.market.today, days) if days else None
        hits = self.rag.search(query, code=code, since=since, k=3)
        return [{k: h[k] for k in ("rcept_no", "stock_code", "corp_name", "title", "report_type",
                                   "rcept_dt", "url", "body", "score")} for h in hits]

    @logged
    def get_news(self, code, days=None):
        days = days or self.s["risk"]["disclosure_lookback_days"]
        since = since_date(self.market.today, days)
        rows = [n for n in self.market.news
                if code in n["stock_codes"].split("|") and since <= n["published_at"][:10] and n["published_at"] <= self.market.now]
        rows.sort(key=lambda n: n["published_at"], reverse=True)
        return rows[:3]

    # ---------- 계산 ----------
    @logged
    def calc_quantity(self, amount, price):
        if amount <= 0 or price <= 0:
            raise ToolError("금액과 가격은 0보다 커야 합니다.")
        qty = amount // price
        return {"qty": qty, "amount": qty * price, "remainder": amount - qty * price}

    @logged
    def calc_weight(self, code, add_qty=0, price=None):
        holdings = self.ledger.holdings()
        total = self.ledger.cash()
        for c, h in holdings.items():
            total += h["qty"] * self.market.price_at_now(c)["price"]
        price = price or self.market.price_at_now(code)["price"]
        held = holdings.get(code, {"qty": 0})["qty"]
        return {"total_assets": total,
                "weight_now": round(held * price / total, 4),
                "weight_after": round((held + add_qty) * price / total, 4)}

    @logged
    def risk_check(self, code, side, qty, price):
        r = self.s["risk"]
        warnings, evidence = [], []
        if side == "BUY":
            amount = qty * price
            need = amount + int(amount * self.s["trade"]["fee_rate"])
            cash = self.ledger.cash()
            if need > cash:
                raise ToolError(f"예수금이 부족합니다 (필요 {need:,}원, 보유 {cash:,}원).")
            w = self.calc_weight(code=code, add_qty=qty, price=price)
            if w["weight_after"] > r["max_weight"]:
                warnings.append(f"주문 후 이 종목 비중이 {w['weight_after']:.1%}로, 한 종목 상한({r['max_weight']:.0%})을 넘습니다.")
            if self.market.stocks[code]["invest_warning"] == "Y":
                warnings.append("투자경고 종목으로 지정되어 있습니다.")
            since = since_date(self.market.today, r["disclosure_lookback_days"])
            for i in self.rag.filter(code=code, since=since, types=r["risk_report_types"]):
                d = self.rag.docs[i]
                evidence.append({"title": d["title"], "rcept_dt": d["rcept_dt"], "url": d["url"]})
                if d["report_type"] == "투자경고":
                    continue  # 위의 투자경고 경고와 같은 내용
                msg = f"최근 {r['disclosure_lookback_days']}일 안에 {d['report_type']} 공시가 있습니다 ({d['rcept_dt']})."
                f = d.get("figures") or {}
                if f.get("new_shares") and f.get("existing_shares"):
                    dil = f["new_shares"] / (f["existing_shares"] + f["new_shares"])
                    msg += f" 신주 {f['new_shares']:,}주, 희석률 약 {dil:.1%}."
                warnings.append(msg)
        return {"warnings": warnings, "evidence": evidence}

    # ---------- 주문서 ----------
    @logged
    def preview_order(self, code, side, qty, price, warnings, evidence, source="USER", rule_id=None):
        if qty <= 0:
            raise ToolError("주문 수량이 0주입니다.")
        order_id = self.ledger.create_order(self.market.now, code, side, qty, price, warnings, evidence,
                                            source, rule_id)
        amount = qty * price
        fee = int(amount * self.s["trade"]["fee_rate"])
        tax = int(amount * self.s["trade"]["sell_tax_rate"]) if side == "SELL" else 0
        return {"order_id": order_id, "amount": amount, "fee": fee, "tax": tax}

    # ---------- 상태 변경 (승인 뒤에만) ----------
    @logged
    def place_order(self, order_id, reason="", evidence=None):
        t = self.s["trade"]
        return self.ledger.fill_order(order_id, self.market.now, t["fee_rate"], t["sell_tax_rate"],
                                      reason, evidence or [])

    @logged
    def register_rule(self, code, rule_type, threshold_pct, base_price, sell_ratio):
        rule_id = self.ledger.add_rule(self.market.now, code, rule_type, threshold_pct, base_price, sell_ratio)
        return {"rule_id": rule_id}


# 원인 조사 루프에서 LLM이 고를 수 있는 도구 (Ollama tools 형식)
RESEARCH_TOOL_SPECS = [
    {"type": "function", "function": {
        "name": "get_quote", "description": "종목의 현재가와 전일 대비 등락률을 조회한다.",
        "parameters": {"type": "object", "properties": {"code": {"type": "string", "description": "6자리 종목코드"}},
                       "required": ["code"]}}},
    {"type": "function", "function": {
        "name": "search_disclosure", "description": "종목의 최근 공시를 검색한다 (유상증자, 전환사채, 공급계약 등).",
        "parameters": {"type": "object", "properties": {
            "code": {"type": "string", "description": "6자리 종목코드"},
            "query": {"type": "string", "description": "검색어"}}, "required": ["code", "query"]}}},
    {"type": "function", "function": {
        "name": "get_news", "description": "종목 관련 최근 뉴스 제목과 요약을 조회한다.",
        "parameters": {"type": "object", "properties": {"code": {"type": "string", "description": "6자리 종목코드"}},
                       "required": ["code"]}}},
    {"type": "function", "function": {
        "name": "finish", "description": "근거가 충분하거나 더 찾을 것이 없으면 조사를 끝낸다.",
        "parameters": {"type": "object", "properties": {}}}},
]
