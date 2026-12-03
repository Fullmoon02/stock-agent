"""에이전트 도구. 모든 호출은 tool_calls 테이블에 기록한다.

읽기·계산 도구는 LLM이 고를 수 있고(RESEARCH_TOOL_SPECS),
상태를 바꾸는 place_order·register_rule은 그래프의 승인 노드 뒤에서만 부른다.

도구 목록
- 읽기  : get_quote(시세), search_disclosure(공시 RAG), get_news(뉴스)
- 계산  : calc_quantity(금액 → 수량), calc_weight(비중), risk_check(위험 점검)
- 주문서: preview_order (PENDING 주문서 생성, 체결 아님)
- 변경  : place_order(모의 체결), register_rule(규칙 등록) — 승인 뒤 execute 노드에서만

도구는 키워드 인자로만 부른다 (LLM이 넘긴 인자 dict를 그대로 풀어 넣기 위해).
실패는 ToolError로 올리고, 호출한 노드가 사용자에게 안내 문장으로 바꾼다.
"""
import functools

from .ledger import LedgerError
from .rag import since_date


class ToolError(Exception):
    """도구 실패. 메시지는 그대로 사용자 안내에 쓴다."""
    pass


def logged(fn):
    """도구 호출을 실행 기록에 남기는 데코레이터.

    성공하면 결과를, 실패하면 오류 메시지를 남긴다.
    장부 오류(LedgerError)도 ToolError로 바꿔, 그래프는 ToolError 하나만 처리하면 되게 한다.
    """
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
    """도구 모음. 시세·설정은 market, 장부는 ledger, 공시 검색은 rag를 쓴다."""

    def __init__(self, market, ledger, rag):
        self.market = market
        self.ledger = ledger
        self.rag = rag
        self.s = market.settings

    # ---------- 읽기 ----------
    @logged
    def get_quote(self, code):
        """현재 모의 시각의 시세. 목록에 없는 종목이나 시세가 없는 종목은 오류 (가격을 추측하지 않음)."""
        if code not in self.market.stocks:
            raise ToolError(f"종목코드 {code}를 찾을 수 없습니다.")
        q = self.market.price_at_now(code)
        if q is None:
            raise ToolError(f"{self.market.name(code)}({code}) 시세를 받지 못했습니다.")
        return q

    @logged
    def search_disclosure(self, query="", code=None, days=None):
        """공시 RAG 검색: 종목·최근 days일·발표 시각 조건으로 거른 뒤 검색어와 비슷한 순으로 3건."""
        since = since_date(self.market.today, days) if days else None
        # 현재 모의 시각까지 발표된 공시만 (미래 공시를 근거로 쓰지 않게)
        hits = self.rag.search(query, code=code, since=since, k=3, until=self.market.now)
        # 기록과 화면에 필요한 필드만 (figures 같은 내부 수치는 빼고 유사도 점수는 넣음)
        return [{k: h[k] for k in ("rcept_no", "stock_code", "corp_name", "title", "report_type",
                                   "rcept_dt", "published_at", "url", "body", "score")} for h in hits]

    @logged
    def get_news(self, code, days=None):
        """종목 뉴스: 그 종목이 걸린 기사 중 최근 days일(기본 30일), 게시 시각이 모의 시각 이전인 것 최신순 3건.

        뉴스는 RAG에 넣지 않고 종목코드로만 찾는다. 시장 전체 기사(종목 빈칸)는 걸리지 않는다.
        """
        days = days or self.s["risk"]["disclosure_lookback_days"]
        since = since_date(self.market.today, days)
        rows = [n for n in self.market.news
                if code in n["stock_codes"].split("|") and since <= n["published_at"][:10] and n["published_at"] <= self.market.now]
        rows.sort(key=lambda n: n["published_at"], reverse=True)
        return rows[:3]

    # ---------- 계산 ----------
    @logged
    def calc_quantity(self, amount, price):
        """금액으로 살 수 있는 수량 (내림). 쓰는 금액과 남는 돈도 함께."""
        if amount <= 0 or price <= 0:
            raise ToolError("금액과 가격은 0보다 커야 합니다.")
        qty = amount // price
        return {"qty": qty, "amount": qty * price, "remainder": amount - qty * price}

    @logged
    def calc_weight(self, code, add_qty=0, price=None):
        """종목 비중 = 종목 평가액 ÷ 총자산(예수금 포함). 주문 후 비중은 add_qty를 더해 계산한다.

        매수해도 총자산은 거의 그대로(예수금이 주식으로 바뀜)이므로 총자산은 지금 값을 쓴다.
        """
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
        """주문 전 위험 점검. 경고 문장 목록과 근거 공시 목록을 돌려준다.

        매수일 때만 본다 (매도는 위험을 줄이는 방향이므로 경고하지 않음).
        - 예수금 부족: 경고가 아니라 오류 → 주문서를 만들지 않음
        - 주문 후 비중이 한도(max_weight, 30%)를 넘음
        - 투자경고 종목
        - 최근 30일 위험 공시 (유상증자·전환사채·신주인수권부사채·투자경고). 신주가 있으면 희석률
        위험 공시는 RAG 유사도가 아니라 필터로 찾는다 (빠짐없이 정확해야 하므로).
        """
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
            for i in self.rag.filter(code=code, since=since, types=r["risk_report_types"], until=self.market.now):
                d = self.rag.docs[i]
                evidence.append({"title": d["title"], "rcept_dt": d["rcept_dt"], "url": d["url"]})
                if d["report_type"] == "투자경고":
                    continue  # 위의 투자경고 경고와 같은 내용
                msg = f"최근 {r['disclosure_lookback_days']}일 안에 {d['report_type']} 공시가 있습니다 ({d['rcept_dt']})."
                f = d.get("figures") or {}
                if f.get("new_shares") and f.get("existing_shares"):
                    # 희석률 = 신주 ÷ (기존 발행주식 + 신주)
                    dil = f["new_shares"] / (f["existing_shares"] + f["new_shares"])
                    msg += f" 신주 {f['new_shares']:,}주, 희석률 약 {dil:.1%}."
                warnings.append(msg)
        return {"warnings": warnings, "evidence": evidence}

    # ---------- 주문서 ----------
    @logged
    def preview_order(self, code, side, qty, price, warnings, evidence, source="USER", rule_id=None):
        """주문서를 PENDING으로 장부에 만들고 금액·수수료·거래세를 계산한다. 체결은 하지 않는다."""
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
        """모의 체결. 그래프의 execute 노드(승인 뒤)에서만 부른다. LLM 도구 명세에는 없다."""
        t = self.s["trade"]
        return self.ledger.fill_order(order_id, self.market.now, t["fee_rate"], t["sell_tax_rate"],
                                      reason, evidence or [])

    @logged
    def register_rule(self, code, rule_type, threshold_pct, base_price, sell_ratio):
        """손절·익절 규칙 등록. execute 노드(등록 승인 뒤)에서만 부른다."""
        rule_id = self.ledger.add_rule(self.market.now, code, rule_type, threshold_pct, base_price, sell_ratio)
        return {"rule_id": rule_id}


# 원인 조사 루프에서 LLM이 고를 수 있는 도구 (Ollama tools 형식)
# 읽기 도구와 finish만 있다. 모델이 고른 인자 중 종목코드는 그래프가 계획 값으로 고정한다.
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
