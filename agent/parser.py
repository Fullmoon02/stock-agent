"""사용자 문장 해석.

LLM이 있으면 LLM이 행동 도구(request_order 등) 하나를 고르고,
종목·금액·수량·퍼센트 같은 숫자는 원문에서 다시 뽑아 검증한다 (원문 값 우선).
LLM이 없거나 실패하면 규칙 기반 해석만 쓴다.

intent 형식: {"type": order|rule|research|portfolio|briefing|smalltalk|clarify, ...}

일상 대화(smalltalk)는 종목명이나 주식 관련 말이 하나도 없을 때만 판단한다.
('SK하이닉스'의 '하이', '감사보고서'의 '감사'가 인사로 잘못 잡히지 않게)
"""
import re

UNITS = {"억": 10**8, "천만": 10**7, "백만": 10**6, "만": 10**4, None: 1}

BUY_RE = re.compile(r"사\s*줘|사\s*주세요|살래|사고\s*싶|매수|구매|담아")
SELL_RE = re.compile(r"팔아|팔래|팔고\s*싶|매도|정리해")
RESEARCH_RE = re.compile(r"왜|이유|원인|무슨\s*일|공시|뉴스|소식|알려\s*줘")
PORTFOLIO_RE = re.compile(r"잔고|보유|포트폴리오|계좌|내\s*주식|평가")
ALL_RE = re.compile(r"전부|전량|모두|다\s*팔")
BRIEF_RE = re.compile(r"브리핑|시장\s*(상황|어때|요약)|장\s*어때|오늘\s*(시장|장)|요약해")
# 주식 관련 말: 하나라도 있으면 일상 대화로 보지 않는다
STOCK_RE = re.compile(r"주식|종목|주가|시세|공시|뉴스|매수|매도|사\s*줘|팔아|잔고|계좌|보유|규칙|손절|익절|"
                      r"브리핑|시장|코스피|코스닥|%|\d+\s*(원|주|만)")
INTRO_RE = re.compile(r"뭘?\s*(할\s*수|해\s*줄\s*수|도와)|누구|소개|도움말|사용법|기능|help", re.I)
GREET_RE = re.compile(r"^\s*(안녕|ㅎㅇ|반가|하이(?!닉스)|hi\b|hello\b|헬로)", re.I)
THANKS_RE = re.compile(r"고마워|고맙|감사(합니다|해요|해|드려요)|땡큐|thanks?\b|ㄳ|ㄱㅅ", re.I)
CHAT_RE = re.compile(r"머\s*해|뭐\s*해|뭐\s*함|뭐\s*하냐|심심|기분|힘들|우울|피곤|졸려|잘\s*지내|밥\s*먹었|"
                     r"오늘\s*어때|날씨|주말|ㅋㅋ|ㅎㅎ")


def _amount(text):
    t = text.replace(",", "").replace(" ", "")
    m = re.search(r"(\d+(?:\.\d+)?)(억|천만|백만|만)?(?:원|어치)", t)
    return int(float(m.group(1)) * UNITS[m.group(2)]) if m else None


def _qty(text):
    m = re.search(r"(\d+)\s*주(?![식문가])", text)
    return int(m.group(1)) if m else None


def _percents(text):
    return [float(p) for p in re.findall(r"([+-]?\d+(?:\.\d+)?)\s*%", text)]


def _rule_fields(text):
    """'-5%면 절반 팔아줘' → (STOP_LOSS, -5.0, 0.5). 규칙 문장이 아니면 None."""
    ps = _percents(text)
    if not ps or "면" not in text or not SELL_RE.search(text):
        return None
    th = ps[0]
    if re.search(r"떨어|하락|빠지|손절", text) or th < 0:
        th = -abs(th)
    elif re.search(r"오르|상승|익절", text) or th > 0:
        th = abs(th)
    ratio = None
    if re.search(r"절반|반만|반을", text):
        ratio = 0.5
    elif ALL_RE.search(text):
        ratio = 1.0
    elif len(ps) >= 2:
        ratio = abs(ps[1]) / 100
    return ("STOP_LOSS" if th < 0 else "TAKE_PROFIT", th, ratio)


def rule_parse(text, market):
    codes = market.find_codes(text)
    code = codes[0] if len(codes) == 1 else None
    base = {"code": code, "ambiguous": len(codes) > 1}
    if not codes and BRIEF_RE.search(text):
        return {"type": "briefing"}
    small = not codes and not STOCK_RE.search(text)
    if small and INTRO_RE.search(text):
        return {"type": "clarify", "intro": True}
    if small and THANKS_RE.search(text):
        return {"type": "smalltalk", "kind": "thanks"}
    if small and GREET_RE.search(text):
        return {"type": "smalltalk", "kind": "greet"}
    if small and CHAT_RE.search(text):
        return {"type": "smalltalk", "kind": "chat"}
    rf = _rule_fields(text)
    if rf:
        return {**base, "type": "rule", "rule_type": rf[0], "threshold_pct": rf[1], "sell_ratio": rf[2]}
    if PORTFOLIO_RE.search(text) and not codes:
        return {"type": "portfolio"}
    if RESEARCH_RE.search(text) and not (BUY_RE.search(text) or SELL_RE.search(text)):
        return {**base, "type": "research", "question": text}
    if BUY_RE.search(text) or SELL_RE.search(text):
        side = "SELL" if SELL_RE.search(text) else "BUY"
        return {**base, "type": "order", "side": side, "amount": _amount(text), "qty": _qty(text),
                "all": bool(side == "SELL" and ALL_RE.search(text))}
    if PORTFOLIO_RE.search(text):
        return {"type": "portfolio"}
    if small:  # 주식과 관계없는 문장 → 일상 대화로 짧게 답하고 할 수 있는 일을 안내
        return {"type": "smalltalk", "kind": "other"}
    return {"type": "clarify"}


# ---------- LLM 해석 ----------
ACTION_TOOL_SPECS = [
    {"type": "function", "function": {
        "name": "request_order", "description": "종목을 사거나 파는 주문서를 만든다.",
        "parameters": {"type": "object", "properties": {
            "stock_name": {"type": "string", "description": "종목명"},
            "side": {"type": "string", "enum": ["BUY", "SELL"]},
            "amount_krw": {"type": "integer", "description": "주문 금액(원). 50만원이면 500000"},
            "quantity": {"type": "integer", "description": "주문 수량(주)"},
            "sell_all": {"type": "boolean", "description": "보유 수량 전부 매도"}},
            "required": ["stock_name", "side"]}}},
    {"type": "function", "function": {
        "name": "request_rule", "description": "손절·익절 규칙을 등록한다. 예: -5%면 절반 팔아줘",
        "parameters": {"type": "object", "properties": {
            "stock_name": {"type": "string"},
            "threshold_pct": {"type": "number", "description": "손절은 음수(-5), 익절은 양수(10)"},
            "sell_ratio": {"type": "number", "description": "팔 비율 0~1. 절반이면 0.5"}},
            "required": ["stock_name", "threshold_pct"]}}},
    {"type": "function", "function": {
        "name": "investigate", "description": "종목의 주가 변동 원인, 공시, 뉴스를 조사한다.",
        "parameters": {"type": "object", "properties": {
            "stock_name": {"type": "string"}, "question": {"type": "string"}}, "required": ["question"]}}},
    {"type": "function", "function": {
        "name": "show_portfolio", "description": "보유 종목, 예수금, 손익, 등록된 규칙을 보여준다.",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "ask_user", "description": "종목이나 금액처럼 꼭 필요한 정보가 없으면 되묻는다.",
        "parameters": {"type": "object", "properties": {"question": {"type": "string"}}, "required": ["question"]}}},
]

PARSE_SYSTEM = (
    "너는 모의 주식 매매 비서의 요청 해석기다. 사용자 문장을 읽고 도구 하나를 골라 호출한다.\n"
    "- 종목명은 사용자가 말한 그대로 쓴다. '그 종목'처럼 종목을 알 수 없으면 ask_user를 호출한다.\n"
    "- 금액은 원 단위 정수로 바꾼다 (50만원 → 500000).\n"
    "- 매수·매도를 추천하지 않는다."
)

_TYPE = {"request_order": "order", "request_rule": "rule", "investigate": "research",
         "show_portfolio": "portfolio", "ask_user": "clarify"}


def llm_parse(text, market, llm):
    out = llm.chat([{"role": "system", "content": PARSE_SYSTEM}, {"role": "user", "content": text}],
                   tools=ACTION_TOOL_SPECS, max_tokens=128)
    if not out["tool_calls"]:
        return None
    call = out["tool_calls"][0]
    a = call["arguments"]
    t = _TYPE.get(call["name"])
    if t is None:
        return None
    codes = market.find_codes(a.get("stock_name", ""))
    it = {"type": t, "code": codes[0] if len(codes) == 1 else None}
    if t == "order":
        it.update(side=a.get("side") if a.get("side") in ("BUY", "SELL") else None,
                  amount=a.get("amount_krw"), qty=a.get("quantity"), all=bool(a.get("sell_all")))
    elif t == "rule":
        th = a.get("threshold_pct")
        it.update(threshold_pct=th, sell_ratio=a.get("sell_ratio"),
                  rule_type=None if th is None else ("STOP_LOSS" if th < 0 else "TAKE_PROFIT"))
    elif t == "research":
        it["question"] = a.get("question") or text
    elif t == "clarify":
        it["question"] = a.get("question")
    return it


def parse_intent(text, market, llm=None):
    rule = rule_parse(text, market)
    if llm is None or rule["type"] in ("briefing", "smalltalk") or rule.get("intro"):  # 해석에 LLM이 필요 없음
        return {**rule, "parser": "rule"}
    try:
        it = llm_parse(text, market, llm)
    except Exception as e:
        print(f"[LLM] 해석 실패, 규칙 기반으로 처리: {e}")
        it = None
    if it is None:
        return {**rule, "parser": "rule"}
    if rule["type"] == "rule" and it["type"] != "rule":
        it = {"type": "rule"}  # '%'+'면'+'팔' 은 규칙 문장이 확실하다
    # 원문에서 뽑은 값이 있으면 그것을 쓴다 (LLM이 숫자를 잘못 옮기는 것을 막음)
    for k in ("code", "ambiguous", "side", "amount", "qty", "all", "rule_type", "threshold_pct", "sell_ratio"):
        if rule.get(k) not in (None, False):
            it[k] = rule[k]
    if it["type"] == "research":
        it.setdefault("question", text)
    return {**it, "parser": "llm"}
