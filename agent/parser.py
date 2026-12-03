"""사용자 문장 해석.

LLM이 있으면 LLM이 행동 도구(request_order 등) 하나를 고르고,
종목·금액·수량·퍼센트 같은 숫자는 원문에서 다시 뽑아 검증한다 (원문 값 우선).
LLM이 없거나 실패하면 규칙 기반 해석만 쓴다.

intent 형식: {"type": order|estimate|rule|research|portfolio|briefing|smalltalk|clarify, ...}
- estimate: 주문 없이 "금액으로 몇 주인지" 계산만 (주문서를 만들지 않음)

parse_intent는 해석 과정(trace)도 함께 돌려준다: 누가 해석했는지(LLM/규칙), 모델이 고른 도구와 인자,
코드가 원문 기준으로 고친 값, LLM 응답 시간. 화면의 실행 기록에 그대로 보여 준다.

일상 대화(smalltalk)는 종목명이나 주식 관련 말이 하나도 없을 때만 판단한다.
('SK하이닉스'의 '하이', '감사보고서'의 '감사'가 인사로 잘못 잡히지 않게)

처리 순서
1. rule_parse: 정규식으로 의도와 값을 뽑는다 (항상 실행, LLM 결과 검증에도 씀)
2. llm_parse : LLM이 ACTION_TOOL_SPECS 중 도구 하나를 고른다
3. parse_intent: 두 결과를 합친다. 문장 유형이 확실한 경우와 원문에 있는 값은 규칙 결과를 따른다
"""
import re
import time

# 금액 단위 ("50만원" → 500000). None은 단위 없음
UNITS = {"억": 10**8, "천만": 10**7, "백만": 10**6, "만": 10**4, None: 1}

# ---------- 문장 유형을 알아보는 정규식 ----------
BUY_RE = re.compile(r"사\s*줘|사\s*주세요|살래|사고\s*싶|매수|구매|담아")
SELL_RE = re.compile(r"팔아|팔래|팔고\s*싶|매도|정리해")
RESEARCH_RE = re.compile(r"왜|이유|원인|무슨\s*일|공시|뉴스|소식|알려\s*줘")
PORTFOLIO_RE = re.compile(r"잔고|보유|포트폴리오|계좌|내\s*주식|평가")
ALL_RE = re.compile(r"전부|전량|모두|다\s*팔")
# 주문 없이 계산만: "몇 주", "계산만", "주문은 하지 말고"
ESTIMATE_RE = re.compile(r"몇\s*주|계산만|계산해|주문(은|는)?\s*(하지|말)|사지\s*(는\s*)?말고")
# 보유 종목에 무슨 일이 있었는지 → 보유 종목 변화 브리핑
HOLDING_NEWS_RE = re.compile(r"(보유|내)\s*(종목|주식).*(무슨\s*일|어떻게\s*됐|변화|있었)")
BRIEF_RE = re.compile(r"브리핑|시장\s*(상황|어때|요약)|장\s*어때|오늘\s*(시장|장)|요약해")
# 주식 관련 말: 하나라도 있으면 일상 대화로 보지 않는다
STOCK_RE = re.compile(r"주식|종목|주가|시세|공시|뉴스|매수|매도|사\s*줘|팔아|잔고|계좌|보유|규칙|손절|익절|"
                      r"브리핑|시장|코스피|코스닥|%|\d+\s*(원|주|만)")
# 일상 대화 종류: 소개 요청, 인사, 감사, 잡담
INTRO_RE = re.compile(r"뭘?\s*(할\s*수|해\s*줄\s*수|도와)|누구|소개|도움말|사용법|기능|help", re.I)
GREET_RE = re.compile(r"^\s*(안녕|ㅎㅇ|반가|하이(?!닉스)|hi\b|hello\b|헬로)", re.I)
THANKS_RE = re.compile(r"고마워|고맙|감사(합니다|해요|해|드려요)|땡큐|thanks?\b|ㄳ|ㄱㅅ", re.I)
CHAT_RE = re.compile(r"머\s*해|뭐\s*해|뭐\s*함|뭐\s*하냐|심심|기분|힘들|우울|피곤|졸려|잘\s*지내|밥\s*먹었|"
                     r"오늘\s*어때|날씨|주말|ㅋㅋ|ㅎㅎ")


def _amount(text):
    """금액 뽑기: '50만원어치' → 500000, '1.5억원' → 150000000. 숫자 뒤에 '원'이나 '어치'가 있어야 한다."""
    t = text.replace(",", "").replace(" ", "")
    m = re.search(r"(\d+(?:\.\d+)?)(억|천만|백만|만)?(?:원|어치)", t)
    return int(float(m.group(1)) * UNITS[m.group(2)]) if m else None


def _qty(text):
    """수량 뽑기: '10주' → 10. '주식', '주문', '주가'의 '주'는 수량으로 보지 않는다."""
    m = re.search(r"(\d+)\s*주(?![식문가])", text)
    return int(m.group(1)) if m else None


def _percents(text):
    """문장 안의 퍼센트 값들: '-5%면 30% 팔아' → [-5.0, 30.0]."""
    return [float(p) for p in re.findall(r"([+-]?\d+(?:\.\d+)?)\s*%", text)]


def _rule_fields(text):
    """'-5%면 절반 팔아줘' → (STOP_LOSS, -5.0, 0.5). 규칙 문장이 아니면 None.

    규칙 문장 = 퍼센트 + '면' + 팔다. 비율을 못 찾으면 None으로 두고 그래프가 되묻는다.
    """
    ps = _percents(text)
    if not ps or "면" not in text or not SELL_RE.search(text):
        return None
    th = ps[0]
    # 부호가 없어도 말로 방향을 정한다: '5% 떨어지면' → -5, '10% 오르면' → +10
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
        ratio = abs(ps[1]) / 100  # 두 번째 퍼센트가 파는 비율 ('-5%면 30% 팔아')
    return ("STOP_LOSS" if th < 0 else "TAKE_PROFIT", th, ratio)


def rule_parse(text, market):
    """정규식 기반 해석. LLM이 없을 때의 해석이자, LLM 결과를 검증하는 기준이다.

    위에서부터 먼저 맞는 것을 고른다. 순서가 곧 우선순위다.
    (예: '계산만'이 있으면 '사줘'가 있어도 주문이 아니라 수량 계산)
    """
    codes = market.find_codes(text)
    code = codes[0] if len(codes) == 1 else None
    base = {"code": code, "ambiguous": len(codes) > 1}  # 여러 종목이면 code 없이 ambiguous → 되묻기
    if not codes and (BRIEF_RE.search(text) or HOLDING_NEWS_RE.search(text)):
        return {"type": "briefing"}
    # 종목명도 주식 관련 말도 없을 때만 일상 대화 후보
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
    if ESTIMATE_RE.search(text) and (_amount(text) or "몇" in text):
        return {**base, "type": "estimate", "amount": _amount(text)}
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
# 요청 해석에서 LLM이 고를 수 있는 행동 도구 (Ollama tools 형식).
# 실제 실행은 하지 않고, 고른 도구 이름이 의도(intent.type)가 된다 (_TYPE 참고).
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
        "name": "estimate_quantity",
        "description": "주문서를 만들지 않고, 금액으로 몇 주를 살 수 있는지 계산만 한다. "
                       "'계산만 해줘', '몇 주야?', '주문은 하지 말고' 같은 요청에 쓴다.",
        "parameters": {"type": "object", "properties": {
            "stock_name": {"type": "string", "description": "종목명 (말하지 않았으면 비움)"},
            "amount_krw": {"type": "integer", "description": "금액(원). 50만원이면 500000"}},
            "required": ["amount_krw"]}}},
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

# LLM이 고른 도구 이름 → 그래프의 의도 종류
_TYPE = {"request_order": "order", "estimate_quantity": "estimate", "request_rule": "rule", "investigate": "research",
         "show_portfolio": "portfolio", "ask_user": "clarify"}


def llm_parse(text, market, llm):
    """LLM에게 도구 하나를 고르게 하고, 그 결과를 intent 형식으로 바꾼다.

    도구를 고르지 않았거나 모르는 도구면 None (호출한 쪽이 규칙 기반으로 대신함).
    종목명은 LLM이 쓴 이름을 종목 목록에서 다시 찾는다. 목록에 없으면 code가 None → 되묻기.
    '_call'에 모델이 고른 원래 도구와 인자를 담아 실행 기록에 쓴다.
    """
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
    it["_call"] = {"name": call["name"], "arguments": a}
    if t == "order":
        it.update(side=a.get("side") if a.get("side") in ("BUY", "SELL") else None,
                  amount=a.get("amount_krw"), qty=a.get("quantity"), all=bool(a.get("sell_all")))
    elif t == "estimate":
        it.update(amount=a.get("amount_krw"))
    elif t == "rule":
        th = a.get("threshold_pct")
        it.update(threshold_pct=th, sell_ratio=a.get("sell_ratio"),
                  rule_type=None if th is None else ("STOP_LOSS" if th < 0 else "TAKE_PROFIT"))
    elif t == "research":
        it["question"] = a.get("question") or text
    elif t == "clarify":
        it["question"] = a.get("question")
    return it


def _fmt(v):
    """보정 기록에 쓸 값 표시: None/False는 '없음', 정수는 천 단위 쉼표."""
    return "없음" if v in (None, False) else (f"{v:,}" if isinstance(v, int) and not isinstance(v, bool) else str(v))


def parse_intent(text, market, llm=None):
    """문장 → intent. LLM 결과를 쓰되 원문 기준으로 검증하고, 과정을 trace에 남긴다.

    trace
    - parser: 'llm' 또는 'rule'
    - why   : 규칙 기반으로 처리한 이유 (LLM 없음, 정해진 문장, 모델이 도구를 안 고름, 오류)
    - sec   : LLM 응답 시간
    - tool, args: 모델이 고른 도구와 인자 (원래 값 그대로)
    - fixes : 코드가 고친 내용 목록
    """
    rule = rule_parse(text, market)
    if llm is None:
        return {**rule, "parser": "rule", "trace": {"parser": "rule", "why": "LLM 없음"}}
    if rule["type"] in ("briefing", "smalltalk") or rule.get("intro"):  # 해석에 LLM이 필요 없음
        return {**rule, "parser": "rule", "trace": {"parser": "rule", "why": "정해진 문장 (LLM 불필요)"}}
    t0 = time.time()
    try:
        it = llm_parse(text, market, llm)
        why = "모델이 도구를 고르지 않음"
    except Exception as e:
        print(f"[LLM] 해석 실패, 규칙 기반으로 처리: {e}")
        it, why = None, f"LLM 오류: {e}"
    sec = round(time.time() - t0, 1)
    if it is None:
        return {**rule, "parser": "rule", "trace": {"parser": "rule", "why": why, "sec": sec}}
    call = it.pop("_call")
    fixes = []
    # 1) 문장 유형이 확실하면 LLM이 고른 도구보다 규칙을 따른다
    if rule["type"] == "rule" and it["type"] != "rule":
        fixes.append(f"도구 {call['name']} → 규칙 등록 ('%'+'면'+'팔' 문장)")
        it = {"type": "rule"}  # '%'+'면'+'팔' 은 규칙 문장이 확실하다
    if rule["type"] == "estimate" and it["type"] != "estimate":
        fixes.append(f"도구 {call['name']} → 수량 계산만 ('계산만·몇 주·주문은 하지 말고' 문장)")
        it = {"type": "estimate"}  # 사용자가 주문하지 말라고 했으면 주문서를 만들지 않는다
    # 2) 원문에서 뽑은 값이 있으면 그것을 쓴다 (LLM이 숫자를 잘못 옮기는 것을 막음)
    for k in ("code", "ambiguous", "side", "amount", "qty", "all", "rule_type", "threshold_pct", "sell_ratio"):
        if rule.get(k) not in (None, False):
            if it.get(k) not in (None, False) and it.get(k) != rule[k]:
                fixes.append(f"{k} {_fmt(it.get(k))} → {_fmt(rule[k])} (원문 값)")
            it[k] = rule[k]
    # 3) 수량은 원문에 'N주'가 있을 때만 쓴다 (모델이 지어낸 수량으로 주문서를 만들지 않게)
    if it["type"] in ("order", "estimate") and it.get("qty") and not rule.get("qty"):
        fixes.append(f"qty {it['qty']} → 없음 (원문에 수량이 없어 버림, 금액으로 계산)")
        it["qty"] = None
    if it["type"] == "research":
        it.setdefault("question", text)
    trace = {"parser": "llm", "sec": sec, "tool": call["name"], "args": call["arguments"], "fixes": fixes}
    return {**it, "parser": "llm", "trace": trace}
