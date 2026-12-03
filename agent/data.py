"""더미 데이터 읽기와 시연용 시계.

외부 API(KIS 시세, OpenDART 공시, 언론사 RSS) 대신 data/dummy/ 아래 CSV·JSON 파일을 읽는다.
이 모듈의 Market 객체 하나가 다음을 모두 가진다.

- 종목 목록(stocks.csv), 12:00 기준 현재가(quotes.csv), 공시(disclosures.json), 뉴스(news.csv),
  초기 포트폴리오(portfolio.json), 설정값(settings.json)
- 시세 흐름: 30분 간격 시세(price_series.csv)와 초단위 시세(ticks.csv)를 종목별로 합친 목록
- 시연용 시계(clock): 실제 시간이 아니라 모의 시각. [다음 시각]은 30분, 실시간 감시는 몇 초씩 진행한다

시세 조회는 항상 "현재 모의 시각까지의 마지막 가격"을 돌려준다.
그래서 시계만 옮기면 시세·공시·뉴스가 그 시각 기준으로 바뀐다.
"""
import bisect
import csv
import json
from datetime import datetime, timedelta
from pathlib import Path

# 프로젝트 루트와 데이터 폴더 (agent/ 의 한 단계 위가 루트)
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
DUMMY_DIR = DATA_DIR / "dummy"


def josa(word, with_batchim, without):
    """한글 조사 고르기: josa('카카오', '이', '가') → '카카오가'.

    마지막 글자에 받침이 있으면 with_batchim, 없으면 without을 붙인다.
    한글이 아니면(영문 종목명 등) 판단할 수 없으므로 '이(가)'처럼 둘 다 적는다.
    """
    last = word[-1]
    if "가" <= last <= "힣":
        # 한글 음절 = 0xAC00 + (초성×21 + 중성)×28 + 종성. 종성 번호가 0이면 받침 없음
        return word + (with_batchim if (ord(last) - 0xAC00) % 28 else without)
    return f"{word}{with_batchim}({without})"


def _dt(s):
    """'YYYY-MM-DD HH:MM' 또는 'YYYY-MM-DD HH:MM:SS' 문자열을 datetime으로."""
    return datetime.strptime(s, "%Y-%m-%d %H:%M:%S" if s.count(":") == 2 else "%Y-%m-%d %H:%M")


def _read_csv(name):
    """dummy 폴더의 CSV를 dict 목록으로 읽는다. 모든 값은 문자열 (종목코드 앞자리 0 보존)."""
    with open(DUMMY_DIR / name, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _read_json(name):
    """dummy 폴더의 JSON을 읽는다."""
    with open(DUMMY_DIR / name, encoding="utf-8") as f:
        return json.load(f)


class Market:
    """종목·시세·공시·뉴스와 시연용 시계를 가진다.

    Session이 하나 만들어 그래프의 도구(Tools), RAG 색인, 화면이 함께 쓴다.
    초기화(reset)할 때는 객체를 새로 만들지 않고 시계만 처음으로 돌린다.
    """

    def __init__(self):
        self.settings = _read_json("settings.json")
        # 종목코드 → 행. 코드는 문자열 그대로 키로 쓴다
        self.stocks = {r["code"]: r for r in _read_csv("stocks.csv")}
        self.quotes = {r["code"]: r for r in _read_csv("quotes.csv")}
        self.disclosures = _read_json("disclosures.json")
        self.news = _read_csv("news.csv")
        self.portfolio = _read_json("portfolio.json")
        # 원본 링크(example.com)는 실제 페이지가 없으므로, 앱이 직접 보여 주는 한국어 더미 기사 페이지로 바꾼다
        for d in self.disclosures:
            d["source_url"], d["url"] = d["url"], f"/dummy/dart/{d['rcept_no']}"
            # 발표 시각(published_at)이 없으면 접수일로 본다. 모의 시각 이후 발표된 공시는 검색되지 않는다
            d.setdefault("published_at", d["rcept_dt"])
        for n in self.news:
            n["source_url"], n["link"] = n["link"], f"/dummy/news/{n['news_id']}"

        # 30분 시세와 초단위 시세(ticks.csv)를 종목별 (시각, 가격) 목록 하나로 합친다
        points = {}  # 종목코드 → {시각: 가격}
        for r in _read_csv("price_series.csv"):
            points.setdefault(r["code"], {})[_dt(r["timestamp"])] = int(r["price"])
        self.times = sorted({t for s in points.values() for t in s})   # 30분 단위 시각 ([다음 시각]이 이 순서로 진행)
        ticks = _read_csv("ticks.csv")
        for r in ticks:
            points.setdefault(r["code"], {})[_dt(r["timestamp"])] = int(r["price"])
        self.live_end = max(_dt(r["timestamp"]) for r in ticks)         # 초단위 시나리오 끝 (12:02:30)
        # 종목코드 → (정렬된 시각 목록, 같은 순서의 가격 목록). 이분 탐색으로 "그 시각까지 마지막 가격"을 찾는다
        self.series = {c: (sorted(p), [p[t] for t in sorted(p)]) for c, p in points.items()}
        # 시연 시작 시각 = quotes.csv의 조회 시각 (12:00)
        self.start = _dt(next(iter(self.quotes.values()))["as_of"])
        self.clock = self.start

    # ---- 시계 ----
    @property
    def now(self):
        """'YYYY-MM-DD HH:MM' (초가 0이 아니면 ':SS'까지). 문자열 순서 = 시간 순서.

        공시·뉴스의 발표 시각과 문자열 그대로 비교(<=)하므로 형식이 같아야 한다.
        """
        fmt = "%Y-%m-%d %H:%M" if self.clock.second == 0 else "%Y-%m-%d %H:%M:%S"
        return self.clock.strftime(fmt)

    @property
    def today(self):
        """모의 날짜 'YYYY-MM-DD' ("최근 30일" 계산의 기준)."""
        return self.now[:10]

    def advance(self):
        """다음 30분 시각으로 진행. 장이 끝났으면 False."""
        nxt = [t for t in self.times if t > self.clock]
        if not nxt:
            return False
        self.clock = nxt[0]
        return True

    def advance_seconds(self, n):
        """초단위 시나리오 안에서 n초 진행. 시나리오가 끝났으면 False.

        마지막 칸에서는 시나리오 끝 시각을 넘지 않게 맞춘다.
        """
        if self.clock >= self.live_end:
            return False
        self.clock = min(self.clock + timedelta(seconds=n), self.live_end)
        return True

    @property
    def live_left(self):
        """초단위 시나리오에서 남은 모의 초 (상태 바에 표시)."""
        return max(0, int((self.live_end - self.clock).total_seconds()))

    def reset_clock(self):
        """시계를 시연 시작 시각(12:00)으로 되돌린다."""
        self.clock = self.start

    # ---- 시세 ----
    def _price(self, code, at):
        """at 시각까지의 마지막 가격. 그 전에 가격이 하나도 없으면 None."""
        ts, ps = self.series.get(code, ((), ()))
        i = bisect.bisect_right(ts, at)  # at보다 큰 첫 위치 → 바로 앞이 at 이하의 마지막 가격
        return ps[i - 1] if i else None

    def price_at_now(self, code):
        """현재 시각의 시세 (그 시각까지 마지막 체결가). 시세가 없으면 None.

        quotes.csv에 행이 없는 종목(가상시세오류)은 None을 돌려주고, 도구가 이를 "시세 없음" 오류로 바꾼다.
        흐름 데이터가 없는 종목은 12:00 현재가를 그대로 쓴다.
        등락률은 항상 전일 종가 대비로 다시 계산한다.
        """
        q = self.quotes.get(code)
        if q is None:
            return None
        price = self._price(code, self.clock) or int(q["price"])
        prev = int(q["prev_close"])
        return {
            "code": code,
            "name": self.stocks[code]["name"],
            "price": price,
            "prev_close": prev,
            "change_rate": round((price - prev) / prev * 100, 2),
            "as_of": self.now,
        }

    def price_ago(self, code, seconds):
        """n초 전 시세 (실시간 감시의 단기 급등락 비교용)."""
        if code not in self.quotes:
            return None
        at = max(self.clock - timedelta(seconds=seconds), self.start)  # 감시 시작 전 시세와는 비교하지 않는다
        return self._price(code, at) or int(self.quotes[code]["price"])

    # ---- 종목명 해석 ----
    def name(self, code):
        """종목코드 → 종목명."""
        return self.stocks[code]["name"]

    def find_codes(self, text):
        """문장에 들어 있는 종목명·별칭으로 종목코드 목록을 찾는다 (긴 이름 우선).

        예: "삼전 50만원어치" → ["005930"].
        긴 이름부터 찾고, 찾은 부분은 지워서 짧은 별칭이 겹쳐 잡히지 않게 한다
        ("SK하이닉스"를 찾은 뒤 "하이닉스"가 또 잡히지 않음).
        여러 종목이 나오면 호출한 쪽이 추측하지 않고 되묻는다.
        """
        if not text:
            return []
        low = text.lower()
        terms = []  # (찾을 말, 종목코드): 정식 이름, 코드, 별칭
        for code, s in self.stocks.items():
            for term in [s["name"], code] + [a for a in s["aliases"].split("|") if a]:
                terms.append((term.lower(), code))
        terms.sort(key=lambda x: -len(x[0]))
        found = []
        for term, code in terms:
            if term in low:
                if code not in found:
                    found.append(code)
                low = low.replace(term, " ")
        return found
