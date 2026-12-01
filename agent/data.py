"""더미 데이터 읽기와 시연용 시계.

외부 API(KIS·OpenDART·RSS) 대신 data/dummy/ 파일을 읽는다.
"""
import bisect
import csv
import json
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
DUMMY_DIR = DATA_DIR / "dummy"


def josa(word, with_batchim, without):
    """한글 조사 고르기: josa('카카오', '이', '가') → '카카오가'."""
    last = word[-1]
    if "가" <= last <= "힣":
        return word + (with_batchim if (ord(last) - 0xAC00) % 28 else without)
    return f"{word}{with_batchim}({without})"


def _dt(s):
    return datetime.strptime(s, "%Y-%m-%d %H:%M:%S" if s.count(":") == 2 else "%Y-%m-%d %H:%M")


def _read_csv(name):
    with open(DUMMY_DIR / name, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _read_json(name):
    with open(DUMMY_DIR / name, encoding="utf-8") as f:
        return json.load(f)


class Market:
    """종목·시세·공시·뉴스와 시연용 시계를 가진다."""

    def __init__(self):
        self.settings = _read_json("settings.json")
        self.stocks = {r["code"]: r for r in _read_csv("stocks.csv")}
        self.quotes = {r["code"]: r for r in _read_csv("quotes.csv")}
        self.disclosures = _read_json("disclosures.json")
        self.news = _read_csv("news.csv")
        self.portfolio = _read_json("portfolio.json")
        # 원본 링크(example.com)는 실제 페이지가 없으므로, 앱이 직접 보여 주는 한국어 더미 기사 페이지로 바꾼다
        for d in self.disclosures:
            d["source_url"], d["url"] = d["url"], f"/dummy/dart/{d['rcept_no']}"
        for n in self.news:
            n["source_url"], n["link"] = n["link"], f"/dummy/news/{n['news_id']}"

        # 30분 시세와 초단위 시세(ticks.csv)를 종목별 (시각, 가격) 목록 하나로 합친다
        points = {}
        for r in _read_csv("price_series.csv"):
            points.setdefault(r["code"], {})[_dt(r["timestamp"])] = int(r["price"])
        self.times = sorted({t for s in points.values() for t in s})   # 30분 단위 시각
        ticks = _read_csv("ticks.csv")
        for r in ticks:
            points.setdefault(r["code"], {})[_dt(r["timestamp"])] = int(r["price"])
        self.live_end = max(_dt(r["timestamp"]) for r in ticks)         # 초단위 시나리오 끝
        self.series = {c: (sorted(p), [p[t] for t in sorted(p)]) for c, p in points.items()}
        self.start = _dt(next(iter(self.quotes.values()))["as_of"])
        self.clock = self.start

    # ---- 시계 ----
    @property
    def now(self):
        """'YYYY-MM-DD HH:MM' (초가 0이 아니면 ':SS'까지). 문자열 순서 = 시간 순서."""
        fmt = "%Y-%m-%d %H:%M" if self.clock.second == 0 else "%Y-%m-%d %H:%M:%S"
        return self.clock.strftime(fmt)

    @property
    def today(self):
        return self.now[:10]

    def advance(self):
        """다음 30분 시각으로 진행. 장이 끝났으면 False."""
        nxt = [t for t in self.times if t > self.clock]
        if not nxt:
            return False
        self.clock = nxt[0]
        return True

    def advance_seconds(self, n):
        """초단위 시나리오 안에서 n초 진행. 시나리오가 끝났으면 False."""
        if self.clock >= self.live_end:
            return False
        self.clock = min(self.clock + timedelta(seconds=n), self.live_end)
        return True

    @property
    def live_left(self):
        return max(0, int((self.live_end - self.clock).total_seconds()))

    def reset_clock(self):
        self.clock = self.start

    # ---- 시세 ----
    def _price(self, code, at):
        ts, ps = self.series.get(code, ((), ()))
        i = bisect.bisect_right(ts, at)
        return ps[i - 1] if i else None

    def price_at_now(self, code):
        """현재 시각의 시세 (그 시각까지 마지막 체결가). 시세가 없으면 None."""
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
        """n초 전 시세 (단기 급등락 비교용)."""
        if code not in self.quotes:
            return None
        at = max(self.clock - timedelta(seconds=seconds), self.start)  # 감시 시작 전 시세와는 비교하지 않는다
        return self._price(code, at) or int(self.quotes[code]["price"])

    # ---- 종목명 해석 ----
    def name(self, code):
        return self.stocks[code]["name"]

    def find_codes(self, text):
        """문장에 들어 있는 종목명·별칭으로 종목코드 목록을 찾는다 (긴 이름 우선)."""
        if not text:
            return []
        low = text.lower()
        terms = []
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
