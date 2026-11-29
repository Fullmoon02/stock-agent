"""더미 데이터 읽기와 시연용 시계.

외부 API(KIS·OpenDART·RSS) 대신 data/dummy/ 파일을 읽는다.
"""
import csv
import json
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

        self.series = {}
        for r in _read_csv("price_series.csv"):
            self.series.setdefault(r["code"], {})[r["timestamp"]] = int(r["price"])
        self.times = sorted({ts for s in self.series.values() for ts in s})
        self.start_index = self.times.index(next(iter(self.quotes.values()))["as_of"])
        self.t = self.start_index

    # ---- 시계 ----
    @property
    def now(self):
        return self.times[self.t]

    @property
    def today(self):
        return self.now[:10]

    def advance(self):
        if self.t + 1 >= len(self.times):
            return False
        self.t += 1
        return True

    def reset_clock(self):
        self.t = self.start_index

    # ---- 시세 ----
    def price_at_now(self, code):
        """현재 시각의 시세. 시세가 없으면 None."""
        q = self.quotes.get(code)
        if q is None:
            return None
        price = self.series.get(code, {}).get(self.now, int(q["price"]))
        prev = int(q["prev_close"])
        return {
            "code": code,
            "name": self.stocks[code]["name"],
            "price": price,
            "prev_close": prev,
            "change_rate": round((price - prev) / prev * 100, 2),
            "as_of": self.now,
        }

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
