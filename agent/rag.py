"""공시 RAG: 메타데이터 필터(종목·기간·유형·발표 시각) + 벡터 검색.

EMBED_BACKEND
- st    : sentence-transformers 다국어 임베딩 (CPU에서 동작, 기본값)
- tfidf : 문자 n-gram TF-IDF (모델 다운로드 없음, 테스트용)
st를 불러오지 못하면 tfidf로 바꾼다.

쓰는 곳
- search(): 원인 조사, 급등락 보고서, 손절 주문서의 하락 원인 (질문과 비슷한 공시를 찾기)
- filter(): 위험 점검 (유사도 순위에 맡기지 않고 조건에 맞는 공시를 빠짐없이 찾기)

공시 1건을 청크 1개로 쓴다 (더미 공시는 본문이 짧아 나눌 필요가 없음).
"""
import os
from datetime import date, timedelta

import numpy as np

DEFAULT_EMBED_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


class DisclosureIndex:
    """공시 목록을 임베딩해 두고 필터·검색한다."""

    def __init__(self, docs, backend=None, model_name=None):
        self.docs = docs
        texts = [f"{d['corp_name']} {d['title']}\n{d['body']}" for d in docs]  # 공시 1건 = 청크 1개
        backend = backend or os.environ.get("EMBED_BACKEND", "st")
        self.backend = None
        if backend == "st":
            try:
                from sentence_transformers import SentenceTransformer

                self._model = SentenceTransformer(model_name or os.environ.get("EMBED_MODEL", DEFAULT_EMBED_MODEL),
                                                  device="cpu")
                # 정규화해 두면 내적 = 코사인 유사도
                self._vecs = self._model.encode(texts, normalize_embeddings=True)
                self.backend = "st"
            except Exception as e:  # 오프라인 등
                print(f"[RAG] 임베딩 모델을 불러오지 못해 TF-IDF로 바꿉니다: {e}")
        if self.backend is None:
            from sklearn.feature_extraction.text import TfidfVectorizer

            # 한국어는 띄어쓰기·조사가 달라도 잡히도록 단어가 아닌 문자 2~3글자 단위로 나눈다
            self._tfidf = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 3))
            self._vecs = self._tfidf.fit_transform(texts).toarray()
            self.backend = "tfidf"

    def _embed(self, query):
        """검색어를 공시와 같은 방식으로 벡터로 바꾸고 정규화한다."""
        if self.backend == "st":
            return self._model.encode([query], normalize_embeddings=True)[0]
        v = self._tfidf.transform([query]).toarray()[0]
        n = np.linalg.norm(v)
        return v / n if n else v

    def filter(self, code=None, since=None, types=None, until=None):
        """조건에 맞는 공시의 위치 목록 (최신순). until: 이 시각까지 발표된 공시만 (모의 시각).

        - code : 종목코드
        - since: 접수일이 이 날짜 이후 ('YYYY-MM-DD')
        - types: 공시 유형 목록 (위험 점검의 유상증자·전환사채 등)
        - until: 발표 시각이 이 시각 이전. 모의 시각보다 늦게 발표될 공시를 근거로 쓰지 않기 위해 항상 넘긴다
        None인 조건은 보지 않는다.
        """
        idx = [
            i for i, d in enumerate(self.docs)
            if (code is None or d["stock_code"] == code)
            and (since is None or d["rcept_dt"] >= since)
            and (until is None or d.get("published_at", d["rcept_dt"]) <= until)
            and (types is None or d["report_type"] in types)
        ]
        return sorted(idx, key=lambda i: self.docs[i].get("published_at", self.docs[i]["rcept_dt"]), reverse=True)

    def search(self, query, code=None, since=None, types=None, k=3, until=None):
        """필터를 먼저 적용하고, 남은 공시를 검색어와의 유사도 순으로 k건 돌려준다.

        검색어가 없으면 최신순. 각 결과에 score(코사인 유사도, 소수 셋째 자리)를 붙인다.
        """
        idx = self.filter(code, since, types, until)
        if not idx:
            return []
        if query:
            q = self._embed(query)
            scores = {i: float(self._vecs[i] @ q) for i in idx}
            idx = sorted(idx, key=lambda i: -scores[i])
        else:
            scores = {i: None for i in idx}
        return [{**self.docs[i], "score": None if scores[i] is None else round(scores[i], 3)} for i in idx[:k]]


def since_date(today, days):
    """today('YYYY-MM-DD')에서 days일 전 날짜 문자열. "최근 30일" 조건에 쓴다."""
    return (date.fromisoformat(today) - timedelta(days=days)).isoformat()
