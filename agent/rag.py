"""공시 RAG: 메타데이터 필터(종목·기간·유형) + 벡터 검색.

EMBED_BACKEND
- st    : sentence-transformers 다국어 임베딩 (CPU에서 동작, 기본값)
- tfidf : 문자 n-gram TF-IDF (모델 다운로드 없음, 테스트용)
st를 불러오지 못하면 tfidf로 바꾼다.
"""
import os
from datetime import date, timedelta

import numpy as np

DEFAULT_EMBED_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


class DisclosureIndex:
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
                self._vecs = self._model.encode(texts, normalize_embeddings=True)
                self.backend = "st"
            except Exception as e:  # 오프라인 등
                print(f"[RAG] 임베딩 모델을 불러오지 못해 TF-IDF로 바꿉니다: {e}")
        if self.backend is None:
            from sklearn.feature_extraction.text import TfidfVectorizer

            self._tfidf = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 3))
            self._vecs = self._tfidf.fit_transform(texts).toarray()
            self.backend = "tfidf"

    def _embed(self, query):
        if self.backend == "st":
            return self._model.encode([query], normalize_embeddings=True)[0]
        v = self._tfidf.transform([query]).toarray()[0]
        n = np.linalg.norm(v)
        return v / n if n else v

    def filter(self, code=None, since=None, types=None):
        """조건에 맞는 공시의 위치 목록 (최신순)."""
        idx = [
            i for i, d in enumerate(self.docs)
            if (code is None or d["stock_code"] == code)
            and (since is None or d["rcept_dt"] >= since)
            and (types is None or d["report_type"] in types)
        ]
        return sorted(idx, key=lambda i: self.docs[i]["rcept_dt"], reverse=True)

    def search(self, query, code=None, since=None, types=None, k=3):
        idx = self.filter(code, since, types)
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
    return (date.fromisoformat(today) - timedelta(days=days)).isoformat()
