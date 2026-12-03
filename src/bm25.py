"""하이브리드 검색용 BM25 + RRF (외부 패키지 없이).

하이브리드 검색(강의 Week 15 p.11, 업계에서 흔히 쓰는 방식):
  · BM25(단어가 겹치는 정도)와 dense 임베딩(bge-m3, 의미 유사도)으로 후보를 각각 뽑고
  · Reciprocal Rank Fusion(RRF)으로 두 순위를 합친 뒤
  · 기존처럼 cross-encoder 재정렬 → 라벨 가점 → 관련성 게이트를 거친다.
임베딩은 '기초연금' 같은 고유 사업명·숫자를 놓칠 때가 있고, BM25 는 표현이 다르면 놓친다.
둘을 합치면 재정렬기에 들어가는 후보 20개 안에 정답 조각이 들어올 확률(재현율)을 높이려는 것.

한국어 토큰: 한글 어절 + 한글 2글자 묶음(bigram) + 영문/숫자 단어.
조사가 붙어도('기초연금은'·'기초연금을') bigram 이 겹치므로 형태소 분석기 없이도 매칭된다.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import List, Sequence, Tuple

_TOKEN = re.compile(r"[가-힣]+|[a-z0-9]+(?:\.[0-9]+)?")


def tokenize(text: str) -> List[str]:
    out: List[str] = []
    for w in _TOKEN.findall(text.lower()):
        out.append(w)
        if len(w) > 2 and "가" <= w[0] <= "힣":
            out.extend(w[i:i + 2] for i in range(len(w) - 1))
    return out


class BM25:
    """Okapi BM25 (k1=1.5, b=0.75). fit(문서들) → search(질문, n) = [(문서 번호, 점수)]."""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b

    def fit(self, docs: Sequence[str]) -> "BM25":
        self.tf = [Counter(tokenize(d)) for d in docs]
        self.len = [sum(c.values()) for c in self.tf]
        self.avg = (sum(self.len) / len(self.len)) if self.len else 0.0
        df = Counter()
        for c in self.tf:
            df.update(c.keys())
        n = len(self.tf)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.post: dict = {}                       # 토큰 → 그 토큰이 든 문서 번호들(빠른 검색용)
        for i, c in enumerate(self.tf):
            for t in c:
                self.post.setdefault(t, []).append(i)
        return self

    def search(self, query: str, n: int) -> List[Tuple[int, float]]:
        q = [t for t in set(tokenize(query)) if t in self.idf]
        scores: dict = {}
        for t in q:
            idf = self.idf[t]
            for i in self.post[t]:
                f = self.tf[i][t]
                denom = f + self.k1 * (1 - self.b + self.b * self.len[i] / (self.avg or 1.0))
                scores[i] = scores.get(i, 0.0) + idf * f * (self.k1 + 1) / denom
        return sorted(scores.items(), key=lambda x: x[1], reverse=True)[:n]


def rrf(rankings: Sequence[Sequence], k: int = 60, n: int | None = None) -> list:
    """Reciprocal Rank Fusion: 여러 순위 목록 → 점수 Σ 1/(k + 순위) 로 합친 순서(항목 목록)."""
    score: dict = {}
    for ranking in rankings:
        for r, item in enumerate(ranking, 1):
            score[item] = score.get(item, 0.0) + 1.0 / (k + r)
    merged = sorted(score, key=lambda x: score[x], reverse=True)
    return merged[:n] if n else merged
