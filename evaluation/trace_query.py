"""질문 한 개가 검색 단계를 지나는 과정을 그대로 출력한다(단계별 추적, LLM 호출 없음).

    python3 evaluation/trace_query.py                       # 기본 예시 질문
    python3 evaluation/trace_query.py "기초연금은 어디로 가서 신청하나요?"

각 질문마다 출력:
  1) 질문 라벨(규칙 / 주제 키워드 / 유사 질문) — RagPipeline.question_label()
  2) 후보 조각마다 임베딩 유사도 · 재정렬 점수 · 라벨 가점 · 최종 순위 점수
     (retrieve() 와 같은 계산을 단계별로 펼친 것)
  3) retrieve() 가 실제로 돌려준 상위 조각과 관련성 게이트 판정
현재 서버 설정(환경변수 > 코드북 data/best_params.json > 기본값)을 그대로 쓴다.
"""

import os as _os, sys as _sys  # 저장소 루트 기준으로 실행(어느 폴더에서 실행해도 같게)
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path.insert(0, _ROOT)        # `from src import ...`
_os.chdir(_ROOT)                  # data/... 상대경로
import sys

from src import config
from src.rag_pipeline import RagPipeline
from src.topic_labels import TOPICS, chunk_has_topic

DEFAULT_QUESTIONS = [
    "기초연금은 어디로 가서 신청하나요?",
    "혼자 사는데 응급상황이 걱정돼요",
    "치매 검사는 어디서 받을 수 있나요?",
]


def short(text: str, n: int = 46) -> str:
    return text.replace("\n", " ")[:n]


def trace(rag: RagPipeline, q: str) -> None:
    print("=" * 78)
    print(f"Q: {q}")
    lab = rag.question_label(q)
    print(f"① 라벨: {lab.label}  (근거: {lab.rule}, 점수 {lab.score:.2f}, 키워드 {lab.matched})")

    pool = max(config.RAG_TOP_K, config.RAG_CANDIDATES)
    cands = rag._vector_search(q, pool)
    emb = [c.score for c in cands]
    rr = rag.reranker
    rer = list(emb)
    if rr and rr.available and len(cands) > 1:
        for i, s in rr.rerank(q, [c.text for c in cands]):
            rer[i] = s
    boost = [config.RAG_KEYWORD_BOOST if (lab.label in TOPICS and chunk_has_topic(c.text, lab.label))
             else 0.0 for c in cands]
    final = [rer[i] + boost[i] for i in range(len(cands))]

    by_rer = sorted(range(len(cands)), key=lambda i: rer[i], reverse=True)
    by_fin = sorted(range(len(cands)), key=lambda i: final[i], reverse=True)
    r_rank = {i: n + 1 for n, i in enumerate(by_rer)}
    f_rank = {i: n + 1 for n, i in enumerate(by_fin)}
    print(f"② 후보 {len(cands)}개 (임베딩 순위 → 재정렬 순위 → 가점 후 최종 순위), 최종 상위 6개:")
    print(f"   {'임베딩':>6} {'재정렬':>6} {'최종':>4} | {'임베딩유사도':>8} {'재정렬점수':>8} {'가점':>5} {'합계':>6} | 출처 · 내용")
    for i in by_fin[:6]:
        c = cands[i]
        print(f"   {i + 1:>6} {r_rank[i]:>6} {f_rank[i]:>4} | {emb[i]:>8.3f} {rer[i]:>8.3f} "
              f"{boost[i]:>5.2f} {final[i]:>6.3f} | {c.source} · {short(c.text)}")

    got = rag.retrieve(q)
    top = got[0].score if got else 0.0
    ok = bool(got) and top >= config.RAG_MIN_RELEVANCE
    print(f"③ 게이트: 1위 조각의 원래 관련성 {top:.3f} {'≥' if ok else '<'} "
          f"{config.RAG_MIN_RELEVANCE} → {'답변 생성(LLM에 상위 3개 전달)' if ok else '거절 안내'}")
    for n, r in enumerate(got, 1):
        print(f"   top{n} [{r.score:.3f}] {r.source} · {short(r.text, 60)}")


def main() -> None:
    qs = sys.argv[1:] or DEFAULT_QUESTIONS
    rag = RagPipeline()
    if rag._collection.count() == 0:
        sys.exit("색인이 비어 있습니다. 먼저 서비스(또는 python3 -m src.rag_pipeline)로 색인하세요.")
    rr = rag.reranker
    print(f"설정: pool={config.RAG_CANDIDATES} rerank={'on' if (rr and rr.available) else 'off'} "
          f"kw_boost={config.RAG_KEYWORD_BOOST} gate={config.RAG_MIN_RELEVANCE} "
          f"knn_k={config.LABEL_KNN_K} tau={config.LABEL_KNN_TAU}")
    for q in qs:
        trace(rag, q)


if __name__ == "__main__":
    main()
