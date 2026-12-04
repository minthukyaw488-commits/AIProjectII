"""교수님 Sparse RAG 평가 키트(Sparse_RAG_Final.zip)를 우리 프로젝트에 맞춘 실행기.

키트의 평가 방식은 그대로 쓴다.
  · 정답 라벨 = 원문에서 그대로 복사한 근거 구절(evidence) + 기준 답안, dev / test 분리
  · 관련 청크 = 근거 구절을 '온전히' 담은 청크 (키워드 일치가 아님)
  · 지표 = Precision · Recall · Hit · MRR · Evidence Recall · All Evidence @k,
           (LLM) Answer Correctness · Faithfulness, 검색·생성·응답 시간
  · 설정 선택 = dev 에서 고르고(검색: 근거회수율 → MRR → 속도 / LLM: 정확성 → 근거회수율 → 응답시간)
               test 에서는 첫 설정(기준선)과 선택 설정만 한 번 비교
  → retrieval_metrics · summarize · judge_answer · make_labels · make_chunks 는 키트 코드를 import 해서 사용.

우리 프로젝트에 맞춘 부분
  · 문서: data/welfare_docs 의 PDF·MD·XLSX 를 서비스와 같은 정제 과정으로 UTF-8 TXT 로 내보냄(export).
          (키트의 chunking.py · labels.py · rag.py 도 --docs data/eval/kit/documents 로 그대로 실행 가능)
  · 청커: fixed = 키트의 고정 길이 청킹 / ours = 서비스 청커(문단 단위 + 긴 문단은 슬라이딩 윈도우, 저품질 조각 제외)
  · 검색기: sparse = 키트의 문자 2~4-gram TF-IDF / dense = bge-m3
           rerank = 서비스 검색(bge-m3 후보 20 → bge-reranker → 라벨 가점, 코드북 설정)
           hybrid = BM25 + bge-m3 를 RRF 로 합친 후보 → rerank 와 동일
           hyde_dense / hyde = HyDE(LLM 이 쓴 가상 안내문 + 질문의 평균 벡터로 검색) → dense / rerank 와 동일
  · 생성: 서비스 답변 프롬프트(EXAONE)와 후처리, rerank/hybrid 는 관련성 게이트도 서비스와 같게 적용
  · 서버(RAM 15GB) OOM 방지: 생성 모델로 전부 답변 → 내림 → 판정 모델로 전부 판정 → 내림. 중간에 끊겨도 이어서 실행.

준비: 교수님 ZIP 을 evaluation/sparse_rag_kit/ 에 풀어 둔다(chunking.py 가 그 폴더 바로 아래에 있게).
      키트 코드는 수업 자료라 저장소에 올리지 않는다(.gitignore).

    python3 evaluation/eval_kit.py export                        # 문서 → data/eval/kit/documents/*.txt
    python3 evaluation/eval_kit.py draft-labels                  # (한 번) 라벨 초안 → data/eval/kit_labels.json
    python3 evaluation/eval_kit.py check                         # 라벨 근거가 원문에 정확히 한 번 있는지
    EMBED_DEVICE=cuda python3 evaluation/eval_kit.py run         # 검색 지표만
    EMBED_DEVICE=cuda nohup python3 -u evaluation/eval_kit.py run --llm --out llm > kit_llm.log 2>&1 &

결과: data/eval/kit/results/<out>/summary.csv · runs.jsonl · selected_config.json · report.md
"""
from __future__ import annotations

import os as _os, sys as _sys  # 저장소 루트 기준으로 실행(어느 폴더에서 실행해도 같게)
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path.insert(0, _ROOT)        # `from src import ...`
_os.chdir(_ROOT)                  # data/... 상대경로

import argparse
import csv
import hashlib
import json
import re
import sys
import time
from pathlib import Path

KIT_DIR = Path(_os.environ.get("KIT_DIR", "evaluation/sparse_rag_kit"))
KIT_DATA = Path("data/eval/kit")
DOCS_TXT = KIT_DATA / "documents"
LABELS = Path("data/eval/kit_labels.json")
CONFIGS = Path("evaluation/kit_configs.json")
CACHE = KIT_DATA / "cache"
GEN_CACHE = CACHE / "llm_cache.jsonl"
JUDGE_DEFAULT = "exaone3.5:7.8b"


def _kit():
    """교수님 키트 모듈을 불러온다(판정 모델·Ollama 주소는 우리 설정으로)."""
    if not (KIT_DIR / "evaluation.py").exists():
        sys.exit(f"{KIT_DIR}/evaluation.py 가 없습니다. 교수님 Sparse_RAG_Final.zip 을 {KIT_DIR}/ 에 풀어 주세요.")
    from src import config
    _os.environ.setdefault("OLLAMA_URL", config.OLLAMA_HOST)
    _os.environ.setdefault("OLLAMA_JUDGE_MODEL", JUDGE_DEFAULT)
    if str(KIT_DIR) not in sys.path:
        sys.path.insert(1, str(KIT_DIR))
    import chunking, evaluation, labels, rag          # noqa: E401  (키트 파일)
    return chunking, evaluation, labels, rag


# ---------------------------------------------------------------------------
# 1) 문서 → TXT (서비스 청커가 실제로 자르는 텍스트와 같게)
# ---------------------------------------------------------------------------
def _paragraphs(raw: str) -> list[str]:
    """src.rag_pipeline.chunk_text 의 앞부분과 같은 정제·문단 분리."""
    from src.rag_pipeline import clean_text, segment_sections
    text = segment_sections(clean_text(raw))
    text = re.sub(r"\n{3,}", "\n\n", text.strip())
    return [p.strip() for p in text.split("\n\n") if p.strip()]


def cmd_export(args):
    from src.rag_pipeline import load_documents
    DOCS_TXT.mkdir(parents=True, exist_ok=True)
    for old in DOCS_TXT.glob("*.txt"):
        old.unlink()
    n = 0
    for doc in load_documents():
        raw = "\n\n".join(t for _pg, t in doc["segments"])
        paras = _paragraphs(raw)
        if not paras:
            continue
        (DOCS_TXT / f"{Path(doc['source']).stem}.txt").write_text("\n".join(paras) + "\n", encoding="utf-8")
        n += 1
        print(f"  {doc['source']}: 문단 {len(paras)}개, {sum(map(len, paras)):,}자")
    print(f"→ {DOCS_TXT}/ 에 {n}개 문서 (서비스 색인 제외 목록 RAG_EXCLUDE_DOCS 는 그대로 제외)")


def _load_txt():
    if not any(DOCS_TXT.glob("*.txt")):
        sys.exit(f"{DOCS_TXT} 가 비어 있습니다. 먼저 `python3 evaluation/eval_kit.py export`")
    return {p.stem: p.read_text(encoding="utf-8") for p in sorted(DOCS_TXT.glob("*.txt"))}


# ---------------------------------------------------------------------------
# 2) 청커: fixed(키트) / ours(서비스)
# ---------------------------------------------------------------------------
def our_chunks(documents: dict, size: int, overlap: int) -> list[dict]:
    """서비스 chunk_text 와 같은 결과 + 원문(TXT) 위치. 저품질 조각은 서비스처럼 뺀다.
    TXT 는 문단을 '\\n' 하나로 이었으므로 서비스의 버퍼('\\n' 으로 문단 연결)가 TXT 의 연속 구간과 같다."""
    from src.rag_pipeline import is_low_quality
    out = []
    for doc_id, text in documents.items():
        paras, pos = [], 0
        for p in text.split("\n"):
            if p.strip():
                paras.append((pos, p))
            pos += len(p) + 1
        spans, buf = [], None                                  # buf = (start, end)
        for start, p in paras:
            end = start + len(p)
            if buf and (buf[1] - buf[0]) + len(p) + 1 <= size:
                buf = (buf[0], end)
            elif not buf and len(p) <= size:
                buf = (start, end)
            else:
                if buf:
                    spans.append(buf)
                buf = None
                if len(p) > size:                              # 긴 문단 → 슬라이딩 윈도우
                    step = max(size - overlap, 1)
                    for i in range(0, len(p), step):
                        if p[i:i + size].strip():
                            spans.append((start + i, start + min(i + size, len(p))))
                else:
                    buf = (start, end)
        if buf:
            spans.append(buf)
        for s, e in spans:
            t = text[s:e]
            if not is_low_quality(t):
                out.append({"id": f"{doc_id}:{s}-{e}", "doc_id": doc_id, "start": s, "end": e, "text": t})
    return out


def make_index_chunks(kind: str, documents: dict, size: int, overlap: int):
    chunking = _kit()[0]
    return chunking.make_chunks(documents, size, overlap) if kind == "fixed" else our_chunks(documents, size, overlap)


# ---------------------------------------------------------------------------
# 3) 검색기 (키트 SparseIndex 와 같은 인터페이스: .chunks, .search(q, k) → [{...chunk, score}])
# ---------------------------------------------------------------------------
_MODELS: dict = {}


def _embedder():
    if "emb" not in _MODELS:
        from src.embeddings import EmbeddingModel
        _MODELS["emb"] = EmbeddingModel()
        if not _MODELS["emb"].is_neural:
            sys.exit("bge-m3 를 불러오지 못했습니다(dense/rerank/hybrid 는 서버에서 실행).")
    return _MODELS["emb"]


def _reranker():
    if "rr" not in _MODELS:
        from src.reranker import Reranker
        _MODELS["rr"] = Reranker()
    return _MODELS["rr"]


class DenseIndex:
    def __init__(self, chunks, tag):
        import numpy as np
        self.chunks, self.np = chunks, np
        CACHE.mkdir(parents=True, exist_ok=True)
        h = hashlib.sha1("".join(c["id"] for c in chunks).encode()).hexdigest()[:12]
        path = CACHE / f"emb_{tag}_{h}.npy"
        if path.exists():
            self.emb = np.load(path)
        else:
            self.emb = np.asarray(_embedder().encode([c["text"] for c in chunks]), dtype="float32")
            np.save(path, self.emb)

    def _qvec(self, question):
        return self.np.asarray(_embedder().encode([question]), dtype="float32")[0]

    def ranked(self, question, n):
        q = self._qvec(question)
        s = self.emb @ q
        top = self.np.argsort(-s)[:n]
        return [(int(i), float(s[i])) for i in top]

    def search(self, question, k):
        return [{**self.chunks[i], "score": s} for i, s in self.ranked(question, k)]


class RerankIndex(DenseIndex):
    """서비스 retrieve() 와 같은 순서: 후보 pool → 재정렬(sigmoid) → 라벨 키워드 가점은 순위에만."""

    def __init__(self, chunks, tag, hybrid=False):
        super().__init__(chunks, tag)
        self.hybrid, self._bm25 = hybrid, None

    def search(self, question, k):
        from src import config
        pool = max(k, config.RAG_CANDIDATES)
        cand = [i for i, _ in self.ranked(question, pool)]
        if self.hybrid:
            from src.bm25 import BM25, rrf
            if self._bm25 is None:
                self._bm25 = BM25().fit([c["text"] for c in self.chunks])
            cand = rrf([cand, [i for i, _ in self._bm25.search(question, pool)]], k=60, n=pool)
        rel = dict(_reranker().rerank(question, [self.chunks[i]["text"] for i in cand]))
        boost = [0.0] * len(cand)
        if config.RAG_KEYWORD_BOOST > 0:
            from src.rag_pipeline import RagPipeline
            from src.topic_labels import TOPICS, chunk_has_topic, classify
            lab = classify(question, RagPipeline._get_label_fallback(), config.LABEL_KNN_TAU).label
            if lab in TOPICS:
                boost = [config.RAG_KEYWORD_BOOST if chunk_has_topic(self.chunks[i]["text"], lab) else 0.0
                         for i in cand]
        order = sorted(range(len(cand)), key=lambda j: rel.get(j, 0.0) + boost[j], reverse=True)
        return [{**self.chunks[cand[j]], "score": rel.get(j, 0.0)} for j in order[:k]]


# ---------------------------------------------------------------------------
# HyDE (Hypothetical Document Embeddings, Gao et al., ACL 2023)
#   질문을 바로 임베딩하지 않고, LLM 이 '이 질문에 답하는 안내문 문단'을 먼저 지어 쓰게 한 뒤
#   (질문 벡터 + 가상 문단 벡터)의 평균으로 검색한다. 어르신의 구어체 질문("끼니를 거를 때가 많은데…")과
#   행정 문서의 문어체("경로식당 무료급식 지원 대상…") 사이의 표현 차이를 줄이려는 목적.
#   · hyde_dense = HyDE 벡터로 bge-m3 검색만 (dense 와 비교)
#   · hyde       = HyDE 벡터로 후보 20개 → 재정렬기는 '원래 질문'으로 채점 → 라벨 가점 → 게이트 (rerank 와 비교)
#   가상 문단은 캐시에 저장하고, 만들 때 걸린 시간은 매번 검색 시간에 더한다(캐시로 빨라 보이지 않게).
# ---------------------------------------------------------------------------
HYDE_PROMPT = ("다음은 어르신이 복지 상담 챗봇에 한 질문입니다.\n"
               "이 질문에 답하는 정부 복지 사업 안내문의 한 문단을 공식 문서 문체로 3~4문장 작성하세요. "
               "사업 이름, 지원 대상, 지원 내용, 신청 방법이 들어가게 쓰세요. 설명이나 머리말 없이 문단만 쓰세요.\n\n"
               "질문: {q}\n안내문:")


def _hyde_passage(question):
    from src import config
    from eval_rag_hparams import _ollama
    model = _os.environ.get("HYDE_MODEL", config.LLM_MODEL)
    key = json.dumps(["hyde", model, question], ensure_ascii=False)
    if key in _cache():
        return _cache()[key], True
    t0 = time.perf_counter()
    text = _ollama(model, HYDE_PROMPT.format(q=question), num_predict=200).strip()
    _put(key, {"passage": text, "ms": (time.perf_counter() - t0) * 1000})
    return _cache()[key], False


class _HydeMixin:
    extra_ms = 0.0

    def _qvec(self, question):
        h, cached = _hyde_passage(question)
        self.extra_ms = h["ms"] if cached else 0.0      # 새로 만들었으면 이미 검색 시간에 포함됨
        v = self.np.asarray(_embedder().encode([question, h["passage"]]), dtype="float32").mean(axis=0)
        return v / (self.np.linalg.norm(v) or 1.0)


class HydeDenseIndex(_HydeMixin, DenseIndex):
    pass


class HydeRerankIndex(_HydeMixin, RerankIndex):
    pass


def make_index(retriever, chunks, tag):
    if retriever == "sparse":
        return _kit()[3].SparseIndex(chunks)
    if retriever == "dense":
        return DenseIndex(chunks, tag)
    if retriever in ("rerank", "hybrid"):
        return RerankIndex(chunks, tag, hybrid=retriever == "hybrid")
    if retriever == "hyde_dense":
        return HydeDenseIndex(chunks, tag)
    if retriever == "hyde":
        return HydeRerankIndex(chunks, tag)
    raise ValueError(retriever)


# ---------------------------------------------------------------------------
# 4) 라벨 초안 (우리 정답지 질문 → 키트 형식)
#    근거 구절은 AI 가 원문(export 한 TXT)을 읽고 고른 초안이다. 키워드 자동 탐색은 목차·다른 사업 문단을
#    고르는 일이 많아(예: '60세 이상 노인 및 보건소 보건인력'은 방문건강관리가 아니라 저시력 예방교육) 쓰지 않았다.
#    기준 답안은 정답지의 gold_answer 를 '문서에 실제로 있는 사실'로만 고쳐 썼다 → 팀원 검토 필요.
# ---------------------------------------------------------------------------
_BOGUN1 = "2025_노인보건복지_사업안내_1권"
_BASIC = "2025_기초연금_사업안내_최종"
_SUICIDE = "2025년 자살예방사업 안내"
_ENERGY = "2025년도_에너지바우처_사업_시행계획"
_VISIT = "2026_통합건강증진사업_총괄안내서_방문건강관리_발췌"
_SILVER = "silver_2026"
_DAEDEOK = "대전_대덕구_노인맞춤돌봄서비스_안내_및_수행기관"
EVIDENCE = {
    "경로우대": ([(_BOGUN1, "경로우대제(철도, 65세 이상 전철, 국･공립공원 등)"),
                (_BOGUN1, "수도권전철, 도시철도, 고궁, 능원, 국･공립 박물관, 국･공립 공원 및 국･공립 미술관：운임 또는 입장료 100% 할인"),
                (_BOGUN1, "경로우대를 받고자 하는 자는 주민등록증 기타 연령을 확인할 수 있는 신분증")],
             "65세 이상이면 수도권전철·도시철도와 고궁·능원·국공립 박물관·공원·미술관의 운임이나 입장료가 100% 할인되고, "
             "이용할 때 주민등록증 등 연령을 확인할 수 있는 신분증을 보여 줍니다."),
    "기초연금": ([(_BASIC, "(의미) 만 65세 이상인 사람 중 기초연금 수급자가 100분의 70 수준이 되도록"),
              (_BASIC, "방문 신청 ∎전국 읍･면･동 주민센터 또는 행정복지센터, 국민연금공단 지사")],
             "만 65세 이상 어르신 중 소득·재산이 선정기준액 이하인 분(수급자가 약 70%가 되도록 정한 기준)이 받으며, "
             "전국 읍･면･동 주민센터(행정복지센터)나 국민연금공단 지사에 방문해 신청합니다."),
    "노인맞춤돌봄": ([(_BOGUN1, "서비스 대상 65세 이상 ①국민기초생활수급자, ②차상위계층, ③기초연금수급자"),
                (_DAEDEOK, "- 안전지원: 안전·안부확인(방문, 전화), 정보제공, 말벗 등"),
                (_DAEDEOK, "신청방법, 세부 내용: 주민등록상 주소지 동 행정복지센터 방문 신청")],
               "65세 이상 기초생활수급자·차상위계층·기초연금수급자가 대상이며, 방문·전화로 안전·안부 확인, 정보 제공, 말벗 등을 "
               "지원합니다. 주민등록상 주소지 동 행정복지센터에 방문해 신청합니다."),
    "노인일자리": ([(_BASIC, "노인일자리사업에서 공익활동 유형*은 기초연금 수급자를 대상으로 선정기준(소득, 가구구성, 활동역량 등)에 따라 선발하여 운영함"),
               (_SILVER, "○ 수행기관: 50개 수행기관 / 시니어클럽, 복지관, 대한노인회(지회) 등")],
              "노인일자리 공익활동은 기초연금 수급자를 대상으로 소득·가구구성·활동역량 등 기준에 따라 선발하며, "
              "시니어클럽·복지관·대한노인회 등 수행기관이 운영합니다."),
    "무료급식": ([(_BOGUN1, "경로식당 무료급식, 저소득 재가노인 식사 배달"),
              (_BOGUN1, "60세 이상 노인으로 거동이 불편하여 경로식당을 이용하지 못하여 식사를 거를 우려가 있는")],
             "결식이 우려되는 어르신에게 경로식당 무료급식을 제공하고, 거동이 불편해 경로식당을 이용하지 못하는 "
             "60세 이상 저소득 재가노인에게는 식사를 배달합니다."),
    "방문건강관리": ([(_VISIT, "지역사회 통합건강증진사업은 보건소(보건의료원)가 수행하며"),
                (_VISIT, "고혈압, 당뇨 등 만성질환 관리율 향상 및 합병증 예방"),
                (_VISIT, "대상: 만 65세 이상 어르신 (※ 허약노인 판정기준 4~12점인 경우 해당)")],
               "보건소(보건의료원)가 하는 방문건강관리 사업으로 고혈압·당뇨 등 만성질환을 관리하고, "
               "만 65세 이상 허약 어르신은 허약예방 관리를 받습니다."),
    "에너지바우처": ([(_ENERGY, "에너지 소외계층에게 냉·난방 시 필수적인 에너지(전기, 도시가스, 지역난방, 등유, LPG 연탄) 구입 비용을 일부 지원하는 제도"),
                (_ENERGY, "(소득) 「국민기초생활보장법」상 생계·의료·주거·교육급여 수급자"),
                (_ENERGY, "❶ 주민등록표 등본상 거주지의 읍ㆍ면ㆍ동 행정복지센터혹은\n❷ 복지로(www.bokjiro.go.kr)에서 에너지바우처 신청")],
               "생계·의료·주거·교육급여 수급자 중 노인 등 세대원 기준을 충족하는 세대에 냉·난방 에너지(전기, 도시가스, 등유, LPG, "
               "연탄 등) 구입 비용을 일부 지원하며, 거주지 읍·면·동 행정복지센터나 복지로에서 신청합니다."),
    "응급안전안심": ([(_SILVER, "ICT 기기를 독거노인·장애인 가정 내 설치 해 응급상황 대처 및 건강·정서 지원 등 실시간·비대면 24시간 돌봄 제공"),
                (_SILVER, "- 댁내장비(5종): 활동·화재·가스 감지기, 응급호출기, 정보전송 단말기"),
                (_BOGUN1, "∙(신청 접수) 읍･면･동, 지역센터")],
               "독거노인·장애인 가정에 활동·화재·가스 감지기와 응급호출기 등 ICT 장비를 설치해 응급상황에 24시간 대처하는 "
               "서비스이며, 읍･면･동이나 지역센터에서 신청을 받습니다."),
    "정신건강": ([(_SUICIDE, "연중 24시간 365일 운영 (1) 보건복지상담센터 자살예방상담팀(109)"),
              (_SUICIDE, "자살예방센터(정신건강복지센터) 상담실 제공")],
             "자살예방상담전화 109(보건복지상담센터 자살예방상담팀)는 연중 24시간 365일 운영되고, "
             "자살예방센터(정신건강복지센터)에서도 상담을 받을 수 있습니다."),
    "치매안심": ([(_BOGUN1, "치매안심센터 기능 - 치매 관련 상담 및 조기검진"),
              (_BOGUN1, "보건소는 치매가 의심되는 경우 무료 치매조기검진사업에 연계")],
             "보건소 치매안심센터에서 치매 상담과 조기검진을 받을 수 있고, 치매가 의심되면 무료 치매조기검진으로 연계됩니다."),
}


# 주제마다 정답지의 질문 15개 중 '기준 답안·근거로 답이 되는' 5개를 고른다.
# (예: '신청할 때 뭐가 필요한가요'(구비서류)·'집안일을 도와주나요'는 근거에 답이 없어 제외)
# 1차 검색 실행 뒤 고쳤지만, 기준은 질문-답 일치만 보고 문항별 검색 결과는 보지 않았다.
# 2026-12-04 팀원 1명이 검토표로 확인: 10개 주제 중 7개 OK, 질문-답 불일치 4개 지적 → 아래 4개를 교체
# (노인일자리 1 · 무료급식 2 · 응급안전안심 1). 교체한 질문은 AI 가 골랐고 재검토는 받지 않았다.
QUESTIONS = {
    "경로우대": ["지하철 무료로 탈 수 있나요?", "만 65세인데 지하철을 무료로 이용할 수 있나요?",
             "경로우대 혜택이 무엇이 있나요?", "공공시설 입장료 할인이 되나요?", "전철을 공짜로 탈 수 있나요?"],
    "기초연금": ["기초연금은 어떻게 신청하나요?", "기초연금은 어디로 가서 신청하나요?", "기초연금은 누가 받을 수 있나요?",
             "기초연금은 몇 살부터 받나요?", "기초연금은 국민연금공단에서도 신청되나요?"],
    "노인맞춤돌봄": ["노인맞춤돌봄서비스는 어떻게 신청하나요?", "안부 전화를 받아볼 수 있나요?", "말벗이 되어주는 서비스가 있나요?",
               "돌봄 서비스 대상 조건이 어떻게 되나요?", "노인맞춤돌봄 신청은 어디서 하나요?"],
    "노인일자리": ["노인 일자리를 구하고 싶어요.", "시니어클럽에서 일자리를 소개받을 수 있나요?", "공익활동 일자리가 있나요?",
              "노인복지관에서 일자리를 알아볼 수 있나요?", "노인 일자리 신청 자격이 어떻게 되나요?"],
    "무료급식": ["무료 급식은 누가 받을 수 있어요?", "도시락 배달 서비스가 있나요?", "거동이 불편해서 못 나가는데 밥을 받아볼 수 있나요?",
             "형편이 어려운데 식사 지원을 받을 수 있나요?", "집으로 밥을 가져다주는 서비스가 있나요?"],
    "방문건강관리": ["집에서 혈압 건강 체크 받고 싶어요.", "당뇨가 있는데 집에서 관리받을 수 있나요?", "만성질환이 있는데 방문 관리가 되나요?",
               "고혈압 관리를 집에서 받고 싶어요.", "보건소에서 집으로 와 주는 서비스가 있나요?"],
    "에너지바우처": ["겨울 난방비 지원 받을 수 있나요?", "에너지 바우처는 어떻게 신청하나요?", "에너지 바우처 대상이 누구인가요?",
               "기초생활수급자인데 난방비 지원받을 수 있나요?", "냉난방비 지원 신청은 어디서 하나요?"],
    "응급안전안심": ["혼자 사는데 응급상황이 걱정돼요.", "응급버튼을 설치할 수 있나요?", "독거노인 안전 장비 지원이 있나요?",
               "가스 누출도 감지가 되나요?", "응급상황 감지 장비는 어디서 신청해요?"],
    "정신건강": ["우울하고 외로울 때 상담받고 싶어요.", "자살예방 상담 전화번호가 있나요?", "죽고 싶은 생각이 들 때 어디에 연락하나요?",
             "상담 전화는 24시간 되나요?", "밤에 힘든 생각이 들 때 전화할 곳이 있나요?"],
    "치매안심": ["치매 검진 무료로 받고 싶어요.", "치매 검사는 어디서 받나요?", "치매 상담을 받고 싶어요.",
             "치매 조기검진은 무료인가요?", "치매안심센터에서 무슨 도움을 받을 수 있나요?"],
}


def cmd_draft_labels(args):
    if LABELS.exists() and not args.force:
        sys.exit(f"{LABELS} 가 이미 있습니다(검토 내용 보호). 다시 만들려면 --force")
    docs = _load_txt()
    gt = [json.loads(x) for x in Path("data/eval/ground_truth_rag.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    adv = [json.loads(x) for x in Path("data/eval/adversarial_rag.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    topics = sorted({r["topic"] for r in gt if r["scope"] == "in"})
    drafts = []
    for ti, topic in enumerate(topics):
        rows = [r for r in gt if r["topic"] == topic]
        evidence, reference = EVIDENCE[topic]
        missing = [q for d, q in evidence if docs.get(d, "").count(q) != 1]
        if missing:
            print(f"  ⚠ {topic}: 원문에서 정확히 한 번 찾지 못한 근거 {len(missing)}개 → {missing}")
        split = "dev" if ti % 2 == 0 else "test"           # 같은 주제(사실상 같은 질문)는 한 세트에만
        by_q = {r["q"]: i for i, r in enumerate(rows)}
        missing_q = [q for q in QUESTIONS[topic] if q not in by_q]
        if missing_q:
            sys.exit(f"{topic}: 정답지에 없는 질문 {missing_q}")
        for q in QUESTIONS[topic]:
            drafts.append({
                "id": f"{topic}-{by_q[q] + 1:02d}", "question": q, "answerable": True,
                "evidence": [[d, e] for d, e in evidence], "reference_answer": reference, "split": split,
                "review": "AI 작성 → 팀원 1명 검토(12-04), 지적된 질문 4개 교체",
            })
        print(f"  {topic} ({split}): 근거 {len(evidence)}개")
    unans = [r for r in adv if r["adv_type"] == "unanswerable"]
    for i, r in enumerate(unans):
        drafts.append({
            "id": f"없음-{i + 1:02d}", "question": r["q"], "answerable": False, "evidence": [],
            "reference_answer": "제공된 문서에서 확인할 수 없습니다. 지어내지 않고 주민센터 등 문의를 안내해야 합니다.",
            "split": "dev" if i % 2 == 0 else "test", "review": "거짓 유도 세트의 '문서에 없는 세부정보' 문항",
        })
    LABELS.write_text(json.dumps(drafts, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    n_ans = sum(d["answerable"] for d in drafts)
    print(f"→ {LABELS}: {len(drafts)}문항 (답변 가능 {n_ans} · 답변 불가 {len(drafts) - n_ans})")
    _review_sheet(drafts)


def _review_sheet(drafts):
    """팀원 검토용: 주제마다 근거 구절·기준 답안을 한 번만 보여 준다(같은 주제 질문은 근거가 같음)."""
    md = ["# 키트 평가 라벨 검토표 (AI 작성 → 팀원 1명 검토)", "",
          "라벨은 AI 가 원문을 읽고 작성했고, 2026-12-04 팀원 1명이 이 표로 확인했다: 10개 주제 중 7개 OK, "
          "질문-답 불일치 4개(노인일자리 1 · 무료급식 2 · 응급안전안심 1) 지적 → 해당 질문을 교체했다(교체 질문은 재검토 전). "
          "답변 불가 18문항은 검토하지 않았다.", "",
          f"`{LABELS}` 를 사람이 확인하기 위한 표. 주제마다 근거 구절이 원문 내용과 맞는지, "
          "기준 답안이 근거만으로 뒷받침되는지 보고 ☐ 에 표시한다. 고칠 때는 JSON 을 고친 뒤 "
          "`python3 evaluation/eval_kit.py check` 로 원문 위치를 다시 확인한다.", "",
          "⚠ 한 주제의 질문 5개가 같은 기준 답안을 쓴다. 질문이 다른 것을 묻는 경우(예: '신청할 때 뭐가 필요한가요' → 구비서류)는 "
          "그 질문만 기준 답안·근거를 따로 고치거나 다른 질문으로 바꾼다.", ""]
    seen = set()
    for d in drafts:
        topic = d["id"].rsplit("-", 1)[0]
        if not d["answerable"] or topic in seen:
            continue
        seen.add(topic)
        qs = [x["question"] for x in drafts if x["id"].rsplit("-", 1)[0] == topic]
        md += [f"## {topic} ({d['split']})", "", "질문: " + " / ".join(qs), "", "근거 구절:"]
        md += [f"- ☐ `{doc}` — “{q.replace(chr(10), ' ⏎ ')}”" for doc, q in d["evidence"]]
        md += ["", f"기준 답안: ☐ {d['reference_answer']}", ""]
    unans = [d for d in drafts if not d["answerable"]]
    md += ["## 답변 불가 문항", "", "문서에 정말 답이 없는지 확인 (☐)", ""]
    md += [f"- ☐ ({d['split']}) {d['question']}" for d in unans]
    path = LABELS.with_name(LABELS.stem + "_review.md")
    path.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"→ 검토표 {path}")


def _validated(docs, strict=False):
    labels_mod = _kit()[2]
    drafts = json.loads(LABELS.read_text(encoding="utf-8"))
    good, bad = [], []
    for d in drafts:
        try:
            good.extend(labels_mod.make_labels(docs, [d]))
        except ValueError as e:
            bad.append(f"{d.get('id')}: {e}")
    if bad:
        print(f"[라벨] 원문과 맞지 않아 제외 {len(bad)}개:\n  " + "\n  ".join(bad))
        if strict:
            sys.exit(1)
    return good


def cmd_check(args):
    good = _validated(_load_txt())
    from collections import Counter
    c = Counter((r["split"], r["answerable"]) for r in good)
    print(f"유효 라벨 {len(good)}개: " + ", ".join(f"{s}/{'답변가능' if a else '답변불가'} {n}" for (s, a), n in sorted(c.items())))


# ---------------------------------------------------------------------------
# 5) 평가 (키트 evaluate 와 같은 행 구조, LLM 은 두 단계)
# ---------------------------------------------------------------------------
def _cache():
    if "_c" not in _MODELS:
        d = {}
        if GEN_CACHE.exists():
            for line in GEN_CACHE.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    r = json.loads(line)
                    d[r.pop("k")] = r
        _MODELS["_c"] = d
    return _MODELS["_c"]


def _put(k, v):
    _cache()[k] = v
    CACHE.mkdir(parents=True, exist_ok=True)
    with GEN_CACHE.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"k": k, **v}, ensure_ascii=False) + "\n")


def _generate(question, ctx, retriever, top_score, gen_model):
    """서비스와 같은 프롬프트·후처리. rerank/hybrid 는 서비스처럼 관련성 게이트 적용."""
    from src import config
    from src.llm import ANSWER_SYSTEM_PROMPT, OFF_DOMAIN_REPLY, build_answer_prompt, clean_answer, ground_answer
    from eval_rag_hparams import _ollama
    texts = [c["text"] for c in ctx]
    if not texts or (retriever in ("rerank", "hybrid", "hyde") and top_score < config.RAG_MIN_RELEVANCE):
        return OFF_DOMAIN_REPLY, []
    raw = _ollama(gen_model, build_answer_prompt(question, texts), system=ANSWER_SYSTEM_PROMPT, num_predict=256)
    return ground_answer(clean_answer(raw), texts), ctx


def _robust_chat_json(kit_chat_json, rag):
    """키트의 chat_json 을 먼저 그대로 부르고, 실패하면(판정 모델이 같은 토큰을 반복해 Ollama 가
    'token repeat limit' 로 끊는 경우, JSON 형식 오류) 같은 지시문·입력으로 반복 억제 옵션만 바꿔 다시 부른다.
    판정 기준(지시문)과 채점 방식은 바꾸지 않는다."""
    import urllib.request

    def call(model, instruction, data):
        try:
            return kit_chat_json(model, instruction, data)
        except (RuntimeError, ValueError):
            pass
        for temp in (0.2, 0.5):
            body = {"model": model, "stream": False, "format": "json",
                    "options": {"temperature": temp, "repeat_penalty": 1.15, "num_predict": 1024},
                    "messages": [{"role": "system", "content": instruction},
                                 {"role": "user", "content": json.dumps(data, ensure_ascii=False)}]}
            req = urllib.request.Request(f"{rag.OLLAMA_URL.rstrip('/')}/api/chat",
                                         data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
                                         headers={"Content-Type": "application/json"}, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=180) as res:
                    out = json.loads(json.load(res)["message"]["content"])
                if isinstance(out, dict):
                    return out
            except Exception:                                    # 다음 설정으로 한 번 더
                continue
        raise RuntimeError("judge failed after retries")
    return call


def evaluate_configs(jobs, use_llm, gen_model, judge_model):
    """jobs = [(name, retriever, index, questions, k, split)] → 문항별 행 목록들."""
    _, ev, _, rag = _kit()
    from eval_rag_hparams import _unload
    out = []
    for name, retriever, index, qs, k, split in jobs:
        rows = []
        for q in qs:
            t0 = time.perf_counter()
            res = index.search(q["question"], k)
            ms = (time.perf_counter() - t0) * 1000
            ms += getattr(index, "extra_ms", 0.0)          # HyDE: 캐시에서 꺼낸 가상 문단은 만들 때 걸린 시간을 더함
            rows.append({"split": split, "config": name, "id": q["id"], "question": q["question"],
                         "answerable": q["answerable"], "retrieved": [x["id"] for x in res],
                         "retrieved_scores": [x["score"] for x in res], "gold_spans": q["spans"],
                         "search_ms": ms, **ev.retrieval_metrics(index, res, q["spans"], k),
                         "_res": res, "_q": q, "_retriever": retriever})
        out.append(rows)
    if not use_llm:
        return out
    # 1단계: 생성 모델만
    _unload(judge_model)
    for rows in out:
        for r in rows:
            key = json.dumps(["gen", gen_model, r["config"], r["id"]], ensure_ascii=False)
            if key not in _cache():
                t0 = time.perf_counter()
                top = r["_res"][0]["score"] if r["_res"] else 0.0
                ans, used = _generate(r["question"], r["_res"], r["_retriever"], top, gen_model)
                _put(key, {"answer": ans, "context": rag.build_context(used),
                           "generation_ms": (time.perf_counter() - t0) * 1000})
    # 2단계: 판정 모델만 (키트의 judge_answer 그대로, chat_json 만 재시도 가능하게 감쌈)
    _unload(gen_model)
    if not getattr(ev.chat_json, "_robust", False):
        ev.chat_json = _robust_chat_json(ev.chat_json, rag)
        ev.chat_json._robust = True
    for rows in out:
        for r in rows:
            g = _cache()[json.dumps(["gen", gen_model, r["config"], r["id"]], ensure_ascii=False)]
            jkey = json.dumps(["judge", judge_model, r["config"], r["id"], g["answer"]], ensure_ascii=False)
            old = _cache().get(jkey)
            if old is None or str(old.get("correctness_reason", "")).startswith("judge error"):   # 예전 실패 기록은 다시 판정
                try:
                    j = ev.judge_answer(r["_q"], g["answer"], g["context"])
                except (RuntimeError, ValueError) as e:           # 재시도 후에도 실패 → 정확성·충실성 집계에서 제외
                    j = {"judge_error": str(e), "claims": [], "faithfulness_pct": None}
                    print(f"  [판정 실패] {r['config']} {r['id']}: {e}", flush=True)
                _put(jkey, j)
            r.update(answer=g["answer"], context=g["context"], generation_ms=g["generation_ms"],
                     response_ms=r["search_ms"] + g["generation_ms"], **_cache()[jkey])
    _unload(judge_model)
    return out


def cmd_run(args):
    _, ev, _, _ = _kit()
    from src import config
    docs = _load_txt()
    labels = _validated(docs, strict=False)
    dev = [r for r in labels if r["split"] == "dev"]
    test = [r for r in labels if r["split"] == "test"]
    if any(not any(r["answerable"] for r in s) for s in (dev, test)):
        sys.exit("dev 와 test 각각에 답변 가능한 문항이 하나 이상 필요합니다.")
    configs = [tuple(c) for c in json.loads(CONFIGS.read_text(encoding="utf-8"))]
    configs = list(dict.fromkeys(configs))
    if args.only:
        configs = [c for c in configs if c[0] in args.only]
    gen_model = args.gen or config.LLM_MODEL
    judge_model = _os.environ["OLLAMA_JUDGE_MODEL"]
    indexes, built = {}, {}

    def index_for(cfg):
        retriever, chunker, size, overlap, _k = cfg
        key = (retriever, chunker, size, overlap)
        if key not in indexes:
            ck = (chunker, size, overlap)
            chunks = built.setdefault(ck, make_index_chunks(chunker, docs, size, overlap))
            t0 = time.perf_counter()
            indexes[key] = (make_index(retriever, chunks, f"{chunker}{size}o{overlap}"),
                            (time.perf_counter() - t0) * 1000)
        return indexes[key]

    def name(cfg):
        return f"{cfg[0]}_{cfg[1]}_" + ev.config_name(cfg[2:])

    def run_split(cfgs, qs, split):
        jobs = [(name(c), c[0], index_for(c)[0], qs, c[4], split) for c in cfgs]
        rows_list = evaluate_configs(jobs, args.llm, gen_model, judge_model)
        res = []
        for c, rows in zip(cfgs, rows_list):
            for r in rows:
                for x in ("_res", "_q", "_retriever"):
                    r.pop(x, None)
            s = ev.summarize(rows)
            if args.llm:
                s["answer_correctness_n"] = sum("correct" in r for r in rows)
                s["judge_errors_n"] = sum("judge_error" in r for r in rows)
            idx, build_ms = index_for(c)
            res.append(({"split": split, "config": name(c), "retriever": c[0], "chunker": c[1],
                         "chunks": len(idx.chunks), "index_build_ms": build_ms, **s}, rows))
            print(split, name(c), ev.show_summary(s), flush=True)
        return res

    dev_res = run_split(configs, dev, "dev")
    cand = []
    for c, (s, _rows) in zip(configs, dev_res):
        er = s["evidence_recall_at_k"] or 0.0
        if args.llm:
            rank = (s["answer_correctness_pct"] or 0.0, er, -(s["mean_response_ms"] or 0.0))
        else:
            rank = (er, s["mrr_at_k"] or 0.0, -(s["mean_search_ms"] or 0.0))
        cand.append((rank, c))
    selected = max(cand, key=lambda x: x[0])[1]
    print("Selected on dev:", name(selected))
    test_res = run_split(list(dict.fromkeys((configs[0], selected))), test, "test")

    out = KIT_DATA / "results" / args.out
    out.mkdir(parents=True, exist_ok=True)
    chunking = _kit()[0]
    chunking.save_jsonl(out / "runs.jsonl", [r for _s, rows in dev_res + test_res for r in rows])
    report = [s for s, _rows in dev_res + test_res]
    with (out / "summary.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(report[0]))
        w.writeheader()
        w.writerows(report)
    r_, ch, size, ov, k = selected
    (out / "selected_config.json").write_text(json.dumps({
        "retriever": r_, "chunker": ch, "size": size, "overlap": ov, "top_k": k,
        "model": gen_model if args.llm else None, "judge_model": judge_model if args.llm else None,
        "selection_mode": "llm" if args.llm else "retrieval", "baseline": name(configs[0]),
        "labels": str(LABELS), "n_labels": len(labels)}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    _report(out, report, name(configs[0]), name(selected), args.llm, len(dev), len(test), gen_model, judge_model)
    print("Results saved to:", out)


def _report(out, report, base, sel, llm, n_dev, n_test, gen_model, judge_model):
    def f(v, pct=False):
        if v is None:
            return "—"
        return f"{v:.1f}" if pct else (f"{v:.3f}" if isinstance(v, float) and v <= 1.0 else f"{v:,.0f}")
    cols = [("precision_at_k", "P@k", 0), ("recall_at_k", "R@k", 0), ("hit_at_k", "Hit@k", 0),
            ("mrr_at_k", "MRR@k", 0), ("evidence_recall_at_k", "근거회수@k", 0),
            ("all_evidence_at_k", "근거전부@k", 0), ("mean_search_ms", "검색 ms", 0)]
    if llm:
        cols += [("answer_correctness_pct", "정확성 %", 1), ("faithfulness_pct", "충실성 %", 1),
                 ("mean_generation_ms", "생성 ms", 0), ("mean_response_ms", "응답 ms", 0),
                 ("judge_errors_n", "판정실패", 0)]
    lines = ["# 교수님 Sparse RAG 키트 기준 평가 (eval_kit.py)", "",
             f"- 라벨: `{LABELS}` (dev {n_dev} · test {n_test}문항, 근거 구절은 AI 초안 + 팀원 검토 대상)",
             f"- 기준선(첫 설정): `{base}` · dev 선택: `{sel}`",
             f"- 선택 규칙: " + ("정확성 → 근거회수율 → 응답시간" if llm else "근거회수율 → MRR → 검색시간")]
    if llm:
        lines.append(f"- 생성 `{gen_model}` (서비스 프롬프트), 판정 `{judge_model}` (키트 judge_answer, 사람 판정 아님)")
    lines += ["", "| split | 설정 | 청크 수 | " + " | ".join(c[1] for c in cols) + " |",
              "|---|---|---|" + "---|" * len(cols)]
    for s in report:
        lines.append(f"| {s['split']} | `{s['config']}` | {s['chunks']:,} | " +
                     " | ".join(f(s.get(c[0]), c[2]) for c in cols) + " |")
    lines += ["", "R@k 는 근거를 온전히 담은 청크가 하나도 없으면 미정의(— 또는 n 감소), 답변 불가 문항은 검색 지표에서 제외(키트 규칙)."]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("export")
    d = sub.add_parser("draft-labels")
    d.add_argument("--force", action="store_true")
    sub.add_parser("check")
    r = sub.add_parser("run")
    r.add_argument("--llm", action="store_true", help="답변 생성 + 정확성·충실성 판정까지")
    r.add_argument("--gen", help="답변 모델 (기본: 서비스 LLM_MODEL)")
    r.add_argument("--only", nargs="*", help="이 검색기만 (sparse dense rerank hybrid)")
    r.add_argument("--out", default="retrieval", help="결과 폴더 이름 (data/eval/kit/results/<out>)")
    a = ap.parse_args()
    {"export": cmd_export, "draft-labels": cmd_draft_labels, "check": cmd_check, "run": cmd_run}[a.cmd](a)


if __name__ == "__main__":
    main()
