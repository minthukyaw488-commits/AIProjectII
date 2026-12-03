"""RAG 하이퍼파라미터 탐색 — 강의 Week 15 p.12~15 기준으로 평가하고 가장 좋은 설정을 고른다.

  p.12 검색 평가   : Precision@k · Recall@k · Hit@k · MRR@k
  p.13 답변 정확도 : Answer Correctness = 맞은 답 수 / 전체 질문 수
  p.14 충실도      : Faithfulness = (LLM에 준 자료로 뒷받침되는 주장 수 / 전체 주장 수)
  p.15 하이퍼파라미터: 청크 크기 · 청크 겹침 · Top-k(LLM에 넘기는 조각 수) —
                     같은 검증 질문으로 비교해 검색 품질 · 답변 정확도 · 응답 시간의 균형으로 고른다.
  p.11 하이브리드 검색: BM25 + dense(bge-m3) 후보를 RRF 로 합친 뒤 재정렬 (src/bm25.py).
                     청크 설정마다 dense 만 / 하이브리드 두 가지를 같은 조건으로 비교한다.

단계 (서버에서 순서대로)
  1) python3 evaluation/eval_rag_hparams.py dump        # GPU. 청크 크기 × 겹침마다 메모리 인덱스 → 질문별 후보 20개·재랭커 점수·검색 시간
                                             #   (운영 Chroma 인덱스는 건드리지 않음. 이미 만든 설정은 건너뜀)
  2) python3 evaluation/eval_rag_hparams.py retrieval   # 수 초. 4-fold: 검증 MRR@5 로 (청크, 겹침) 선택 → 테스트에서 P/R/Hit/MRR@k
  3) python3 evaluation/eval_rag_hparams.py generate    # Ollama. 상위 검색 설정 × Top-k(1·3·5)로 답변 생성 → 판정 모델이 정확도·충실도 채점
                                             #   검증 질문으로 고르고, 테스트 질문에서 딱 한 번 보고
결과: data/eval/hparam_report.md (사람용), data/eval/hparam_results.json (원자료)

정의(정직하게 밝혀 둘 한계)
  · 관련 조각 = 질문의 정답 키워드(gold_keyword)를 담은 조각 (eval_cv.py 의 Hit@k 와 같은 기준).
  · Recall@k 의 분모 = 후보 20개 안의 관련 조각 수(풀링 기준). 전체 색인에는 같은 키워드가 수백 개라
    전체 기준 재현율은 의미가 없어서다.
  · 순위 = 재랭커 점수 + 라벨 가점(운영 코드북 값). 청크 설정만 바꾸고 나머지는 운영과 같게 둔다.
  · Answer Correctness 의 참고 답은 주제별 정답 요약(gold_answer)과 핵심 사실(facts) — AI 초안을 팀원이 검토한 것.
  · 판정은 로컬 판정 모델(기본 exaone3.5:7.8b)이 한다. 사람 판정이 아니므로 일부는 사람이 다시 확인한다.
"""
from __future__ import annotations

import os as _os, sys as _sys  # 저장소 루트 기준으로 실행(어느 폴더에서 실행해도 같게)
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path.insert(0, _ROOT)        # `from src import ...`
_os.chdir(_ROOT)                  # data/... 상대경로

import argparse
import json
import statistics as st
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import eval_cv as E
from src import topic_labels as TL

EVAL_DIR = Path("data/eval")
HP_CACHE = EVAL_DIR / "hp_cache"
RESULTS = EVAL_DIR / "hparam_results.json"
GEN_CACHE = HP_CACHE / "gen_cache.jsonl"          # generate 이어하기용(답변·판정)
REPORT = EVAL_DIR / "hparam_report.md"
POOL = 20
KS = (1, 3, 5)
CHUNKS = [200, 300, 400, 600, 800]
OVERLAPS = [0.0, 0.1, 0.2, 0.3]              # 청크 크기 대비 겹침 비율 (운영 = 400자 · 80자 = 0.2)
TOPKS = [1, 3, 5]                            # LLM에 넘기는 조각 수 (운영 = 3)
CURRENT = (400, 0.2, False)                  # (청크, 겹침 비율, 하이브리드 여부)
SEED, FOLDS = 42, 4                          # tune.py 와 같은 분할


def _slug(c: int, o: float, hyb: bool = False) -> str:
    return f"c{c}_o{int(round(o * 100)):02d}" + ("_hyb" if hyb else "")


def _name(key) -> str:
    return f"청크 {key[0]} · 겹침 {key[1]:.0%}" + (" · 하이브리드" if key[2] else "")


# ══════════════════════════════════════════════════════════════════════
# 1) dump
# ══════════════════════════════════════════════════════════════════════
def _build_index(chunk: int, ratio: float, emb):
    import numpy as np
    from src.rag_pipeline import chunk_text, is_low_quality, load_documents
    overlap = int(round(chunk * ratio))
    chunks = []
    for doc in load_documents():                       # 운영과 같은 문서(현황 명단 제외 규칙 포함)
        for _pg, seg in doc["segments"]:
            for c in chunk_text(seg, chunk_size=chunk, overlap=overlap):
                if not is_low_quality(c):
                    chunks.append(c)
    t0 = time.time()
    mat = np.asarray(emb.encode(chunks), dtype="float32")
    mat /= (np.linalg.norm(mat, axis=1, keepdims=True) + 1e-9)
    return chunks, mat, overlap, time.time() - t0


def cmd_dump(args):
    import numpy as np
    from src import config
    from src.embeddings import EmbeddingModel
    from src.reranker import Reranker
    rows = [r for r in E._load_jsonl(E.GT_FILE) if r["scope"] == "in"]
    emb = EmbeddingModel(config.EMBED_MODEL)
    rr = Reranker()
    if not rr.available:
        sys.exit("재랭커를 불러오지 못했습니다(운영과 같은 조건이 아님). GPU 서버에서 실행하세요.")
    HP_CACHE.mkdir(parents=True, exist_ok=True)
    grid = [(c, o) for c in args.chunks for o in args.overlaps]
    print(f"[dump] {len(grid)}개 설정 · 복지 질문 {len(rows)}개 · 임베딩 {config.EMBED_MODEL} · 재랭커 {rr.model_name}")
    from src.bm25 import BM25, rrf
    for n, (c, o) in enumerate(grid, 1):
        paths = {h: HP_CACHE / f"{_slug(c, o, h)}.json" for h in (False, True)}
        if all(p.exists() for p in paths.values()) and not args.force:
            print(f"  [{n}/{len(grid)}] {paths[False].name} 있음 → 건너뜀")
            continue
        chunks, mat, overlap, t_idx = _build_index(c, o, emb)
        t0 = time.time()
        bm = BM25().fit(chunks)
        t_bm = time.time() - t0
        outs = {False: [], True: []}
        for r in rows:
            t0 = time.time()
            v = np.asarray(emb.encode([r["q"]])[0], dtype="float32")
            v /= (np.linalg.norm(v) + 1e-9)
            sims = mat @ v
            dense = [int(i) for i in np.argsort(-sims)[:POOL]]
            t_dense = time.time() - t0
            t0 = time.time()
            sparse = [i for i, _s in bm.search(r["q"], POOL)]
            hybrid = rrf([dense, sparse], k=60, n=POOL)          # 두 순위를 RRF 로 합침 → 후보 20개
            t_fuse = time.time() - t0
            for h, idx in ((False, dense), (True, hybrid)):
                cands = [{"text": chunks[i], "emb": float(sims[i]), "bm25_rank": (sparse.index(i) + 1
                          if i in sparse else None)} for i in idx]
                t1 = time.time()
                scores = dict(rr.rerank(r["q"], [x["text"] for x in cands]))
                t_retr = t_dense + (t_fuse if h else 0.0) + (time.time() - t1)
                outs[h].append({**r, "cands": cands, "rerank": [float(scores[j]) for j in range(len(cands))],
                                "t_retr": t_retr})
        for h, out in outs.items():
            meta = {"chunk": c, "overlap_ratio": o, "overlap": overlap, "hybrid": h, "n_chunks": len(chunks),
                    "index_sec": round(t_idx + (t_bm if h else 0.0), 1), "created": time.strftime("%Y-%m-%d %H:%M")}
            paths[h].write_text(json.dumps({"meta": meta, "rows": out}, ensure_ascii=False), encoding="utf-8")
        print(f"  [{n}/{len(grid)}] 청크 {c}자 · 겹침 {overlap}자 → 조각 {len(chunks)}개, 색인 {t_idx:.0f}s "
              f"(+BM25 {t_bm:.1f}s), 질문당 검색 dense {st.mean(x['t_retr'] for x in outs[False]) * 1000:.0f}ms "
              f"/ 하이브리드 {st.mean(x['t_retr'] for x in outs[True]) * 1000:.0f}ms")


# ══════════════════════════════════════════════════════════════════════
# 2) retrieval — p.12 지표, 4-fold
# ══════════════════════════════════════════════════════════════════════
def _load_caches():
    caches = {}
    for p in sorted(HP_CACHE.glob("c*_o*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        caches[(d["meta"]["chunk"], d["meta"]["overlap_ratio"], bool(d["meta"].get("hybrid")))] = d
    if not caches:
        sys.exit("hp_cache 가 비어 있습니다. 먼저 `python3 evaluation/eval_rag_hparams.py dump`")
    return caches


def _codebook():
    from src import config
    return {"k": config.LABEL_KNN_K, "tau": config.LABEL_KNN_TAU,
            "w": config.RAG_KEYWORD_BOOST, "gate": config.RAG_MIN_RELEVANCE}


def _order(r, flags, w):
    base = r["rerank"]
    return sorted(range(len(r["cands"])), key=lambda i: base[i] + (w if flags[i] else 0.0), reverse=True)


def _retrieval_metrics(prepped, w) -> dict:
    acc = {f"{m}@{k}": [] for m in ("P", "R", "Hit", "MRR") for k in KS}
    acc["Pool@20"] = []                                          # 재정렬 전 후보 20개 안에 정답 조각이 있나
    t = []
    for r, _lab, flags in prepped:
        order = _order(r, flags, w)
        rel = [r["gold_keyword"] in r["cands"][i]["text"] for i in order]
        n_rel = sum(rel)                                       # 후보 20개 안의 관련 조각 수(풀링)
        acc["Pool@20"].append(1.0 if n_rel else 0.0)
        first = next((i + 1 for i, x in enumerate(rel) if x), None)
        for k in KS:
            hits = sum(rel[:k])
            acc[f"P@{k}"].append(hits / k)
            acc[f"R@{k}"].append(hits / n_rel if n_rel else 0.0)
            acc[f"Hit@{k}"].append(1.0 if hits else 0.0)
            acc[f"MRR@{k}"].append(1.0 / first if first and first <= k else 0.0)
        t.append(r["t_retr"])
    out = {m: st.mean(v) for m, v in acc.items()}
    out["t_retr_ms"] = st.mean(t) * 1000
    return out


def _folds(rows_by_q):
    """tune.py 와 같은 4-fold(200문항 기준)를 만든 뒤 복지 질문만 남긴다."""
    allrows = E._load_jsonl(E.GT_FILE)
    out = []
    for tr, va, te in E.split_kfold(allrows, FOLDS, SEED):
        pick = lambda rs: [r["q"] for r in rs if r["scope"] == "in" and r["q"] in rows_by_q]  # noqa: E731
        out.append((tr, pick(va), pick(te)))         # 학습은 tune.py 처럼 범위 밖 질문까지 전부 사용
    return out


def cmd_retrieval(args):
    caches = _load_caches()
    cb = _codebook()
    any_rows = next(iter(caches.values()))["rows"]
    folds = _folds({r["q"] for r in any_rows})
    allrows = E._load_jsonl(E.GT_FILE)
    per = {key: {r["q"]: r for r in d["rows"]} for key, d in caches.items()}
    res = {"codebook": cb, "settings": {}, "folds": []}
    val_scores = {key: [] for key in caches}
    for fi, (tr, va, te) in enumerate(folds):
        fb = E.fit_fallback(tr, cb["k"])
        fold = {"val": {}, "test": {}}
        for key in caches:
            pv = E._prep([per[key][q] for q in va], fb, cb["tau"])
            pt = E._prep([per[key][q] for q in te], fb, cb["tau"])
            fold["val"][key] = _retrieval_metrics(pv, cb["w"])
            fold["test"][key] = _retrieval_metrics(pt, cb["w"])
            val_scores[key].append(fold["val"][key])
        best = max(caches, key=lambda k: (fold["val"][k]["MRR@5"], fold["val"][k]["Hit@3"]))
        fold["chosen"] = best
        res["folds"].append(fold)
        print(f"  fold {fi + 1}: 검증 MRR@5 최고 = {_name(best)} "
              f"({fold['val'][best]['MRR@5']:.3f}) → 테스트 MRR@5 {fold['test'][best]['MRR@5']:.3f}")
    # 폴드별로 고른 설정의 테스트 성능(정직한 추정) vs 현재 운영(400·20%)
    fold_tests = [{"test": f["test"]} for f in res["folds"]]
    sel = [f["test"][f["chosen"]] for f in res["folds"]]
    cur = [f["test"][CURRENT] for f in res["folds"]] if CURRENT in caches else []
    res["cv_selected_test"] = {m: _ms([x[m] for x in sel]) for m in sel[0]}
    if cur:
        res["cv_current_test"] = {m: _ms([x[m] for x in cur]) for m in cur[0]}
    # 서비스에 쓸 설정 = 4개 검증 폴드 평균 MRR@5 최고 (tune.py 코드북과 같은 방식)
    mean_val = {key: {m: st.mean(x[m] for x in v) for m in v[0]} for key, v in val_scores.items()}
    ranked = sorted(caches, key=lambda k: (mean_val[k]["MRR@5"], mean_val[k]["Hit@3"]), reverse=True)
    res["val_mean"] = {f"{k[0]}|{k[1]}|{int(k[2])}": mean_val[k] for k in caches}
    res["ranked"] = [list(k) for k in ranked]
    res["meta"] = {f"{k[0]}|{k[1]}|{int(k[2])}": caches[k]["meta"] for k in caches}
    # 같은 청크 설정에서 dense 만 vs 하이브리드 — 폴드별 테스트 (하이브리드 효과만 따로 보기)
    pairs = [k for k in caches if not k[2] and (k[0], k[1], True) in caches]
    res["hybrid_vs_dense"] = {}
    for k in pairs:
        h = (k[0], k[1], True)
        res["hybrid_vs_dense"][f"{k[0]}|{k[1]}"] = {
            "dense": {m: _ms([f["test"][k][m] for f in fold_tests]) for m in fold_tests[0]["test"][k]},
            "hybrid": {m: _ms([f["test"][h][m] for f in fold_tests]) for m in fold_tests[0]["test"][h]}}
    res["folds"] = [{"chosen": list(f["chosen"])} for f in res["folds"]]
    _save(res, "retrieval")
    print("\n검증 평균 순위 (MRR@5):")
    for k in ranked[:8]:
        m = mean_val[k]
        tag = "  ← 현재 운영" if k == CURRENT else ""
        print(f"  {_name(k):<24}  MRR@5 {m['MRR@5']:.3f}  Hit@1 {m['Hit@1']:.3f}  Pool@20 {m['Pool@20']:.3f}  "
              f"Hit@3 {m['Hit@3']:.3f}  P@3 {m['P@3']:.3f}  R@5 {m['R@5']:.3f}  "
              f"검색 {m['t_retr_ms']:.0f}ms{tag}")
    print("\n같은 청크 설정에서 dense 만 vs 하이브리드 (4-fold 테스트 평균):")
    for kk, d in res["hybrid_vs_dense"].items():
        c, o = kk.split("|")
        a, b = d["dense"], d["hybrid"]
        print(f"  청크 {c} · 겹침 {float(o):.0%}:  Hit@1 {a['Hit@1'][0]:.1%} → {b['Hit@1'][0]:.1%}  "
              f"Hit@3 {a['Hit@3'][0]:.1%} → {b['Hit@3'][0]:.1%}  MRR@5 {a['MRR@5'][0]:.3f} → {b['MRR@5'][0]:.3f}  "
              f"Pool@20 {a['Pool@20'][0]:.1%} → {b['Pool@20'][0]:.1%}  검색 {a['t_retr_ms'][0]:.0f} → {b['t_retr_ms'][0]:.0f}ms")
    _print_test("폴드별 선택 설정의 테스트(4-fold)", res["cv_selected_test"])
    if cur:
        _print_test("현재 운영(400자·20%·dense)의 테스트(4-fold)", res["cv_current_test"])
    _write_report()


def _ms(vals):
    return [st.mean(vals), st.pstdev(vals) if len(vals) > 1 else 0.0]


def _print_test(title, d):
    print(f"\n{title}:")
    for k in KS:
        print(f"  k={k}:  P {d[f'P@{k}'][0]:.1%}  R {d[f'R@{k}'][0]:.1%}  "
              f"Hit {d[f'Hit@{k}'][0]:.1%}±{d[f'Hit@{k}'][1]:.1%}  MRR {d[f'MRR@{k}'][0]:.3f}")


# ══════════════════════════════════════════════════════════════════════
# 3) generate — p.13 정확도 · p.14 충실도 · 응답 시간, Top-k 포함
# ══════════════════════════════════════════════════════════════════════
JUDGE_PROMPT = """당신은 RAG 답변 채점자입니다. 아래를 읽고 JSON 한 줄만 출력하세요.

[질문]
{q}

[참고 답 — 정답 기준]
{ref}

[LLM에 준 자료]
{ctx}

[생성된 답변]
{ans}

채점 규칙
1) correct: 생성된 답변이 질문이 묻는 정보를 참고 답과 같은 사실로 정확히 주면 1, 틀린 사실이 있거나
   묻는 정보를 주지 않았거나 '주민센터에 문의하세요'만 말하면 0. 표현이 달라도 사실이 같으면 1.
2) claims: 생성된 답변을 사실 주장 단위로 나눈다. 각 주장이 [LLM에 준 자료]에 적힌 내용으로
   뒷받침되면 supported=true, 자료에 없거나 다르면 false. '문의하세요' 같은 안내 문장은 주장에서 뺀다.
출력 형식: {{"correct": 0 또는 1, "claims": [{{"text": "주장", "supported": true}}]}}"""


def _ollama(model, prompt, system="", fmt=None, num_predict=400):
    from src import config
    body = {"model": model, "prompt": prompt, "system": system, "stream": False, "keep_alive": "30m",
            "options": {"temperature": 0, "num_predict": num_predict}}
    if fmt:
        body["format"] = fmt
    req = urllib.request.Request(f"{config.OLLAMA_HOST.rstrip('/')}/api/generate",
                                 data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    for attempt in range(12):                     # Ollama 가 재시작되는 동안(연결 거부) 최대 ~3분 기다림
        try:
            with urllib.request.urlopen(req, timeout=300) as resp:
                return json.loads(resp.read())["response"]
        except (urllib.error.URLError, ConnectionError) as e:
            if attempt == 11:
                raise
            print(f"  [ollama] 연결 실패({e}) → 15초 후 재시도 {attempt + 1}/11", flush=True)
            time.sleep(15)


def _installed():
    from src import config
    with urllib.request.urlopen(f"{config.OLLAMA_HOST.rstrip('/')}/api/tags", timeout=5) as resp:
        return {m["name"] for m in json.loads(resp.read()).get("models", [])}


def _answer(r, flags, cb, topk, gen_model):
    from src.llm import (ANSWER_SYSTEM_PROMPT, OFF_DOMAIN_REPLY, build_answer_prompt,
                         clean_answer, ground_answer)
    order = _order(r, flags, cb["w"])
    ctx = [r["cands"][i]["text"] for i in order[:topk]]
    top = r["rerank"][order[0]] if order else 0.0
    t0 = time.time()
    if top < cb["gate"]:
        return OFF_DOMAIN_REPLY, [], 0.0
    raw = _ollama(gen_model, build_answer_prompt(r["q"], ctx), system=ANSWER_SYSTEM_PROMPT, num_predict=256)
    return ground_answer(clean_answer(raw), ctx), ctx, time.time() - t0


def _judge(r, ans, ctx, judge_model):
    ref = f"{r.get('gold_answer', '')}\n핵심 사실: {', '.join(r.get('facts', []))}"
    joined = "\n\n".join(f"[{i + 1}] {c}" for i, c in enumerate(ctx)) or "(자료 없음)"
    for _ in range(2):
        try:
            d = json.loads(_ollama(judge_model, JUDGE_PROMPT.format(q=r["q"], ref=ref, ctx=joined, ans=ans),
                                   fmt="json", num_predict=600))
            claims = [c for c in d.get("claims", []) if isinstance(c, dict)]
            return int(d.get("correct", 0)) == 1, claims
        except (ValueError, TypeError, AttributeError):  # JSON 형식 오류만 재시도. 연결 오류는 위로 올림
            continue
    return False, None                                     # 판정 실패 → 오답 처리, 충실도 제외


_GEN_DONE: dict | None = None


def _gen_cache_load() -> dict:
    """hp_cache/gen_cache.jsonl: (생성 모델, 판정 모델, 설정, top-k, 질문) → 답변·판정. 중간에 끊겨도 이어서 실행."""
    global _GEN_DONE
    if _GEN_DONE is None:
        _GEN_DONE = {}
        if GEN_CACHE.exists():
            for line in GEN_CACHE.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    d = json.loads(line)
                    _GEN_DONE[d.pop("k")] = d
    return _GEN_DONE


def _unload(model):
    """Ollama 에서 모델을 내림(keep_alive=0). RAM 15GB·swap 없음 → 2.4B 와 7.8B 를 동시에 올리면 OOM."""
    from src import config
    req = urllib.request.Request(f"{config.OLLAMA_HOST.rstrip('/')}/api/generate",
                                 data=json.dumps({"model": model, "keep_alive": 0}).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            resp.read()
    except Exception:
        pass


def _cache_put(k, v):
    _gen_cache_load()[k] = v
    with GEN_CACHE.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"k": k, **v}, ensure_ascii=False) + "\n")


def _gen_eval_many(jobs, cb, gen_model, judge_model, log):
    """jobs = [(prepped, key, topk)]. 1단계: 생성 모델로 전부 답변 → 내림. 2단계: 판정 모델로 전부 채점 → 내림.
    모델을 한 번에 하나만 메모리에 두고, 결과는 gen_cache.jsonl 에 한 줄씩 저장(끊겨도 이어서 실행)."""
    done = _gen_cache_load()
    ak = lambda key, topk, q: json.dumps(["ans", gen_model, list(key), topk, q], ensure_ascii=False)
    jk = lambda a: json.dumps(["judge", judge_model, a], ensure_ascii=False)

    todo = sum(ak(key, k, r["q"]) not in done for p, key, k in jobs for r, _, _ in p)
    if todo:
        _unload(judge_model)
        print(f"  [1단계] 답변 생성 {todo}개 ({gen_model})", flush=True)
    for prepped, key, topk in jobs:
        for r, _lab, flags in prepped:
            a = ak(key, topk, r["q"])
            if a not in done:
                ans, ctx, t = _answer(r, flags, cb, topk, gen_model)
                _cache_put(a, {"answer": ans, "ctx": ctx, "sec": t})
                n_new = getattr(_gen_eval_many, "_n", 0) + 1
                _gen_eval_many._n = n_new
                if n_new % 25 == 0:
                    print(f"    답변 {n_new}개 완료", flush=True)

    todo = sum(jk(ak(key, k, r["q"])) not in done and bool(done[ak(key, k, r["q"])]["ctx"])
               for p, key, k in jobs for r, _, _ in p)
    if todo:
        _unload(gen_model)
        print(f"  [2단계] 판정 {todo}개 ({judge_model})", flush=True)
    out = []
    for prepped, key, topk in jobs:
        correct, faith, times, fails = [], [], [], 0
        for r, _lab, _flags in prepped:
            a = ak(key, topk, r["q"])
            d = done[a]
            j = jk(a)
            if not d["ctx"]:                                # 게이트에서 거절 → 판정 없이 오답
                ok, claims = False, []
            elif j in done:
                ok, claims = done[j]["correct"], done[j]["claims"]
            else:
                ok, claims = _judge(r, d["answer"], d["ctx"], judge_model)
                _cache_put(j, {"correct": ok, "claims": claims})
                n_new = getattr(_gen_eval_many, "_j", 0) + 1
                _gen_eval_many._j = n_new
                if n_new % 25 == 0:
                    print(f"    판정 {n_new}개 완료", flush=True)
            if claims is None:
                fails += 1
            elif claims:
                faith.append(sum(bool(c.get("supported")) for c in claims) / len(claims))
            correct.append(ok)
            times.append(d["sec"])
            log.append({"setting": [key[0], key[1], key[2], topk], "q": r["q"], "answer": d["answer"],
                        "correct": ok, "claims": claims, "sec": round(d["sec"], 2)})
        out.append({"answer_correctness": st.mean(correct), "faithfulness": st.mean(faith) if faith else 0.0,
                    "n_faith": len(faith), "judge_fail": fails, "gen_sec": st.mean(times), "n": len(correct)})
    if todo:
        _unload(judge_model)
    return out


def cmd_generate(args):
    from src import config
    res = json.loads(RESULTS.read_text(encoding="utf-8")) if RESULTS.exists() else {}
    if "ranked" not in res:
        sys.exit("먼저 `python3 evaluation/eval_rag_hparams.py retrieval` 를 실행하세요.")
    names = _installed()
    gen_model = args.gen or config.LLM_MODEL
    for m in (gen_model, args.judge):
        if m not in names:
            sys.exit(f"Ollama 에 {m} 가 없습니다:  ollama pull {m}")
    caches = _load_caches()
    cb = _codebook()
    keys = [tuple(k) for k in res["ranked"][:args.top]]
    if CURRENT in caches and CURRENT not in keys:
        keys.append(CURRENT)
    per = {key: {r["q"]: r for r in caches[key]["rows"]} for key in keys}
    folds = _folds(set(per[keys[0]]))
    tr, va, te = folds[args.fold]
    allrows = E._load_jsonl(E.GT_FILE)
    fb = E.fit_fallback(tr, cb["k"])
    va, te = va[:args.n], te[:args.n]
    print(f"[generate] 생성 {gen_model} · 판정 {args.judge} · fold {args.fold + 1} · 검증 {len(va)} / 테스트 {len(te)}문항")
    print(f"           후보: {[_name(k) for k in keys]} × Top-k {TOPKS}")
    log, val = [], {}
    jobs = []
    for key in keys:
        pv = E._prep([per[key][q] for q in va], fb, cb["tau"])
        jobs += [(pv, key, k) for k in TOPKS]
    for (_pv, key, k), m in zip(jobs, _gen_eval_many(jobs, cb, gen_model, args.judge, log)):
        val[(key, k)] = m
        print(f"  검증  {_name(key)} · Top-{k}:  정확도 {m['answer_correctness']:.1%}  "
              f"충실도 {m['faithfulness']:.1%} (n={m['n_faith']})  생성 {m['gen_sec']:.1f}s")
    obj = {s: (m["answer_correctness"] + m["faithfulness"]) / 2 for s, m in val.items()}
    best_obj = max(obj.values())
    near = [s for s in obj if obj[s] >= best_obj - args.tol]               # 차이가 작으면 더 빠른 쪽
    chosen = min(near, key=lambda s: val[s]["gen_sec"] + _retr_ms(caches, s[0]) / 1000)
    print(f"\n선택(검증): {_name(chosen[0])} · Top-{chosen[1]}  "
          f"(정확도+충실도 평균 {obj[chosen]:.1%}, 최고와 {args.tol:.0%}p 이내 중 가장 빠름)")
    test = {}
    cur_s = (CURRENT, 3)
    sets = [s for s in dict.fromkeys([chosen, cur_s]) if s[0] in per]
    tjobs = [(E._prep([per[s[0]][q] for q in te], fb, cb["tau"]), s[0], s[1]) for s in sets]
    for s, m in zip(sets, _gen_eval_many(tjobs, cb, gen_model, args.judge, log)):
        test[s] = m
        tag = "선택 설정" if s == chosen else "현재 운영"
        print(f"  테스트 [{tag}] {_name(s[0])} · Top-{s[1]}:  정확도 {m['answer_correctness']:.1%}  "
              f"충실도 {m['faithfulness']:.1%}  생성 {m['gen_sec']:.1f}s  판정실패 {m['judge_fail']}")
    res["generate"] = {
        "gen_model": gen_model, "judge_model": args.judge, "fold": args.fold + 1, "n_val": len(va),
        "n_test": len(te), "tol": args.tol,
        "val": [{"chunk": s[0][0], "overlap": s[0][1], "hybrid": s[0][2], "topk": s[1], **m} for s, m in val.items()],
        "chosen": {"chunk": chosen[0][0], "overlap": chosen[0][1], "hybrid": chosen[0][2], "topk": chosen[1]},
        "test": [{"chunk": s[0][0], "overlap": s[0][1], "hybrid": s[0][2], "topk": s[1],
                  "role": "chosen" if s == chosen else "current",
                  **m} for s, m in test.items()],
    }
    _save(res, "generate")
    (EVAL_DIR / "hparam_answers.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in log), encoding="utf-8")
    _write_report()


def _retr_ms(caches, key):
    return st.mean(r["t_retr"] for r in caches[key]["rows"]) * 1000


# ══════════════════════════════════════════════════════════════════════
def _save(res, stage):
    res.setdefault("created", {})[stage] = time.strftime("%Y-%m-%d %H:%M")
    RESULTS.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=list), encoding="utf-8")


def _write_report():
    res = json.loads(RESULTS.read_text(encoding="utf-8"))
    L = ["# RAG 하이퍼파라미터 탐색 (Week 15 p.12–15)", "",
         f"생성: {' · '.join(f'{k} {v}' for k, v in res.get('created', {}).items())} · 분할: tune.py 와 같은 4-fold(seed {SEED}), 복지 질문만 · "
         f"순위 = 재랭커 + 라벨 가점(코드북 {res.get('codebook')})", "",
         "관련 조각 = 정답 키워드를 담은 조각 · Recall 분모 = 후보 20개 안의 관련 조각 수(풀링 기준)", "",
         "## 1. 청크 크기 × 겹침 — 검증 평균 (p.12 지표, k = 1·3·5)", "",
         "| 청크 | 겹침 | 검색 | 조각 수 | MRR@5 | Hit@1 | Hit@3 | Hit@5 | P@3 | R@5 | Pool@20 | 검색(ms) |",
         "|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for k in res.get("ranked", []):
        key = f"{k[0]}|{k[1]}|{int(k[2])}"
        m, n_chunks = res["val_mean"][key], res["meta"].get(key, {}).get("n_chunks", "")
        L.append(f"| {k[0]} | {k[1]:.0%} | {'하이브리드' if k[2] else 'dense'} | {n_chunks} | {m['MRR@5']:.3f} | {m['Hit@1']:.1%} | {m['Hit@3']:.1%} | "
                 f"{m['Hit@5']:.1%} | {m['P@3']:.1%} | {m['R@5']:.1%} | {m['Pool@20']:.1%} | {m['t_retr_ms']:.0f} |")
    hv = res.get("hybrid_vs_dense", {})
    if hv:
        L += ["", "## 하이브리드 검색(BM25 + bge-m3, RRF) vs dense 만 — 같은 청크 설정, 4-fold 테스트 평균", "",
              "| 청크 | 겹침 | 검색 | Hit@1 | Hit@3 | MRR@5 | Pool@20 | 검색(ms) |", "|---:|---:|---|---:|---:|---:|---:|---:|"]
        for kk, d in hv.items():
            c, o = kk.split("|")
            for name in ("dense", "hybrid"):
                m = d[name]
                L.append(f"| {c} | {float(o):.0%} | {'하이브리드' if name == 'hybrid' else 'dense'} | {m['Hit@1'][0]:.1%} | "
                         f"{m['Hit@3'][0]:.1%} | {m['MRR@5'][0]:.3f} | {m['Pool@20'][0]:.1%} | {m['t_retr_ms'][0]:.0f} |")
    for title, key in (("폴드별로 검증에서 고른 설정 → 테스트", "cv_selected_test"),
                       ("현재 운영(400자 · 겹침 20%) → 테스트", "cv_current_test")):
        if key in res:
            d = res[key]
            L += ["", f"## {title} (4-fold 평균 ± 표준편차)", "", "| k | P@k | R@k | Hit@k | MRR@k |",
                  "|---:|---:|---:|---:|---:|"]
            for k in KS:
                L.append(f"| {k} | {d[f'P@{k}'][0]:.1%} | {d[f'R@{k}'][0]:.1%} | "
                         f"{d[f'Hit@{k}'][0]:.1%} ± {d[f'Hit@{k}'][1]:.1%} | {d[f'MRR@{k}'][0]:.3f} |")
    g = res.get("generate")
    if g:
        L += ["", f"## 2. Top-k 포함 답변 평가 (p.13 정확도 · p.14 충실도) — fold {g['fold']}, "
                  f"검증 {g['n_val']} / 테스트 {g['n_test']}문항", "",
              f"생성 {g['gen_model']} · 판정 {g['judge_model']} (자동 판정) · 선택 = (정확도+충실도)/2 최고와 "
              f"{g['tol']:.0%}p 이내 중 가장 빠른 설정", "",
              "| 구분 | 청크 | 겹침 | 검색 | Top-k | 정확도 | 충실도 | 생성(초) |", "|---|---:|---:|---|---:|---:|---:|---:|"]
        kind = lambda m: "하이브리드" if m.get("hybrid") else "dense"  # noqa: E731
        for m in g["val"]:
            L.append(f"| 검증 | {m['chunk']} | {m['overlap']:.0%} | {kind(m)} | {m['topk']} | "
                     f"{m['answer_correctness']:.1%} | {m['faithfulness']:.1%} | {m['gen_sec']:.1f} |")
        for m in g["test"]:
            L.append(f"| 테스트({'선택' if m['role'] == 'chosen' else '현재'}) | {m['chunk']} | {m['overlap']:.0%} | "
                     f"{kind(m)} | {m['topk']} | {m['answer_correctness']:.1%} | {m['faithfulness']:.1%} | "
                     f"{m['gen_sec']:.1f} |")
        c = g["chosen"]
        L += ["", f"**선택: 청크 {c['chunk']}자 · 겹침 {c['overlap']:.0%} · {kind(c)} · Top-{c['topk']}** "
                  "(테스트 수치는 선택 후 한 번만 측정)"]
    REPORT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"\n보고서: {REPORT}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dump")
    d.add_argument("--chunks", type=int, nargs="+", default=CHUNKS)
    d.add_argument("--overlaps", type=float, nargs="+", default=OVERLAPS)
    d.add_argument("--force", action="store_true", help="이미 만든 설정도 다시")
    sub.add_parser("retrieval")
    g = sub.add_parser("generate")
    g.add_argument("--top", type=int, default=2, help="검색 순위 상위 몇 개 설정을 답변까지 평가할지 (+ 현재 운영)")
    g.add_argument("--fold", type=int, default=0, help="쓸 fold (0~3)")
    g.add_argument("--n", type=int, default=40, help="검증·테스트 각각 최대 문항 수")
    g.add_argument("--gen", help="답변 모델 (기본: 운영 LLM_MODEL)")
    g.add_argument("--judge", default="exaone3.5:7.8b", help="판정 모델 (Ollama)")
    g.add_argument("--tol", type=float, default=0.02, help="이 차이 이내면 더 빠른 설정을 고름")
    args = ap.parse_args()
    {"dump": cmd_dump, "retrieval": cmd_retrieval, "generate": cmd_generate}[args.cmd](args)


if __name__ == "__main__":
    main()
