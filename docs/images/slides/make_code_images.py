"""발표용 코드 발췌 이미지(구문 강조 + 단계 번호). 원본 코드를 줄이고 '…'로 생략한 부분만 다르다."""
import sys
from PIL import Image, ImageDraw, ImageFont
from pygments.lexers import PythonLexer
from pygments.token import Token

FONT = "/usr/share/fonts/truetype/nanum/NanumGothicCoding.ttf"
FONT_B = "/usr/share/fonts/truetype/nanum/NanumGothicCodingBold.ttf"
S = 2                      # 2배 해상도
FS = 25 * S
LH = int(FS * 1.55)
PAD = 40 * S
GUT = 70 * S               # 왼쪽 번호 칸
BG, HL, FG = "#0F1B33", "#1B2D52", "#E6EDF7"
COL = {Token.Keyword: "#FF9E64", Token.Name.Function: "#7AA2F7", Token.Name.Builtin: "#7DCFFF",
       Token.Literal.String: "#9ECE6A", Token.Literal.Number: "#E0AF68", Token.Comment: "#8A9BB8",
       Token.Operator: "#C0CAF5", Token.Name.Class: "#7AA2F7"}
BADGE = "#E8A23A"


def color(tt):
    while tt not in COL and tt.parent is not None:
        tt = tt.parent
    return COL.get(tt, FG)


def render(lines, out, width_chars=86, title=""):
    """lines: [(code, marker or None, highlight bool)]"""
    f = ImageFont.truetype(FONT, FS)
    fb = ImageFont.truetype(FONT_B, int(FS * 0.9))
    W = int(PAD * 2 + GUT + max(f.getlength(c) for c, _, _ in lines) + 16 * S)
    top = PAD + (LH + 10 * S if title else 0)
    H = int(top + LH * len(lines) + PAD)
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    if title:
        d.text((PAD, PAD), title, font=ImageFont.truetype(FONT, int(FS * 0.85)), fill="#8A9BB8")
    lex = PythonLexer()
    prev = None
    for n, (code, mark, hl) in enumerate(lines):
        show_mark, prev = (mark if mark != prev else None), mark
        y = top + n * LH
        if hl:
            d.rounded_rectangle((PAD + GUT - 12 * S, y - 4 * S, W - PAD + 12 * S, y + LH - 6 * S),
                                radius=8 * S, fill=HL)
        if show_mark:
            r = int(FS * 0.62)
            cx, cy = PAD + r, y + LH // 2 - 4 * S
            d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=BADGE)
            d.text((cx, cy), mark, font=fb, fill="#0F1B33", anchor="mm")
        x = PAD + GUT
        for tt, val in lex.get_tokens(code):
            val = val.rstrip("\n")
            if not val:
                continue
            d.text((x, y), val, font=f, fill=color(tt))
            x += f.getlength(val)
    im.save(out)
    print(out, im.size)


RETRIEVE = [
    ("def retrieve(self, question, top_k=3):", None, False),
    ("    pool = max(top_k, config.RAG_CANDIDATES)              # 후보 수 (현재 20)", "1", True),
    ("    candidates = self._vector_search(question, pool)      # bge-m3 + Chroma", "1", True),
    ("    scores = [c.score for c in candidates]", None, False),
    ("    if reranked:                                          # 교차 인코더 재정렬", "2", True),
    ("        for idx, s in rr.rerank(question, [c.text for c in candidates]):", None, False),
    ("            scores[idx] = s                               # sigmoid(logit) → 0~1", None, False),
    ("    lab = self.question_label(question)                   # 14개 라벨 중 하나", "3", True),
    ("    if lab.label in TOPICS:", None, False),
    ("        boost = [config.RAG_KEYWORD_BOOST if chunk_has_topic(c.text, lab.label)", None, False),
    ("                 else 0.0 for c in candidates]           # 라벨 키워드 조각에 가점", None, False),
    ("    order = sorted(range(len(candidates)),", "4", True),
    ("                   key=lambda i: scores[i] + boost[i], reverse=True)", "4", True),
    ("    for i in order[:top_k]:", None, False),
    ("        out.append(Retrieved(text=…, score=scores[i]))   # 가점 없는 원래 점수", "5", True),
    ("", None, False),
    ("# src/pipeline.py — 관련성 게이트", None, False),
    ("if not retrieved or retrieved[0].score < config.RAG_MIN_RELEVANCE:", "6", True),
    ("    return OFF_DOMAIN_REPLY                               # 근거 없으면 답변 대신 안내", None, False),
]

FIND_BEST = [
    ("def find_best(pairs, target, metric, rerank=\"on\"):", None, False),
    ("    combos = itertools.product(GRID[\"knn_k\"], GRID[\"knn_tau\"],  # 3 × 4", "1", True),
    ("                RERANK_CHOICES[rerank], GRID[\"pool\"],          # 1 × 2", "1", True),
    ("                GRID[\"kw_boost\"], GRID[\"gate\"])              # 4 × 3 = 288개", "1", True),
    ("    for k, tau, rerank, pool, w, gate in combos:", None, False),
    ("        for train, val in pairs:", None, False),
    ("            fb = fit_fallback(train, k)               # 학습 질문으로만 분류기 학습", "2", True),
    ("            ms.append(_evaluate(_prep(val, fb, tau), hp, gate))   # 검증 채점", "2", True),
    ("        m = mean(ms)                                   # 폴드 평균", None, False),
    ("        if (m[metric], _objective(m)) > (best[metric], _objective(best)):", "3", True),
    ("            best = {\"hp\": hp, \"val\": m, ...}          # 동점이면 종합 점수로", None, False),
    ("        if m[metric] >= target:                        # 검증 95% 도달 → 즉시 종료", "4", True),
    ("            best[\"reached\"] = True; return best", None, False),
    ("    best[\"reached\"] = False; return best             # 미도달 → 최고 설정 반환", "4", True),
    ("", None, False),
    ("# main(): 폴드마다 검증으로 고르고, 테스트는 딱 한 번", None, False),
    ("for tr, va, te in split_kfold(rows, 4):", "5", True),
    ("    best = find_best([(tr, va)], 0.95, \"label_acc\")", None, False),
    ("    t, b = test_once(best, te), baseline(te)", "5", True),
]

HYBRID = [
    ("# src/bm25.py — 외부 패키지 없이 직접 구현", None, False),
    ("def tokenize(text):                                # 한글 어절 + 2글자 묶음", "1", True),
    ("    for w in re.findall(r\"[가-힣]+|[a-z0-9]+\", text.lower()):", None, False),
    ("        out.append(w); out += [w[i:i+2] for i in range(len(w) - 1)]", "1", True),
    ("    # '기초연금은'·'기초연금을' → '기초' '초연' '연금' 이 겹쳐 조사가 달라도 매칭", None, False),
    ("class BM25:                                        # Okapi BM25 (k1=1.5, b=0.75)", "2", True),
    ("    def search(self, query, n):", None, False),
    ("        s += idf[t] * f * (k1 + 1) / (f + k1 * (1 - b + b * len_d / avg))", "2", True),
    ("def rrf(rankings, k=60, n=None):                   # Reciprocal Rank Fusion", "3", True),
    ("    for ranking in rankings:", None, False),
    ("        for r, item in enumerate(ranking, 1): score[item] += 1 / (k + r)", "3", True),
    ("", None, False),
    ("# src/rag_pipeline.py — RagPipeline._hybrid()  (RAG_HYBRID=1 일 때만)", None, False),
    ("dense  = self._vector_search(question, 20)         # bge-m3 의미 검색", "4", True),
    ("sparse = self._bm25.search(question, 20)           # 단어 겹침 검색", "4", True),
    ("candidates = rrf([dense, sparse], k=60, n=20)      # 두 순위를 합쳐 후보 20개", "5", True),
    ("# → 이후 재정렬 · 라벨 가점 · 게이트는 dense 와 똑같이", "6", True),
]

if __name__ == "__main__":
    out = sys.argv[1]
    render(RETRIEVE, f"{out}/code_retrieve.png", 82,
           "src/rag_pipeline.py · RagPipeline.retrieve()  — 발췌·축약 (… = 생략)")
    render(FIND_BEST, f"{out}/code_find_best.png", 82,
           "tune.py · find_best() + main()  — 발췌·축약 (… = 생략)")
    render(HYBRID, f"{out}/code_hybrid.png", 82,
           "하이브리드 검색 — src/bm25.py + RagPipeline._hybrid()  — 발췌·축약")
