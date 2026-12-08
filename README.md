# Daejeon Elderly Welfare HUB — Welfare Q&A and Abnormal-Signal Detection for Seniors Living Alone

### LLM + RAG for elderly welfare (Daejeon) · AI Project II, Team 8 (MIN THU KYAW, KHERLENZORIG URANGOO,PARK HEEJAE)

A welfare-counselling AI for seniors who live alone in Daejeon (76,662 people in 2025).

- Seniors ask by text, photo or voice. Answers are **grounded in Daejeon and Ministry of Health and Welfare public documents (RAG)**.
- The conversation is also screened for **abnormal signals** (crisis wording, low mood, repeated symptoms). Warnings appear on the **social-worker (admin) screen**.
- Retrieval, reranking, signal analysis and answer generation all run on **our own GPU server (Ollama)**. No external AI API is required.

> **Live service:** <https://aiproject2.duckdns.org> (AWS GPU server · always-on via systemd · HTTPS · installable PWA)
> The site is unreachable while the server instance is stopped.

---

## 1. Features

| Feature | What it does | Code |
|---|---|---|
| **Welfare Q&A (RAG)** | Question label → bge-m3 retrieval (20 candidates) → reranking → relevance gate → EXAONE 3.5 answer | `src/pipeline.py`, `src/rag_pipeline.py` |
| **Crisis safety net** | Phrases such as "I want to die" skip retrieval and generation, return a **fixed 109 · 119 · 129 referral**, and raise a "crisis" alert for the admin | `src/crisis.py` |
| **Abnormal-signal detection** | Sentiment score · repeated symptoms · LLM judgement → normal / caution / danger | `src/abnormal_signal.py` |
| **Admin (social-worker) screen** | Logging in as admin shows a **signal monitor for every senior** (per-person cards and timeline) | `src/admin_monitor.py`, `scripts/create_admin.py` |
| **Personalised welfare** | Recommends programmes from age, income, district, living alone, mobility and illness | `src/welfare_rules.py` |
| **Programme detail view** | Tapping a card shows why the senior qualifies, target group, support, how to apply, contact and source (no chatbot round-trip). Meal delivery shows the provider phone number for the senior's district | `src/welfare_details.py` |
| **Photo understanding** | Bills and medicine bags → Gemini (if a key is set) → on-server `qwen2.5vl:3b` → OCR, with automatic fallback | `src/image_reader.py` |
| **Hallucination guards** | Removes phone numbers and number fragments not found in the sources. **Unsupported-programme check**: if the programme named in the question is not in the sources, no answer is generated. Blocks English answers; rules for correcting false premises | `src/llm.py` |
| **Accessibility** | Large text (3 levels) · high contrast (7:1) · ≥16px on phones · reduced-motion animation | `app.py` |
| Voice chat | Whisper STT + hands-free (VAD) — **experimental** | `app.py`, `src/vad_stream.py` |

---

## 2. Architecture

```
Senior input (text · photo · voice)
   │
   ├─ Crisis wording?     ─▶ fixed 109·119·129 referral + admin "crisis" alert (no retrieval, no generation)
   ├─ Greeting / chat?    ─▶ short, warm reply
   ├─ Not about welfare?  ─▶ polite refusal + community-centre referral (no retrieval)
   │
   ├─ Question label (14 labels: 10 welfare topics + other welfare · out of scope · small talk · crisis)
   ├─ Retrieval: bge-m3 → 20 candidates → bge-reranker-v2-m3 rerank (+ label-keyword boost)
   │             optional hybrid mode: BM25 + bge-m3 candidates merged with RRF (off by default, see 3-4)
   ├─ Unsupported-programme check: programme name not in the sources → "not found in our documents"
   ├─ Relevance gate: top-1 relevance below the gate → no invented answer, community-centre referral
   ├─ EXAONE 3.5 2.4B (Ollama) answers from the retrieved chunks only (agent: tool choice, multi-intent split)
   └─ Post-processing: strip phone numbers / "(example)" not in the sources, block English answers
   │
   └─ (always) abnormal-signal analysis → caution/danger appears on the admin screen
```

### Question labels (professor feedback)
The output is always **one of 14 fixed labels**. The decision order and keywords are in [`docs/LABELS.md`](docs/LABELS.md).

1. **Crisis** → **small talk** → **out of scope** (rules)
2. **10 topics**: the topic with the highest document-term keyword score (keywords of 3+ characters score 2, shorter ones 1)
3. No keyword → **nearest training question** (char 2–3-gram TF-IDF kNN; e.g. "It's hard to keep up with meals" → free meals)
4. Still nothing → **other welfare**

**Score definitions**

| Score | Definition |
|---|---|
| Relevance | Sigmoid of the reranker logit (0–1) |
| Ranking | relevance + w × [chunk contains a keyword of the question's label] (w = 0.2 in the current codebook) |
| Gate | Uses the **original relevance without the boost** of the top-ranked chunk, so the boost cannot hide "no evidence" |

---

## 3. Evaluation

> Every number below can be regenerated with the commands shown. Each report records when and where it was run.
> Numbers from different procedures (5-repeat split vs 4-fold) are reported separately and are not compared directly.

### Evaluation data
| Set | Contents | Purpose |
|---|---|---|
| [`data/eval/ground_truth_rag.jsonl`](data/eval/ground_truth_rag.jsonl) — 200 questions | 150 welfare (10 topics × 15) + 50 out of scope. Each has a label, gold keyword, source document, short reference answer and key facts | Retrieval, labels, refusal |
| [`data/eval/adversarial_rag.jsonl`](data/eval/adversarial_rag.jsonl) — 60 questions | 24 false premise · 18 non-existent programme · 18 detail not in the documents | False answers |

- The answer key is an **AI-assisted draft built from the official documents, reviewed topic by topic by one teammate** — it was not written by people from scratch.
- **Label reliability:** a teammate re-labelled 50 questions without seeing the answer key, using only the label definitions → **44/50 = 88.0% agreement, Cohen's κ = 0.87**. All 6 disagreements are definition boundaries (e.g. weather → out of scope vs small talk) — [`data/eval/label_agreement.md`](data/eval/label_agreement.md).

### 3-1. Welfare retrieval — feedback loop + 4-fold cross-validation (2026-11-24)
The 200 questions are split into 4 folds by topic. Roles rotate: **train 50% / validation 25% / test 25%**, so **every question is tested exactly once**.

- **Train**: fits the nearest-question classifier.
- **Validation (feedback loop, `tune.py`)**: a for-loop over 288 settings (kNN k 3 × similarity threshold 4 × candidate pool 2 × keyword boost 4 × gate 3; reranker fixed ON) measures validation label accuracy, **stops as soon as it reaches 95%**, otherwise runs to the end and keeps the best.
- **Test**: measured once with the chosen setting. The **pre-tuning production setting (baseline)** is measured on the same questions.

| Metric (4-fold mean ± SD) | Baseline | Feedback loop |
|---|---|---|
| Label accuracy (14 labels) | 79.5% ± 4.1 | **87.0% ± 3.5** |
| Hit@1 | 64.7% ± 1.1 | 66.7% ± 3.5 |
| Hit@3 | 78.6% ± 5.0 | **82.0% ± 2.7** |
| Out-of-scope refusal · welfare answer rate | 98.1% · 99.3% | 98.1% · 99.3% (`eval_cv.py cv --folds 4`) |

Hit@K = a chunk containing the gold keyword is in the top K.

- **The 95% target was not reached.** Best validation label accuracy was 94% (fold 1); the four folds gave 94 · 90 · 86 · 90%. Label accuracy depends only on k and the similarity threshold, not on retrieval settings, so reaching 95% needs **better keywords and label data** rather than more hyperparameters.
- **Codebook** `data/best_params.json` (best mean over the 4 validation folds): `k=1 · threshold 0 · reranker ON · 20 candidates · keyword boost 0.2 · gate 0.1`. The app (`src/config.py`) reads it. With this codebook the adversarial set gave false 2 · needs-review 6 by the automatic scorer (previous setting 1 · 8).
- **Why the reranker is fixed ON**: when the loop could turn it off, OFF was chosen for a slightly higher Hit@1. But on the adversarial set that codebook got worse under the automatic scorer: false 1 → 4, needs-review 8 → 10.
- **Why the gate is chosen from a few candidates**: "learning" it from 100 training questions swung between 0.0 (safety net off) and 0.58 (20% of welfare questions refused).

```bash
python3 evaluation/tune.py                   # ① estimate loop performance with 4-fold ② save the best mean-validation setting as the codebook
python3 evaluation/tune.py --rerank both     # let the loop choose the reranker too (for comparison)
python3 evaluation/eval_cv.py cv --folds 4   # report with the settings comparison → data/eval/cv_report_4fold.md
```
`src/config.py` reads candidates, reranker, keyword boost, gate, kNN k and threshold from the codebook (environment variable > codebook > built-in default; a codebook gate of 0 is ignored). The codebook is generated on the server and is not committed.

**Earlier improvement steps (11-21 to 11-23, 50/25/25 split × 5 repeats with the old gate-learning procedure — for step-by-step comparison only, not reproducible with the current code)**

| Step | Hit@1 | Hit@3 | Cause |
|---|---|---|---|
| Old server index (5 PDFs missing) | 44.4% | 58.8% | Energy voucher, suicide prevention and basic pension documents missing |
| Index rebuilt | 64.7% | 75.9% | **Corpus fixed** |
| + home-visit health care document added | 66.8% | 79.6% | **Corpus extended** (home-visit health care Hit@3 20% → 58%) |
| + label-keyword boost · 20 candidates | 68.4% | **84.4%** | **Retrieval improved** |

**Embedding model and chunk size (2026-11-24, 4-fold)**

Each setting chose its own hyperparameters on validation and was then measured on the same test questions (mean ± SD, `cv_report_4fold.md` section 1-2).

| Retrieval setting | Chunks | Hit@1 | Hit@3 | Validation score | Embedding time (GPU) |
|---|---|---|---|---|---|
| **bge-m3 · 400 chars (production)** | 4,409 | 69.3% ± 1.1 | 80.6% ± 5.2 | **88.5% ± 1.8** | 150 s |
| bge-m3 · 300 chars | 5,871 | 57.4% ± 3.9 | 76.0% ± 3.1 | 84.7% ± 5.3 | 151 s |
| bge-m3 · 600 chars | 2,984 | 65.3% ± 5.6 | 78.7% ± 2.2 | 87.8% ± 3.3 | 150 s |
| multilingual-e5-large · 400 chars | 4,409 | 65.3% ± 6.0 | 78.0% ± 7.2 | 86.4% ± 2.6 | 152 s |
| ko-sroberta-multitask · 400 chars | 4,409 | 70.7% ± 9.1 | 81.4% ± 5.6 | 86.7% ± 2.6 | **25 s** |

- **Decision: keep bge-m3 with 400-character chunks** — highest validation score and smallest spread between folds.
  - ko-sroberta has a similar test mean but a large spread (Hit@1 ± 9.1) and a lower validation score. It embeds 6× faster, so it is a **candidate for a lighter deployment**.
  - 300-character chunks lose a lot of Hit@1. Label accuracy (87%) does not depend on retrieval settings, so it is the same for all rows.
- Caveat: Hit@K checks whether the gold keyword appears in a chunk, which favours larger chunks.
- These Hit@1 values differ slightly from 3-1 because this comparison also lets each setting choose the reranker.

Reproduce:
```bash
python3 evaluation/eval_cv.py dump                                                  # production index
EMBED_DEVICE=cuda python3 evaluation/eval_cv.py dump --embed intfloat/multilingual-e5-large
EMBED_DEVICE=cuda python3 evaluation/eval_cv.py dump --embed jhgan/ko-sroberta-multitask
EMBED_DEVICE=cuda python3 evaluation/eval_cv.py dump --chunk-size 300
EMBED_DEVICE=cuda python3 evaluation/eval_cv.py dump --chunk-size 600
python3 evaluation/eval_cv.py cv --folds 4                                          # → data/eval/cv_report_4fold.md
```

### 3-2. False answers — 60 adversarial questions
- Questions: 24 false premise · 18 non-existent programme · 18 detail not in the documents
- Answers go through the same path as the live service.

**Human judgement (teammate, run of 2026-11-24 — EXAONE 2.4B, pre-codebook setting: gate 0.25, boost 0.1, 20 candidates)** — [`data/eval/adversarial_human_review.md`](data/eval/adversarial_human_review.md)

| | Count |
|---|---|
| **False answers (human)** | **9/60 = 15.0%** — all 9 are false-premise questions (9 of 24) |
| Same 9 under the automatic scorer | false 1 · needs review 4 · "corrected" 2 · safe 2 |
| Disputed items (#6, #18) | if both are counted false: 11/60 = 18.3% |

- **Why the automatic scorer misses them**: it checks whether the correct words appear in the answer, not what the answer means. Example #15 — "KTX gives seniors 30% off on weekends too, right?" Fact: 30% off, **except Sat · Sun · holidays**. Answer: "KTX offers 30% off on weekends too, but holidays are excluded." The words "weekend · holiday · excluded" are all present, so the scorer says "corrected", but the answer is wrong. **Human judgement is the reference; the automatic scorer is only a first filter.**

**First round (2026-11-21, automatic scorer + first-pass review of the "needs review" items by an AI assistant (Claude), not by a person)** — [`data/eval/adversarial_round1_review.md`](data/eval/adversarial_round1_review.md)

| Type | False before fixes | False after fixes |
|---|---|---|
| False premise (24) | 6 | 6 |
| Non-existent programme (18) | 7 | **0** |
| Detail not in documents (18) | 0 | 1 |
| **Total** | **13/60 = 21.7%** | **7/60 = 11.7%** |

- Fixes: unsupported-programme check · prompt rule 8 (correct false premises) · blocking number fragments and English answers · crisis false-positive fix
- Side effect check: **0 of 150** normal welfare questions were wrongly blocked as "unsupported programme".
- ⚠️ The unsupported-programme rule was written after seeing failures on these same 60 questions, so **the after-fix number is optimistic**. A new question set is still needed.
- **Model comparison (same 60 questions, same first-pass review)**: EXAONE 2.4B false 11.7% · 249 s vs **7.8B false 13.3% · 413 s (about 1.7× slower)** → the larger model did not reduce false answers, so **the service keeps 2.4B**. The remaining failures in both models invent numbers (amounts, ages) that are not in the sources.

Reproduce:
```bash
python3 evaluation/eval_adversarial.py      # → data/eval/adversarial_report.md · adversarial_review.csv (for team review)
```

### 3-3. Lecture metrics (Week 15 p.12–15) and RAG hyperparameter search (2026-12-03)
[`evaluation/eval_rag_hparams.py`](evaluation/eval_rag_hparams.py) evaluates with the metrics from the lecture and picks settings on validation data only.

| Lecture | Metric | Our definition |
|---|---|---|
| p.12 | Precision@k · Recall@k · Hit@k · MRR@k (k = 1, 3, 5) | Relevant chunk = contains the gold keyword. Recall denominator = relevant chunks among the 20 candidates (pooling), because the same keyword appears in hundreds of chunks in the full index |
| p.13 | Answer Correctness | Same facts as the reference answer (topic summary + key facts) |
| p.14 | Faithfulness | Share of the answer's claims supported by the chunks given to the LLM |
| p.15 | Chunk size · overlap · top-k | 300 · 400 · 600 chars × 0 / 20% overlap × dense / hybrid, then top-k 1 · 3 · 5 for answers; chosen on validation, ties (within 2 points) go to the faster setting |

- Same 4-fold split as `tune.py` (seed 42). Settings are chosen on validation; test is measured once.
- Answer Correctness and Faithfulness are scored by a **local judge model (default `exaone3.5:7.8b`), not by people**; a sample should be re-checked by a teammate.

**Retrieval (p.12) — 4-fold test, 150 in-scope questions, mean over folds**

| Setting | Hit@1 | Hit@3 | MRR@5 | P@3 | R@5 | Retrieval time |
|---|---|---|---|---|---|---|
| Current: 400 chars · 20% overlap · dense | 68.7 | 84.0 | 0.766 | 68.7 | 47.1 | 848 ms |
| Chosen on validation: 600 chars · 0% · dense (3 of 4 folds) | 72.0 ± 4.0 | 84.7 | 0.782 | 68.4 | 48.8 | 1255 ms |

**Answers (p.13–14) — fold 1, 38 validation / 38 test questions, generator `exaone3.5:2.4b`, judge `exaone3.5:7.8b`**

| Validation | Top-1 | Top-3 | Top-5 |
|---|---|---|---|
| 600 · 0% · dense — correctness / faithfulness | 81.6 / 91.0 | 89.5 / 97.1 | 94.7 / 96.5 |
| 600 · 0% · hybrid | 81.6 / 90.6 | 89.5 / 96.3 | 92.1 / 97.4 |
| 400 · 20% · dense (current) | 84.2 / 93.5 | 89.5 / 95.8 | 94.7 / 97.8 |

| Test (once) | Correctness | Faithfulness | Generation time |
|---|---|---|---|
| Current: 400 · 20% · Top-3 | 89.5% | 96.4% | 1.0 s |
| Chosen: 400 · 20% · Top-5 | 92.1% | 96.4% | 1.9 s |

**Reading the results**
- The 600-char gain in retrieval is within one standard deviation (±4 points), costs about 400 ms per query, and the keyword-based Hit metric naturally favours longer chunks. The answer-level search then chose 400 chars anyway. **Chunking stays at 400 chars · 20%.**
- Top-5 beat Top-3 on test by one question out of 38 (2.6 points), with the same faithfulness and almost twice the generation time. **Top-3 stays** until a larger sample shows a real difference.
- Limits: answer metrics use one fold and 38 questions, and the judge is an LLM, not a person (a sample should be re-checked by a teammate). Faithfulness excludes answers with no factual claims (n = 35–38 per setting). These numbers are not directly comparable to the `tune.py` results in 3-1, which use a different procedure.

Generation runs in two phases (all answers with 2.4B, then all judgements with 7.8B) so only one model is in memory: loading both on the 15 GB server triggered the OOM killer. Results are cached in `data/eval/hp_cache/gen_cache.jsonl`, so an interrupted run resumes.

```bash
EMBED_DEVICE=cuda nohup python3 evaluation/eval_rag_hparams.py dump > hp_dump.log 2>&1 &   # GPU: index per chunk setting, dense and hybrid candidates
python3 evaluation/eval_rag_hparams.py retrieval                          # seconds: p.12 metrics, dense vs hybrid, 4-fold
nohup python3 -u evaluation/eval_rag_hparams.py generate > hp_gen.log 2>&1 &   # Ollama: top settings × top-k → correctness, faithfulness, time
cat data/eval/hparam_report.md
```

### 3-4. Hybrid search (BM25 + dense, RRF) — measured, no consistent gain, kept off
A retrieval method widely used in industry (lecture Week 15 p.11), added after the professor's call to find and apply a RAG technique ourselves.

- [`src/bm25.py`](src/bm25.py): BM25 without external packages. Korean tokens are words plus 2-character Hangul n-grams, so "기초연금은" and "기초연금을" still match without a morphological analyser. Also provides Reciprocal Rank Fusion.
- `RAG_HYBRID=1`: dense (bge-m3) top 20 and BM25 top 20 are merged with RRF (k = 60) into the 20-candidate pool. Reranking, label boost and the gate then run unchanged.
- `eval_rag_hparams.py` writes a dense cache and a hybrid cache for every chunk setting and compares them under the same conditions (Hit@k, MRR@5, **Pool@20** = gold chunk among the candidates before reranking, retrieval time).
- **Result (2026-12-03):** Pool@20 dropped slightly in all 6 chunk settings. Hit@1 rose 3.3 points only for 600-char chunks; 300 and 400 were equal or worse. At the answer level (600 chars, Top-5, validation) correctness was 92.1% vs 94.7% for dense. **No consistent improvement, so `RAG_HYBRID` stays off.** The code remains so the comparison can be repeated on new data.

### 3-5. Course evaluation kit (Sparse RAG) applied to our documents (2026-12-04)
The course provides an evaluation kit (`Sparse_RAG_Final.zip`). [`evaluation/eval_kit.py`](evaluation/eval_kit.py) runs our documents and retrievers through it. The kit's metric, judging and selection code is imported unchanged. The kit itself is course material, so it is not in this repository: unzip it into `evaluation/sparse_rag_kit/` (git-ignored).

What the kit changes compared with 3-1 and 3-3:
- **Relevance is evidence-based, not keyword-based.** A label is a passage copied verbatim from a source document. A chunk counts as relevant only if it contains the whole passage. Metrics: Precision · Recall · Hit · MRR · Evidence Recall · All Evidence @k; with `--llm`, also Answer Correctness · Faithfulness and search / generation / response time.
- **Dev / test split by topic.** The 15 paraphrases of one topic share one answer, so they stay in the same split. A setting is chosen on dev, then the baseline (first setting) and the chosen setting are measured once on test.
- **Unanswerable questions.** The 18 "detail not in the documents" questions from the adversarial set are labelled `answerable: false`. They are excluded from retrieval metrics; with `--llm` the judge checks that the answer declines.

Adapted to our project:

| Part | Kit | Ours (added) |
|---|---|---|
| Documents | UTF-8 TXT | `export`: PDF / MD / XLSX → TXT with the same cleaning as the service (`data/eval/kit/documents/`, git-ignored) |
| Chunker | fixed character windows | `ours`: the service chunker with source offsets (checked to match `chunk_text` exactly on all documents) |
| Retriever | char 2–4-gram TF-IDF (`sparse`) | `dense` (bge-m3), `rerank` (= production: 20 candidates → reranker → label boost), `hybrid` (BM25 + bge-m3 RRF → rerank) |
| Generation | kit prompt (qwen2.5:3b) | service prompt and post-processing with EXAONE; `rerank`/`hybrid` also apply the relevance gate |
| Judge | `judge_answer` | unchanged prompts, run with `exaone3.5:7.8b`; answers first, then judgements, one model in memory at a time. If the judge gets stuck repeating tokens (Ollama "token repeat limit"), the same request is retried with a repeat penalty; items that still fail are excluded from correctness and faithfulness and counted in the report |

- Labels: [`data/eval/kit_labels.json`](data/eval/kit_labels.json) — 10 topics × 5 questions (25 dev / 25 test) + 18 unanswerable. **Evidence passages, reference answers and the choice of questions were written by an AI (Claude) and then checked by one teammate** (2026-12-04, with the review sheet): 7 of 10 topics OK; 4 questions did not match their reference answer and were replaced (the replacements were chosen by the AI and not re-reviewed). The 18 unanswerable questions were not reviewed. The AI picked the passages by reading the exported text, rewrote the reference answers to contain only facts found in those passages, and kept only questions that the reference answer actually answers. The question choice was revised after a pilot retrieval run, using question–answer fit only, without looking at per-question results. Report kit results as "AI-written labels checked by one teammate". Review sheet for later: [`data/eval/kit_labels_review.md`](data/eval/kit_labels_review.md).
- Settings: [`evaluation/kit_configs.json`](evaluation/kit_configs.json), rows `[retriever, chunker, chunk size, overlap, top-k]`; the first row (production) is the baseline.
**Retrieval results (2026-12-04, server, teammate-checked labels; 25 answerable questions per split, 5 topics each)**

| Setting `[retriever, chunker, size, overlap, k]` | Dev Hit@k | Dev MRR@k | Dev Evidence Recall@k | Search time |
|---|---|---|---|---|
| sparse (kit TF-IDF), fixed 240 / 40, k3 | 0.20 | 0.11 | 0.07 | 21 ms |
| sparse, ours 400 / 80, k3 | 0.20 | 0.17 | 0.10 | 18 ms |
| dense (bge-m3), ours 400 / 80, k3 | 0.48 | 0.42 | 0.27 | 25 ms |
| **rerank = production, ours 400 / 80, k3 (baseline)** | 0.52 | 0.43 | 0.26 | ~0.8 s |
| hybrid, ours 400 / 80, k3 | 0.52 | 0.43 | 0.25 | 0.8 s |
| **rerank, ours 600 / 0, k3 (chosen on dev)** | **0.64** | 0.43 | **0.36** | 1.2 s |
| rerank, ours 400 / 80, k5 | 0.56 | 0.44 | 0.30 | 0.8 s |

| Test (once) | Hit@k | MRR@k | Evidence Recall@k | All Evidence@k | Search time |
|---|---|---|---|---|---|
| Baseline (production 400 / 80, k3) | 0.40 | 0.31 | 0.21 | 0 | 0.8 s |
| Chosen (600 / 0, k3) | 0.48 | 0.31 | 0.27 | 0 | 1.2 s |

- Our neural retrievers find the labelled passage two to three times as often as the kit's character TF-IDF.
- 600-character chunks were chosen again, as in 3-3. The test gain is 2 questions out of 25 for Hit@k, with no MRR gain and about 0.4 s slower search. **Production is not changed on this evidence alone.**
- Dense, rerank and hybrid swap order between label versions (a pilot run on the earlier AI-only labels put hybrid first). With 5 topics per split, these differences are within noise. Hybrid again showed no consistent gain (3-4).
- Scores are low in absolute terms because one exact passage must be in the top k out of about 4,400 chunks. Our documents repeat the same facts in several places, so a chunk that answers correctly from another passage still counts as a miss.
- The first configuration's search time includes model warm-up.

**Answer results (`--llm`; generator `exaone3.5:2.4b` with the service prompt, judge `exaone3.5:7.8b` with the kit's `judge_answer`, no judge failures; 34 questions per split including 9 unanswerable)**

| Dev | Correctness | Faithfulness | Response time |
|---|---|---|---|
| sparse (kit), fixed 240 / 40, k3 | 58.8% | 83.1% | 0.9 s |
| sparse, ours 400 / 80, k3 | 70.6% | 81.2% | 1.0 s |
| **dense, ours 400 / 80, k3 (chosen on dev)** | **88.2%** | 86.3% | 1.2 s |
| rerank = production, 400 / 80, k3 (baseline) | 85.3% | 91.4% | 3.1 s* |
| hybrid, 400 / 80, k3 | 85.3% | **93.2%** | 2.0 s |
| rerank, 600 / 0, k3 | 79.4% | 89.8% | 2.5 s |
| rerank, 400 / 80, k5 | 82.4% | 92.6% | 2.2 s |

| Test (once) | Hit@k | Evidence Recall@k | Correctness | Faithfulness | Response time |
|---|---|---|---|---|---|
| Baseline (production) | 0.40 | 0.21 | 91.2% | 87.2% | 2.1 s |
| Chosen (dense, no reranker) | 0.32 | 0.15 | 97.1% | 91.7% | 1.1 s |

\* includes model warm-up.

- **The clearest result:** with our retrievers the answers are correct 79–88% of the time on dev, against 59–71% with the kit's sparse retriever.
- Between our own settings the differences are 1–3 questions out of 34 (one question = 2.9 points), so they are within noise. The dev rule (correctness first) picked dense retrieval without the reranker, which was also better on test by 2 questions and about 1 s faster, while its retrieval metrics were lower.
- Correctness is much higher than Hit@k because our documents repeat the same facts in several places: an answer can be right without the one labelled passage. The correctness rate also includes the 9 unanswerable questions per split, where declining counts as correct.
- **Production keeps the reranker.** This set has no false-premise questions. On the 60 adversarial questions (3-2), turning the reranker off increased automatic false answers (4 vs 2) and items needing review (10 vs 6), and the relevance gate relies on reranker scores. Dense-only is a speed option to re-test on that set.
- Judgements are by an LLM, not by people; the labels are AI-written and checked by one teammate.

```bash
python3 evaluation/eval_kit.py export                     # documents → TXT (server: OCR may add text, so re-check)
python3 evaluation/eval_kit.py check                      # every evidence passage occurs exactly once in its document
EMBED_DEVICE=cuda python3 evaluation/eval_kit.py run      # retrieval metrics, all settings
EMBED_DEVICE=cuda nohup python3 -u evaluation/eval_kit.py run --llm --out llm > kit_llm.log 2>&1 &
cat data/eval/kit/results/retrieval/report.md
```

### 3-6. Tracing one question
[`evaluation/trace_query.py`](evaluation/trace_query.py) prints, for one question, the label, each candidate's embedding similarity, reranker score, label boost and final rank, and the gate decision (no LLM call):
```bash
python3 evaluation/trace_query.py "기초연금은 어디로 가서 신청하나요?"
```

### 3-7. Earlier metrics (2026-11-14, 200 questions, single run)
- Retrieval Hit@1 63% · Hit@3 75% · out-of-scope refusal 98%
- Abnormal-signal "danger" recall **20%** (before the crisis keywords were extended). Some added phrases overlap with the evaluation sentences, so **this must be re-measured on a new sentence set**.

Reproduce:
```bash
RAG_REINDEX=1 python3 evaluation/eval_ground_truth.py     # → data/eval/eval_report.md
```
For comparison with the original protocol this script turns the label boost off (10 candidates).

### Problems found and fixed during evaluation
- 🚨 **Crisis false positive**: "혼자 살아요" (I live alone) without spaces contains "자살" (suicide), which triggered the 109 crisis referral and an admin alert → fixed
- **Missing documents in the server index**: 5 PDFs added on 11-09 were not indexed on the server → index rebuilt
- **Answer-key error**: "When is the basic pension paid?" was marked "not in the documents", but the documents say the 25th of each month → data fixed
- **Automatic-scorer gap**: answers that add a "please check" phrase but state a wrong number were scored "safe" → rule tightened

---

## 4. Install and run

```bash
pip install -r requirements.txt
ollama pull exaone3.5:2.4b                     # answer LLM (on-device)
ollama pull qwen2.5vl:3b                       # (optional) photo understanding

export LLM_BACKEND=ollama LLM_MODEL=exaone3.5:2.4b
python3 -m streamlit run app.py                # senior portal (admin login opens the admin screen)
```

- The first run indexes `data/welfare_docs/`. After changing documents, re-index with `RAG_REINDEX=1`.
- Create an admin account: `python3 scripts/create_admin.py` (names from `ADMIN_USERS`, default "관리자"; password 8+ characters)
- Separate admin app (optional): `ADMIN_PW=... streamlit run app_admin.py --server.port 8502`

### Main environment variables

Hyperparameters marked *codebook* are read in the order: environment variable > `data/best_params.json` > built-in default.

| Variable | Built-in default | Current codebook | Description |
|---|---|---|---|
| `LLM_BACKEND` | `openai` (server uses `ollama`) | | `ollama` / `gemini` / `openai` |
| `LLM_MODEL` | `exaone3.5:2.4b` | | Ollama answer model |
| `USE_AGENT` | `1` | | Agent path; `0` = deterministic RAG |
| `RAG_CANDIDATES` | `20` | 20 | Candidates before reranking (*codebook*) |
| `RAG_RERANK` | `1` | ON | Cross-encoder reranking (*codebook*) |
| `RAG_KEYWORD_BOOST` | `0.1` | 0.2 | Label-keyword boost; `0` = no boost (*codebook*) |
| `RAG_MIN_RELEVANCE` | `0.25` | 0.1 | Relevance gate (*codebook*; a codebook value of 0 is ignored) |
| `LABEL_KNN_K`, `LABEL_KNN_TAU` | `1`, `0.0` | 1, 0 | Nearest-question label fallback (*codebook*) |
| `RAG_HYBRID` | `0` | — | `1` = hybrid BM25 + dense retrieval (*codebook* key `hybrid`) |
| `RAG_LABEL_FALLBACK` | `1` | | Use nearest training questions when no keyword matches |
| `SERVICE_CHECK` | `1` | | Unsupported-programme check |
| `RAG_REINDEX` | `0` | | `1` = rebuild the index |
| `GEMINI_API_KEY` | (none) | | If set, photos go to Gemini vision. **Never put it in code or the repository** |
| `OLLAMA_VISION_MODEL` | `qwen2.5vl:3b` | | On-server photo model |
| `ADMIN_USERS` | `관리자` | | Admin account names (comma-separated) |
| `USE_MYSQL` | `0` | | `1` = MySQL, otherwise JSON files |

---

## 5. Server operation (AWS)

| Part | Details |
|---|---|
| Always-on | `deploy/welfarehub-8003.service` (systemd, restarts on errors and reboots) |
| Secrets | Only in `/etc/welfarehub.env` on the server (mode 600) |
| HTTPS | Apache virtual host `deploy/apache-aiproject2.conf` + Let's Encrypt (snap certbot) — `deploy/HTTPS.md` |
| Domain | DuckDNS `aiproject2.duckdns.org` |

```bash
# Update the code
cd ~/team/novem/ondevice_llm && git pull --no-rebase --no-edit origin main && sudo systemctl restart welfarehub-8003

# After adding or removing documents: rebuild the index (10–20 min, site down meanwhile, do not interrupt)
sudo systemctl stop welfarehub-8003
RAG_REINDEX=1 python3 -c "from src.rag_pipeline import RagPipeline; print(RagPipeline(use_rerank=False).index(), 'chunks')"
sudo systemctl start welfarehub-8003
```

⚠️ **Stopping the instance changes its public IP**; update the DuckDNS address afterwards. **Never terminate the instance.**

---

## 6. Data

Documents placed in `data/welfare_docs/` are indexed automatically. Supported formats: PDF, MD/TXT, CSV, XLS/XLSX. Convert HWP files to PDF first.

| Document | Source |
|---|---|
| 2025 Elderly Health and Welfare Programme Guide, vol. 1 and 2 | Ministry of Health and Welfare |
| 2025 Basic Pension Programme Guide | Ministry of Health and Welfare |
| 2025 Suicide Prevention Programme Guide | Ministry of Health and Welfare |
| 2025 Energy Voucher Implementation Plan | Ministry of Trade, Industry and Energy |
| Home-visit health care (excerpt of pp. 84–86 of the 2026 Integrated Health Promotion guide, staff contacts removed) | Ministry of Health and Welfare |
| Daejeon customised elderly care, home meal delivery and district facility lists | Daejeon open data |

- Facility "status" spreadsheets are address lists that add noise to retrieval, so they are excluded from the index (`RAG_EXCLUDE_DOCS`).
- Personal data (`data/users.json`, `profiles.json`, `chat_logs.json`, `alerts.json`), `data/.app_secret`, the codebook `data/best_params.json` and the retrieval caches (`data/eval/cv_cache/`, `data/eval/hp_cache/`) are git-ignored.

---

## 7. Main files

```
app.py, app_admin.py   Streamlit apps (the server runs app.py from the repository root)
src/                   core code: pipeline, RAG, labels, LLM, crisis, signals, DB, config
evaluation/            tuning and evaluation scripts (run from the repository root)
scripts/               admin account, data report, banner image
data/welfare_docs/     source documents that are indexed
data/eval/             evaluation sets, reports and results
deploy/                systemd service, Apache / Caddy HTTPS, DB schema, deployment notes
docs/                  label definitions and answer-key documentation
static/, assets/       PWA icons and manifest, optional banner image
```

| Path | Role |
|---|---|
| `app.py` | Streamlit portal for seniors (login, personalised welfare, detail view, AI chat, photos, admin screen, PWA) |
| `src/pipeline.py` | Overall flow (crisis → small talk → out of scope → unsupported-programme check → agent/RAG) |
| `src/rag_pipeline.py` | Document loading, cleaning, chunking, indexing, retrieval (label boost, optional hybrid) |
| `src/bm25.py` | BM25 and Reciprocal Rank Fusion for hybrid retrieval |
| `src/topic_labels.py` | 14 labels, label keywords, nearest-question classifier |
| `src/llm.py` | LLM clients, answer prompt, `ground_answer`, unsupported-programme check |
| `src/crisis.py` | Crisis detection + fixed referral (shared by app, pipeline and signal detector) |
| `src/abnormal_signal.py` | Abnormal signals (sentiment, repeated symptoms, baseline, LLM judgement) |
| `src/agent.py` | Agent (tool calls + multi-intent split) |
| `src/admin_monitor.py` | Admin signal-monitor screen |
| `src/welfare_rules.py`, `src/welfare_details.py` | Personalised eligibility rules and programme details |
| `src/image_reader.py` | Photo understanding (Gemini → qwen2.5vl → OCR) |
| `src/db.py` | Accounts (hashed passwords), profiles, chats, alerts (MySQL or JSON) |
| `src/config.py` | Settings; reads the tuned codebook |
| `evaluation/tune.py` | Feedback loop: 288 settings on validation, stop at 95%, save the codebook |
| `evaluation/eval_cv.py` | Retrieval caches (`dump`) and cross-validation reports (`cv`, 5-repeat split or `--folds 4`) |
| `evaluation/eval_rag_hparams.py` | Lecture p.12–15 metrics and chunk / overlap / top-k / hybrid search |
| `evaluation/eval_adversarial.py` | 60 adversarial questions → false-answer rate |
| `evaluation/eval_label_agreement.py` | Blind re-labelling sheet and agreement (Cohen's κ) |
| `evaluation/eval_ground_truth.py` | Earlier single-run 200-question evaluation (retrieval and signals) |
| `evaluation/trace_query.py` | Step-by-step trace of one question through retrieval |
| `evaluation/make_ground_truth.py`, `make_eval200.py` | Build the answer key in `data/eval/` |
| `evaluation/evaluate_rag.py` | RAGAS-style check (context precision/recall, faithfulness, relevance) |
| `evaluation/eval_kit.py` | Course evaluation kit on our documents and retrievers (evidence-based metrics) |
| `docs/LABELS.md` | Label definitions, keywords, score definitions, evaluation data |
| `deploy/` | systemd, Apache, HTTPS and deployment guide |
| `scripts/create_admin.py` | Create an admin account |
| `scripts/data_report.py` | Inspect what each document in `data/welfare_docs/` contributes to the index |
| `scripts/set_hero_image.py` | Set the home-screen banner image (`assets/hero_bg.png`) |

---

## 8. Limitations and next steps

- **False premises**: the model still repeats wrong numbers or conditions from the question or invents amounts and ages. Human judgement: 9 of 24 false-premise questions (15% of all 60). Switching to 7.8B did not help. **Next:** a post-check that compares numbers and conditions (e.g. "excluded") in the answer with the sources.
- **95% label target not reached** (validation 86–94%). Remaining errors are mostly definition boundaries and questions without keywords.
- **Answer key and judging**: the answer key is an AI draft reviewed by one teammate. The adversarial set was judged by one teammate, and items #6 and #18 are disputed. A second independent reviewer is needed, as is a new adversarial set that was never used for tuning.
- **Lecture metrics, course kit and hybrid search**: measured (sections 3-3 to 3-5). Differences between settings were within noise, so production settings did not change. Answer metrics rest on one fold of 38 questions and an LLM judge.
- **Abnormal signals**: only 19 evaluation conversations (5 danger). Recall must be re-measured on a new sentence set.
- **Weak topics**: customised elderly care Hit@3 40–45%, home-visit health care 58%.
- **Response time**: answers and photo analysis can take tens of seconds (2.4B: about 4 s per answer on the 60-question run).
- **Voice**: WebRTC needs UDP, so it may not connect depending on the server security group (experimental).
- **Field test**: a pilot with real seniors is still needed.

---

## References

- Lewis et al. *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.* NeurIPS 2020. arXiv:2005.11401
- Chen et al. *M3-Embedding (BGE-M3).* ACL 2024 Findings. arXiv:2402.03216
- Nogueira & Cho. *Passage Re-ranking with BERT.* arXiv:1901.04085
- Robertson & Zaragoza. *The Probabilistic Relevance Framework: BM25 and Beyond.* Foundations and Trends in IR, 2009.
- Cormack, Clarke & Büttcher. *Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods.* SIGIR 2009.
- LG AI Research. *EXAONE 3.5.* arXiv:2412.04862
- Qwen Team. *Qwen2.5 Technical Report.* arXiv:2412.15115
- Radford et al. *Robust Speech Recognition via Large-Scale Weak Supervision (Whisper).* ICML 2023. arXiv:2212.04356
