# Decision Log

## 2026-12-15 — Start with a deterministic retrieval baseline
- **Commit:** `a7fc4a8`
- **Decision:** Use lexical TF-IDF retrieval over all supplied ICD-11 MMS category titles as the first no-key baseline. Compare word n-grams and character n-grams.
- **Options considered:** Start with an LLM-only classifier; train a classifier from 60 examples; use title retrieval as a reproducible baseline.
- **Evidence:** The brief supplies only 60 labelled notes but 18,375 valid category titles; training a high-capacity classifier on 60 notes would be poorly supported. The scorer rewards only valid code IDs and top-1/top-3 ranking.
- **Revisit:** Add supervised note retrieval, clinical synonym expansion, taxonomy-aware reranking and bounded LLM reranking after measuring errors.


## 2026-12-15 23:31 IST — Focus retrieval on diagnosis-bearing text
- **Commit:** `3be839e`
- **Decision:** Extract labelled assessment/diagnosis lines where present, otherwise select sentences with explicit diagnostic language; blend focused-text similarity with whole-note similarity.
- **Options considered:** Rank from the full note only; use only the extracted diagnosis; combine both views.
- **Evidence:** The initial full-note baseline scored 11.2/75 (top-1 11.7%, top-3 21.7%). The focused hybrid scored 19.6/75 (top-1 20.0%, top-3 38.3%) on the same 60 notes. All 60 outputs had valid codes and no missing predictions. This is a development-set result, not an unbiased estimate of hidden performance.
- **Revisit:** The extractor misses implicit/ambiguous diagnoses and TF-IDF cannot bridge many clinical synonyms (e.g. colloquial terms vs formal category titles). Evaluate official WHO index terms and multilingual semantic retrieval next.


## 2026-12-15 23:33 IST — Keep Docker as the required deployment path, defer runtime verification
- **Commit:** pending
- **Decision:** Add a minimal Python 3.11 image and Compose service with the required `/in` and `/out` paths; retain the no-key deterministic execution path.
- **Options considered:** Add a more complex multi-service architecture; use a local-only runner; implement the requested single coder container.
- **Evidence:** The brief's clean-clone interface is `docker compose run coder /in/notes.jsonl /out/predictions.jsonl`. The current environment has no Docker executable, so the image cannot be built or run here. Python unit tests pass (3/3).
- **Revisit:** Validate the exact Compose command on a machine with Docker before submission; do not claim Docker validation until it has passed.

  ## 2026-12-15 - Title-retrieval baseline (a7fc4a8)
Decision: TF-IDF over MMS titles. Options: LLM-only, classifier on 60 notes. Evidence: 60 notes is too few to train on. Revisit: add WHO index terms.

## 2026-12-15 - Focus on diagnosis text (3be839e)
Decision: extract assessment/diagnosis lines and blend with full-note similarity. Evidence: 11.2 -> 19.6 dev. Revisit: implicit diagnoses are missed.

## 2026-12-16 - Clinical synonym expansion (4088594)
Decision: hand-written synonym table. Evidence: 19.6 -> 26.2 dev. Risk: written from dev notes, so it overfits. Revisit: replace with WHO index terms.

## 2026-12-16 - BM25 + TF-IDF hybrid (06b5c3f, cdb5c5e)
Decision: add BM25 and select it as final retrieval. Evidence: 26.2 -> 53.7 dev. Revisit: tune weights on held-out data.

## 2026-12-17 - Clinical attribute reranker V8 (e5f3de0)
Decision: add rules for stage, coma, laterality and complications. Evidence: about 70/75 dev. Risk: rules fitted to dev.

## 2026-12-17 - V12 reranker as primary (b36ab2e, f146abc)
Decision: add HIV and obesity context signals, leaf bonus. Evidence: 75/75 dev. Risk: single-note rules, mostly overfitting. Revisit: remove them.

## 2026-12-18 - Ablation (42c18fc)
Decision: measure how much of 75 is real. Evidence: no rules 67.1; no synonyms 32.5; neither 28.3. Conclusion: dev score is inflated.

## 2026-12-18 - Dockerfile fix (42c18fc)
Decision: replace "\\" line continuations with "\". Evidence: the old form would fail the ENV parse. Revisit: build verified from a fresh clone.

## 2026-12-18 - LLM stage (42c18fc)
Decision: claude-haiku-4-5 normalises the note to English terms (handles other languages and transcripts), then picks top 3 from 30 candidates. Options: OpenAI, embeddings. Cost guard: $0.80 internal budget, 50-minute deadline, per-note fallback to retrieval. Evidence: not yet measured with a live key. Revisit: measure score and spend.

## 2026-12-18 - Cleanup (42c18fc)
Decision: removed three unused coder variants, repaired tests, forwarded API keys and proxy in compose.yaml.

## 2026-12-18 - Held-out evaluation set (a9d97bf)
Decision: write 50 held-out notes (14 other languages/chapters) to measure beyond the tuned dev set. Evidence: retrieval-only 59.9/100 vs dev 75/75. Revisit: notes were written by me, probably easier than hidden ones.

## 2026-12-18 - Provider-agnostic LLM stage (commits 04d8801, 5582e94)
Decision: support Anthropic or any OpenAI-compatible API, with timeout, retry, 429 handling, truncated-JSON salvage and a budget guard. Reason: no payment method, so I tested with Groq. Evidence: first runs fell back silently, so errors are now printed.

## 2026-12-18 - LLM stage measured on held-out (Groq)
Evidence: 59.9 -> 65.0 / 100 (core 52.8 -> 54.9, other 7.1 -> 10.1) with a small model. Revisit: measure with Claude Haiku; add WHO index terms; remove dev-specific rules.
