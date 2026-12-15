# Decision Log

## 2026-12-15 — Start with a deterministic retrieval baseline
- **Commit:** `a7fc4a8`
- **Decision:** Use lexical TF-IDF retrieval over all supplied ICD-11 MMS category titles as the first no-key baseline. Compare word n-grams and character n-grams.
- **Options considered:** Start with an LLM-only classifier; train a classifier from 60 examples; use title retrieval as a reproducible baseline.
- **Evidence:** The brief supplies only 60 labelled notes but 18,375 valid category titles; training a high-capacity classifier on 60 notes would be poorly supported. The scorer rewards only valid code IDs and top-1/top-3 ranking.
- **Revisit:** Add supervised note retrieval, clinical synonym expansion, taxonomy-aware reranking and bounded LLM reranking after measuring errors.


## 2026-12-15 23:31 IST — Focus retrieval on diagnosis-bearing text
- **Commit:** pending
- **Decision:** Extract labelled assessment/diagnosis lines where present, otherwise select sentences with explicit diagnostic language; blend focused-text similarity with whole-note similarity.
- **Options considered:** Rank from the full note only; use only the extracted diagnosis; combine both views.
- **Evidence:** The initial full-note baseline scored 11.2/75 (top-1 11.7%, top-3 21.7%). The focused hybrid scored 19.6/75 (top-1 20.0%, top-3 38.3%) on the same 60 notes. All 60 outputs had valid codes and no missing predictions. This is a development-set result, not an unbiased estimate of hidden performance.
- **Revisit:** The extractor misses implicit/ambiguous diagnoses and TF-IDF cannot bridge many clinical synonyms (e.g. colloquial terms vs formal category titles). Evaluate official WHO index terms and multilingual semantic retrieval next.
