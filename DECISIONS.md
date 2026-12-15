# Decision Log

## 2026-12-15 — Start with a deterministic retrieval baseline
- **Commit:** pending
- **Decision:** Use lexical TF-IDF retrieval over all supplied ICD-11 MMS category titles as the first no-key baseline. Compare word n-grams and character n-grams.
- **Options considered:** Start with an LLM-only classifier; train a classifier from 60 examples; use title retrieval as a reproducible baseline.
- **Evidence:** The brief supplies only 60 labelled notes but 18,375 valid category titles; training a high-capacity classifier on 60 notes would be poorly supported. The scorer rewards only valid code IDs and top-1/top-3 ranking.
- **Revisit:** Add supervised note retrieval, clinical synonym expansion, taxonomy-aware reranking and bounded LLM reranking after measuring errors.
