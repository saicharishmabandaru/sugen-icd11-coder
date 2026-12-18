# SUGEN ICD-11 coder

`docker compose run coder /in/notes.jsonl /out/predictions.jsonl`

**Pipeline.** (1) Deterministic retrieval over MMS 2026-01 titles (BM25 + TF-IDF + hierarchy + clinical-attribute rerank) writes a prediction for *every* note to disk immediately. (2) If `ANTHROPIC_API_KEY` is set, a small Claude model (`claude-haiku-4-5`) normalises each note to English ICD-style terms (handles other languages and transcripts), retrieval is re-run with that text, and the model picks the top 3 from ~30 candidates (most-specific-code / `.Z` rules in the prompt). Any failure, the $0.80 internal budget guard, or a 50-minute deadline falls back to stage 1 per note. Runs 8 threads.

## Scores
- **Dev (`score.py`): 75.0 / 75 without a key.** This is inflated: the synonym table and rules in `coder_v5.py` / `coder_v12_clinical_reranker.py` were tuned on these 60 notes. With those hand-written parts removed the same code scores 28.3 / 75.
- **Hidden estimate: TODO after a live-key run.** Retrieval-only: roughly 25–35 / 100. The LLM stage is expected to improve this materially (esp. the 25-point generalisation slice) but has **not** been measured against a real API yet.

## Data added
None yet. Next step: WHO ICD-11 index terms/synonyms shipped in `data/`.

## Evaluation beyond dev
TODO: write/generate held-out notes across chapters and languages and report the score here.

## AI tooling mistake caught
TODO (write your own).

Hours spent: TODO
