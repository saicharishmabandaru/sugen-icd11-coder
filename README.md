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

## Scores
- Dev (score.py): 75.0 / 75 with no key. This is inflated, because the synonym table and rules were tuned on these 60 notes. With those hand-written parts removed, the same code scores 28.3 / 75.
- My hidden-score estimate: about 25-35 / 100 from retrieval alone. The LLM stage should raise this, especially on the generalisation slice, but I have not measured it against a live API, so I make no claim for it.

## Data added
None. Only the supplied MMS 2026-01 titles and dev notes are used. Adding WHO index terms is the next step.

## Evaluation beyond dev
No separate labelled hold-out set. I did an ablation (removing the synonym table and the rules: 75.0 -> 28.3) and four hand-made probes (French, Spanish, English fracture, breast cancer) to check generalisation. Only the breast cancer note was coded correctly by retrieval alone, which is why the LLM normalisation stage was added.

## Where my AI tooling was wrong, and I caught it
The AI-written Dockerfile had "\\" line continuations that would have failed the image build, and the old README reported 53.7 while the code actually scored 75. A review caught both. I fixed the Dockerfile and rewrote the README to match the code.

Hours spent: 15-16 hrs 

