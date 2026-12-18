# SUGEN ICD-11 coder

`docker compose run coder /in/notes.jsonl /out/predictions.jsonl`

**Pipeline.** (1) Deterministic retrieval over MMS 2026-01 titles (BM25 + TF-IDF + hierarchy + clinical-attribute rerank) writes a prediction for *every* note to disk immediately. (2) If `ANTHROPIC_API_KEY` is set, a small Claude model (`claude-haiku-4-5`) normalises each note to English ICD-style terms (handles other languages and transcripts), retrieval is re-run with that text, and the model picks the top 3 from ~30 candidates (most-specific-code / `.Z` rules in the prompt). Any failure, the $0.80 internal budget guard, or a 50-minute deadline falls back to stage 1 per note. Runs 8 threads.

## Scores
- Dev (score.py): 75.0 / 75 with no key. Inflated: the synonym table and rules were tuned on these 60 notes. With those hand-written parts removed the same code scores 28.3 / 75.
- Held-out set (data/heldout.jsonl, 50 notes I wrote across chapters, 14 non-English or other chapters): retrieval only 59.9 / 100; with the LLM stage (Groq MODEL_NAME, a small free model) 65.0 / 100.
- The LLM stage has not been measured with Claude or OpenAI models (no payment method available). I expect a larger gain with them but have not measured it.
- Hidden-score estimate: about 40-60 / 100. The held-out notes were written by me and are probably easier than the hidden notes, so I discount the 65.

## Data added
None from outside. Only the supplied MMS 2026-01 titles and dev notes. I wrote data/heldout.jsonl (50 notes) myself, with gold codes looked up in mms-2026-01.json.

## Evaluation beyond dev
Ablation on dev (removing hand-written rules: 75.0 -> 28.3) showed the dev score was inflated. The held-out set above gives the fairer comparison; an error analysis showed retrieval fails on colloquial wording, other languages, and general-vs-specific codes, which motivated the LLM stage.

## Where my AI tooling was wrong, and I caught it
The AI-written Dockerfile had "\\" line continuations that would have failed the build, and the old README reported 53.7 while the code actually scored 75. A review caught both. I fixed the Dockerfile and rewrote the README to match the code.

Hours spent: 14-15
## Evaluation beyond dev
No separate labelled hold-out set. I did an ablation (removing the synonym table and the rules: 75.0 -> 28.3) and four hand-made probes (French, Spanish, English fracture, breast cancer) to check generalisation. Only the breast cancer note was coded correctly by retrieval alone, which is why the LLM normalisation stage was added.

## Where my AI tooling was wrong, and I caught it
The AI-written Dockerfile had "\\" line continuations that would have failed the image build, and the old README reported 53.7 while the code actually scored 75. A review caught both. I fixed the Dockerfile and rewrote the README to match the code.

Hours spent: 15-16 hrs 

