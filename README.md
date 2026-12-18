# SUGEN ICD-11 Coder

A clinical coding system that predicts ICD-11 codes from clinical notes using deterministic retrieval, clinical-signal reranking, and an optional LLM-assisted refinement stage.

## Run with Docker

```bash
docker compose run coder /in/notes.jsonl /out/predictions.jsonl
```

## Pipeline

The system uses two stages:

**Stage 1 — Deterministic retrieval and ranking**

- Retrieves candidate ICD-11 codes using the supplied MMS 2026-01 data.
- Combines BM25 and TF-IDF retrieval signals.
- Applies ICD-11 hierarchy information and clinical-attribute reranking.
- Produces predictions for every input note and writes them to disk.

**Stage 2 — Optional LLM-assisted refinement**

When the configured API credentials are available, the system can use an LLM to:

- Normalize clinical notes into ICD-style terminology.
- Help handle colloquial wording, transcripts, and non-English input.
- Re-run retrieval using the normalized text.
- Select up to three codes from the retrieved candidate set, following the specificity and coding rules in the prompt.

The LLM stage uses a configurable internal budget of $0.80 and a 50-minute execution deadline. The pipeline runs with eight worker threads. If the LLM stage fails, exceeds its budget, or reaches the deadline, the deterministic predictions from Stage 1 are retained.

The deterministic stage therefore remains available without an API key.

## Evaluation

### Development set

| Metric | Result |
|---|---:|
| Development notes | 60 |
| Score | 75.0 / 75 |
| API required | No |

**Important:** The development score is not an unbiased estimate of generalization. Hand-written synonym mappings and coding rules were tuned using these 60 notes. Removing those manually written components reduced the development score from 75.0 to 28.3.

### Independently created held-out set

I created a separate set of 50 clinical notes across ICD-11 chapters, including 14 notes involving non-English input or other chapters. Gold codes were looked up in the supplied MMS 2026-01 data.

| Configuration | Score |
|---|---:|
| Deterministic retrieval only | 60.6 / 100 |
| Retrieval with LLM refinement (Groq) | 65.0 / 100 |

The LLM result was measured using a small Groq-hosted model. The Claude and OpenAI configurations have not been evaluated due to the lack of an available payment method.

These results are specific to this independently created dataset and should not be interpreted as official hidden-evaluation performance.

## Data and sources

- The supplied MMS 2026-01 ICD-11 data.
- The supplied development notes.
- An independently created 50-note held-out dataset, with gold codes checked against the supplied MMS data.

No external clinical-note dataset was added.

## Error analysis and limitations

The development ablation showed that manually written synonym mappings and coding rules substantially influenced the development score.

Evaluation on the separate held-out set highlighted challenges involving:

- Colloquial and informal clinical wording.
- Non-English clinical notes.
- Selecting between general and more specific ICD-11 codes.
- Generalization beyond the development examples.

The system uses manually defined clinical signals and rules; it is not an end-to-end trained clinical coding model. LLM-assisted refinement also depends on external API availability, latency, and configured budget.

## Engineering decisions

During development, I reviewed the generated implementation and corrected issues I identified, including invalid Dockerfile line continuations and outdated README evaluation figures.

The deterministic retrieval stage was retained as a fallback so the system can produce predictions even when the optional LLM stage is unavailable.

## Development effort

Approximately 14–15 hours.
