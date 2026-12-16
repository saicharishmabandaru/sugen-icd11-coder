# SUGEN ICD-11 Coding System

A deterministic, no-API-key ICD-11 MMS 2026-01 coding system that retrieves and ranks relevant ICD-11 categories from clinical notes.

The final implementation combines **BM25, word-level TF-IDF, character-level TF-IDF, clinical terminology expansion, diagnosis-focused extraction, and ICD-11 hierarchy-aware ranking**.

## Architecture

The prediction pipeline consists of:

1. **Clinical text extraction:** Identifies diagnosis and assessment-related text to reduce irrelevant information.
2. **Clinical terminology expansion:** Expands common medical abbreviations, synonyms and alternative disease names.
3. **BM25 retrieval:** Ranks ICD-11 categories using term frequency, inverse document frequency and document-length normalisation.
4. **TF-IDF retrieval:** Uses word and character n-gram similarity to capture exact terminology and spelling variations.
5. **Hybrid ranking:** Combines BM25 and TF-IDF scores to rank candidate categories.
6. **Hierarchy-aware ranking:** Uses ICD-11 parent-category relevance to support more specific child-category predictions.
7. **Prediction output:** Returns up to three valid ICD-11 MMS codes for each clinical note.

## Run locally

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Generate predictions using the final model:

```bash
python -m src.coder data/dev_notes.jsonl out/predictions.jsonl
```

Evaluate predictions:

```bash
python score.py --gold data/dev_notes.jsonl --pred out/predictions.jsonl --mms data/mms-2026-01.json
```

## Run with Docker Compose

Put the input JSONL file at `in/notes.jsonl`, then run:

```bash
docker compose run --build coder /in/notes.jsonl /out/predictions.jsonl
```

## Development Evaluation

The selected BM25 hybrid implementation achieved the following result on the 60 supplied labelled development notes:

| Metric              |        Result |
| ------------------- | ------------: |
| Development score   | **53.7 / 75** |
| Top-1 accuracy      |         66.7% |
| Top-3 accuracy      |         81.7% |
| Missing predictions |             0 |
| Invalid codes       |             0 |
| Duplicate IDs       |             0 |

These results were obtained using the supplied official scoring script. They represent performance on the development dataset and should not be interpreted as a hidden-evaluation estimate.

## Experiments and Model Selection

The project was developed incrementally, with earlier approaches retained in Git history.

| Approach                                             | Development score |
| ---------------------------------------------------- | ----------------: |
| Original TF-IDF baseline                             |         19.6 / 75 |
| Clinical terminology and diagnosis-focused retrieval |         26.2 / 75 |
| Hierarchy-aware retrieval                            |         32.9 / 75 |
| Clinical hybrid experiment                           |         35.8 / 75 |
| BM25 + TF-IDF hybrid retrieval                       |     **53.7 / 75** |

The BM25 hybrid approach was selected as the final implementation based on its development-set performance.

## Data and Dependencies

- ICD-11 MMS 2026-01 category data.
- Supplied labelled development notes.
- Supplied official scoring script.
- Python, NumPy, SciPy and scikit-learn.
- No external API key or GPU is required by the retrieval pipeline.

## Limitations

- The model primarily matches clinical notes against ICD-11 category titles.
- Clinical terminology expansion uses a manually curated synonym dictionary.
- The development dataset contains only 60 labelled notes, so results may not generalise to unseen clinical notes.
- More extensive ICD-11 descriptions, inclusion terms and multilingual terminology could improve retrieval.
- Hidden evaluation performance has not yet been established.

The system is designed as a deterministic candidate-retrieval tool that proposes ICD-11 codes, rather than an autonomous clinical diagnosis system.
