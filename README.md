# SUGEN ICD-11 Coding System

A deterministic, no-key ICD-11 MMS 2026-01 candidate retriever. It prioritises explicit assessment/diagnosis text and combines word- and character-level TF-IDF similarity against valid category titles.

## Run locally

```bash
python -m pip install -r requirements.txt
python -m src.coder data/dev_notes.jsonl out/predictions.jsonl
python score.py --gold data/dev_notes.jsonl --pred out/predictions.jsonl --mms data/mms-2026-01.json
```

## Run with Docker Compose

Put input JSONL at `in/notes.jsonl`, then run:

```bash
docker compose run --build coder /in/notes.jsonl /out/predictions.jsonl
```

## Current development result

The current baseline scores **19.6 / 75** on the 60 supplied development notes (top-1: 20.0%; top-3: 38.3%). All 60 notes receive up to three valid MMS codes. This score is an in-sample development measurement and should not be treated as a hidden-set estimate.

## Data and evaluation

The only data currently added are the supplied `dev_notes.jsonl` and `mms-2026-01.json`. No external clinical data has been added yet. The baseline has been evaluated with the supplied `score.py`; evaluation beyond the 60 development notes remains to be completed.

## Limitations

Title-only lexical matching misses many clinical synonyms, abbreviations, multilingual expressions and fine-grained specificity distinctions. WHO ICD-11 index terms and multilingual semantic retrieval are the next planned improvements. No hidden-score estimate is claimed at this stage.
