# SUGEN ICD-11 Coding System

A deterministic baseline that retrieves up to three ICD-11 MMS 2026-01 categories from a clinical note. The system runs without API keys.

## Run

```bash
python -m pip install -r requirements.txt
python -m src.coder data/dev_notes.jsonl out/predictions.jsonl
python score.py --gold data/dev_notes.jsonl --pred out/predictions.jsonl --mms data/mms-2026-01.json
```

Docker execution, model-assisted ranking, evaluation results, added-data provenance, hidden-score estimate, and AI-tooling review will be documented after implementation and validation.
