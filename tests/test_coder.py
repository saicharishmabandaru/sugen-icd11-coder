import json
from pathlib import Path

from src.coder import ICD11Retriever, extract_focus_text, load_mms

ROOT = Path(__file__).resolve().parents[1]


def test_focus_extraction_prefers_assessment():
    note = "Symptoms: fever and cough.\\nA: Viral upper respiratory tract infection.\\nP: fluids"
    assert "Viral upper respiratory tract infection" in extract_focus_text(note)


def test_predictions_are_valid_and_at_most_three():
    categories = load_mms(ROOT / "data" / "mms-2026-01.json")
    retriever = ICD11Retriever(categories)
    valid = {row["code"] for row in categories}
    codes = retriever.predict("A: Uncomplicated falciparum malaria", 3)
    assert 1 <= len(codes) <= 3
    assert all(code in valid for code in codes)


def test_empty_text_returns_no_candidates():
    retriever = ICD11Retriever(load_mms(ROOT / "data" / "mms-2026-01.json"))
    assert retriever.predict("   ") == []
