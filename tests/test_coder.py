import json
from pathlib import Path

from src.coder import ICD11Retriever, extract_focus_text, load_mms

ROOT = Path(__file__).resolve().parents[1]


def test_focus_extraction_prefers_assessment():
    note = "Symptoms: fever and cough.\nA: Viral upper respiratory tract infection.\nP: fluids"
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


class _Usage:
    input_tokens, output_tokens = 1000, 100


class _Resp:
    usage = _Usage()

    def __init__(self, text):
        self.content = [type("B", (), {"type": "text", "text": text})()]


class _FakeClient:
    def __init__(self):
        self.messages = self
        self.n = 0

    def create(self, **kw):
        self.n += 1
        if self.n % 2 == 1:
            return _Resp('{"diagnosis_en": "migraine with aura", "synonyms": [], "details": "none stated"}')
        return _Resp('{"codes": ["8A80.1Z", "NOT-A-CODE"]}')


def test_llm_path_returns_valid_codes_and_pads():
    from src import llm_rerank
    from src.coder_v12_clinical_reranker import ClinicalRerankerV12
    m = ClinicalRerankerV12(load_mms(ROOT / "data" / "mms-2026-01.json"))
    out = llm_rerank.llm_predict(_FakeClient(), llm_rerank.Budget(),
                                 lambda t, k: m.retriever.predict(t, k=k), m.title_by_code,
                                 "Migraña con aura", ["8A80.1Y"])
    assert out[0] == "8A80.1Z" and len(out) == 3 and all(c in m.title_by_code for c in out)


def test_budget_blocks_calls():
    from src import llm_rerank
    b = llm_rerank.Budget(limit=0.0)
    assert not b.ok()
