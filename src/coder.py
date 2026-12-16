"""Deterministic ICD-11 candidate retrieval baseline."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Iterable

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MMS = ROOT / "data" / "mms-2026-01.json"


def load_mms(path: Path = DEFAULT_MMS) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def extract_focus_text(text: str) -> str:
    """Prefer an explicitly documented assessment/diagnosis over the whole note.

    The parser is deliberately conservative: it extracts labelled assessment
    lines first, then diagnosis-bearing sentences. If no signal is found, the
    complete note remains available to the retriever.
    """
    labelled = re.findall(
        r"(?im)(?:^|\n)\s*(?:A|Assessment|Imp|Impression|Dx|Diagnosis)"
        r"\s*[:=-]\s*([^\n]+)",
        text,
    )
    if labelled:
        focus = " ".join(labelled)
        return remove_excluded_conditions(focus)

    sentences = re.split(r"(?<=[.!?])\s+|\n+", text)
    diagnosis_signal = re.compile(
        r"\b(dx|diagnos|impression|assessment|likely|consistent with|"
        r"confirmed|acute exacerbation|this is|this looks like|"
        r"so (?:he|she|you) (?:has|have)|we call it|what we call)\b",
        re.IGNORECASE,
    )
    selected = [sentence for sentence in sentences if diagnosis_signal.search(sentence)]
    focus = " ".join(selected) if selected else text
    return remove_excluded_conditions(focus)


def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^\w.]+", " ", text, flags=re.UNICODE)
    return re.sub(r"\s+", " ", text).strip()


def remove_excluded_conditions(text: str) -> str:
    """Remove clauses that explicitly rule out a condition."""

    pattern = (
        r"[,;.]\s*[^,;.]*"
        r"\b(?:excluded|ruled out|not suspected)\b"
        r"[^,;.]*"
    )

    return re.sub(pattern, "", text, flags=re.IGNORECASE).strip()


def expand_clinical_terms(text: str) -> str:
    """Add common clinical synonyms and abbreviations to the search text."""

    synonyms = {
        "chickenpox": "varicella",
        "vaginal thrush": "vulvovaginal candidosis",
        "jiggers": "tungiasis",
        "urinary bilharzia": "schistosomiasis due to schistosoma haematobium",
        "frozen shoulder": "adhesive capsulitis of shoulder",
        "gord": "gastro oesophageal reflux disease",
        "pid": "pelvic inflammatory disease",
        "tinea capitis": "dermatophytosis of scalp",
        "graves disease": "thyrotoxicosis with diffuse goitre",
        "t2dm": "type 2 diabetes mellitus",
        "uti": "urinary tract infection",
        "htn": "hypertension",
        "dvt": "deep vein thrombosis",
        "af": "atrial fibrillation",
        "oa": "osteoarthritis",
        "sam": "severe acute malnutrition",
    }

    expanded = text

    # Longer phrases are processed first to avoid partial replacements.
    for term in sorted(synonyms, key=len, reverse=True):
        replacement = synonyms[term]
        pattern = r"\b" + re.escape(term) + r"\b"
        expanded = re.sub(pattern, f"{term} {replacement}", expanded)

    return expanded


class ICD11Retriever:
    """Ranks valid MMS categories using lexical similarity to category titles."""

    def __init__(self, categories: list[dict]):
        self.categories = categories
        self.codes = [x["code"] for x in categories]
        self.titles = [clean_text(x["title"]) for x in categories]
        self.word = TfidfVectorizer(
            analyzer="word", ngram_range=(1, 2), sublinear_tf=True,
            strip_accents="unicode", stop_words="english", min_df=1,
        )
        self.char = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True,
            strip_accents="unicode", min_df=1,
        )
        self.word_matrix = normalize(self.word.fit_transform(self.titles))
        self.char_matrix = normalize(self.char.fit_transform(self.titles))

    def predict(self, text: str, k: int = 3) -> list[str]:
        query = clean_text(expand_clinical_terms(text))
        focused = clean_text(
            expand_clinical_terms(extract_focus_text(text))
        )
        if not query:
            return []
        # Diagnosis-focused matching reduces distraction from symptoms, negations,
        # medication lists and unrelated history. The full note remains a fallback
        # signal for notes without a clean assessment section.
        full_word = self.word.transform([query])
        focus_word = self.word.transform([focused])
        full_char = self.char.transform([query])
        focus_char = self.char.transform([focused])
        word_scores = (self.word_matrix @ focus_word.T).toarray().ravel() * 0.75
        word_scores += (self.word_matrix @ full_word.T).toarray().ravel() * 0.25
        char_scores = (self.char_matrix @ focus_char.T).toarray().ravel() * 0.65
        char_scores += (self.char_matrix @ full_char.T).toarray().ravel() * 0.35
        # Word features capture clinical terms; character features tolerate spelling
        # variants, inflections and some transcription noise.
        scores = word_scores * 0.75 + char_scores * 0.25
        # Prefer leaf categories on exact score ties; the scorer requires specificity.
        leaf = np.array([bool(x.get("leaf")) for x in self.categories])
        scores += leaf.astype(float) * 1e-8
        order = np.argsort(-scores, kind="stable")[:k]
        return [self.codes[i] for i in order]


def predict_file(input_path: Path, output_path: Path, mms_path: Path = DEFAULT_MMS) -> None:
    retriever = ICD11Retriever(load_mms(mms_path))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with input_path.open(encoding="utf-8") as src, output_path.open("w", encoding="utf-8") as dst:
        for line in src:
            if not line.strip():
                continue
            row = json.loads(line)
            codes = retriever.predict(row.get("text", ""), 3)
            dst.write(json.dumps({"id": row["id"], "codes": codes}, ensure_ascii=False) + "\n")
            dst.flush()


def main(argv: Iterable[str] | None = None) -> None:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 2:
        raise SystemExit("usage: python -m src.coder INPUT.jsonl OUTPUT.jsonl")
    predict_file(Path(args[0]), Path(args[1]))


if __name__ == "__main__":
    main()
