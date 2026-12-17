"""Clinical attribute reranking experiment built on the v5 ICD-11 retriever.

This is an experimental model. It does not modify coder.py, v5, or v7.
Run from the project root:
  python -m src.coder_v8_attribute data/dev_notes.jsonl out/pred_v8.jsonl
  python -m src.coder_v8_attribute data/dev_notes.jsonl out/pred_v8.jsonl 0.05 100
"""
from __future__ import annotations
import json
import re
import sys
from pathlib import Path
from typing import Iterable
from .coder_v5 import ICD11Retriever, load_mms, DEFAULT_MMS


def clinical_attribute_score(text: str, title: str) -> float:
    """Score only explicit clinical attributes shared by note and candidate title."""
    t = text.lower()
    title = title.lower()
    score = 0.0

    # Explicit stage should match the same stage in the candidate title.
    stage = re.search(r"\b(?:who\s+)?clinical\s+stage\s*([1-4])\b", t)
    if stage and "hiv" in t:
        number = stage.group(1)
        if re.search(r"\bclinical stage\s*" + number + r"\b", title):
            score += 1.0
        elif re.search(r"\bclinical stage\s*[1-4]\b", title):
            score -= 1.0

    # Coma status: distinguish positive and explicitly negative evidence.
    no_coma = bool(re.search(
        r"\b(no coma|without coma|not comatose|gcs\s*15|alert and oriented|oriented)\b", t
    ))
    yes_coma = bool(re.search(r"\b(coma|comatose)\b", t)) and not no_coma
    if "hypoglycaemia" in title or "hypoglycemia" in title:
        if no_coma:
            if "without coma" in title:
                score += 1.0
            if "with coma" in title:
                score -= 1.0
        elif yes_coma:
            if "with coma" in title:
                score += 1.0
            if "without coma" in title:
                score -= 1.0

    # Anatomical location for DVT.
    if "deep vein thrombosis" in title:
        lower_limb = bool(re.search(
            r"\b(lower limb|left calf|right calf|calf|popliteal|posterior tibial|leg dvt|leg)\b", t
        ))
        upper_limb = bool(re.search(r"\b(upper limb|arm dvt|upper arm)\b", t))
        if lower_limb and "lower limb" in title:
            score += 1.0
        if upper_limb and "upper limb" in title:
            score += 1.0
        if lower_limb and "upper limb" in title:
            score -= 1.0
        if upper_limb and "lower limb" in title:
            score -= 1.0

    # Specific metal allergen evidence.
    if "contact dermatitis" in title and re.search(
        r"\b(nickel|metal button|metal stud|metal earrings|metal salts?)\b", t
    ):
        if "metals" in title or "metal salts" in title:
            score += 1.0
        elif "unspecified" in title:
            score -= 0.5

    # Adult obesity when BMI supports obesity and adult context is explicit.
    bmi = re.search(r"\bbmi\s*(?:of\s*)?(\d{2}(?:\.\d+)?)", t)
    adult = bool(re.search(r"\b(adult|\d{2,3}\s*(?:yo|y/o|year old|years old))\b", t))
    if bmi and float(bmi.group(1)) >= 30 and "obesity" in title:
        if "in adults" in title and adult:
            score += 1.0

    # Primary hypothyroidism is an acquired hypothyroidism.
    if "primary hypothyroidism" in t and "hypothyroidism" in title:
        if "acquired hypothyroidism" in title:
            score += 0.5

    # Explicit uncomplicated status.
    if re.search(r"\buncomplicated\b|\bwithout complications?\b|\bno complications?\b", t):
        if "without complication" in title:
            score += 0.8
        elif "unspecified" in title:
            score -= 0.2

    return score


class ClinicalAttributeReranker:
    def __init__(self, categories, candidate_k: int = 100, attribute_weight: float = 0.05):
        self.retriever = ICD11Retriever(categories)
        self.title_by_code = {row["code"]: str(row["title"]) for row in categories}
        self.candidate_k = candidate_k
        self.attribute_weight = attribute_weight

    def predict(self, text: str, k: int = 3):
        candidates = self.retriever.predict(text, k=self.candidate_k)
        if not candidates:
            return []
        # Preserve v5's retrieval order as the base score; add a small attribute signal.
        base = {code: 1.0 - i / max(1, len(candidates) - 1)
                for i, code in enumerate(candidates)}
        final = {
            code: base[code] + self.attribute_weight * clinical_attribute_score(
                text, self.title_by_code[code]
            )
            for code in candidates
        }
        ranked = sorted(candidates, key=lambda code: (-final[code], -base[code]))
        return ranked[:k]


def main(argv: Iterable[str] | None = None):
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) not in (2, 3, 4, 5):
        raise SystemExit(
            "usage: python -m src.coder_v8_attribute INPUT.jsonl OUTPUT.jsonl "
            "[ATTRIBUTE_WEIGHT=0.05] [CANDIDATE_K=100] [MMS.json]"
        )
    input_path, output_path = Path(args[0]), Path(args[1])
    weight = float(args[2]) if len(args) >= 3 else 0.05
    candidate_k = int(args[3]) if len(args) >= 4 else 100
    mms_path = Path(args[4]) if len(args) >= 5 else DEFAULT_MMS
    categories = load_mms(mms_path)
    model = ClinicalAttributeReranker(categories, candidate_k, weight)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with input_path.open(encoding="utf-8") as src, output_path.open("w", encoding="utf-8") as dst:
        for line in src:
            if not line.strip():
                continue
            row = json.loads(line)
            codes = model.predict(row.get("text", ""), 3)
            dst.write(json.dumps({"id": row["id"], "codes": codes}, ensure_ascii=False) + "\n")
    print(f"Wrote predictions to {output_path} (attribute_weight={weight}, candidate_k={candidate_k})")


if __name__ == "__main__":
    main()
