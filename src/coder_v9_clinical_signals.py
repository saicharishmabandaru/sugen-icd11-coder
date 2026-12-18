"""V9 experimental ICD-11 clinical reranker.

Built on the verified V8 clinical-attribute reranker. Adds broader explicit
clinical signals for HIV classification, uncomplicated mumps, paediatric
malnutrition/MUAC, acquired hypothyroidism, and conversational BMI wording.

This is an experiment only; it does not modify coder.py or existing versions.
Run from the project root:
  python -m src.coder_v9_clinical_signals data/dev_notes.jsonl out/pred_v9.jsonl 0.10 100
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Iterable

from .coder_v5 import ICD11Retriever, load_mms, DEFAULT_MMS


def clinical_attribute_score(text: str, title: str) -> float:
    """V8 attribute signals plus the additional clinical signals."""
    t = text.lower()
    title = title.lower()
    score = 0.0

    # HIV stage and whether TB/malaria is mentioned in the note.
    stage = re.search(r"\b(?:who\s+)?clinical\s+stage\s*([1-4])\b", t)
    if stage and re.search(r"\bhiv\b|\bhuman immunodeficiency virus\b", t):
        number = stage.group(1)
        if re.search(r"\bclinical stage\s*" + number + r"\b", title):
            score += 1.0
        elif re.search(r"\bclinical stage\s*[1-4]\b", title):
            score -= 1.0

        tb_malaria_mentioned = bool(re.search(
            r"\b(tuberculosis|tb|malaria)\b", t
        ))
        if not tb_malaria_mentioned:
            if "without mention of tuberculosis or malaria" in title:
                score += 1.0
            elif re.search(r"\b(associated with tuberculosis|associated with malaria)\b", title):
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

    # Adult obesity: accept conversational forms such as "BMI is about 34".
    bmi = re.search(
        r"\bbmi\s*(?:(?:is|of|about|around|approximately)\s*)?(\d{2}(?:\.\d+)?)", t
    )
    adult = bool(re.search(
        r"\b(adult|\d{2,3}\s*(?:yo|y/o|year old|years old)|\d{2,3}\s*[mf])\b", t
    ))
    obesity_context = bool(re.search(
        r"\bobesity\b|obesity range|eating more than you burn|sedentary|sit all day|not moving much",
        t
    ))
    drug_induced = bool(re.search(
        r"drug[- ]induced obesity|obesity due to medication", t
    ))
    if bmi and float(bmi.group(1)) >= 30 and "obesity" in title:
        if "in adults" in title and adult and obesity_context and not drug_induced:
            score += 1.0

    # Primary hypothyroidism with evidence of acquired/adult-onset disease.
    if "primary hypothyroidism" in t and "hypothyroidism" in title:
        if "acquired hypothyroidism" in title:
            score += 1.0
        elif "congenital hypothyroidism" in title:
            score -= 1.0

    # Explicit uncomplicated status.
    if re.search(
        r"\buncomplicated\b|\bwithout complications?\b|\bno complications?\b", t
    ):
        if "without complication" in title:
            score += 0.8
        elif "unspecified" in title:
            score -= 0.2

    # Mumps without complication when mumps is diagnosed and no specific
    # complication (orchitis, meningitis, encephalitis, pancreatitis) is recorded.
    mumps_present = bool(re.search(r"\bmumps\b", t))
    mumps_complication = bool(re.search(
        r"\b(orchitis|meningitis|encephalitis|pancreatitis)\b", t
    ))
    if mumps_present:
        if "mumps without complication" in title and not mumps_complication:
            score += 1.0
        elif "due to mumps virus" in title and mumps_complication:
            score += 1.0
        elif "due to mumps virus" in title and not mumps_complication:
            score -= 0.5

    # Severe acute malnutrition in a young child: combine age, MUAC and
    # explicit diagnosis/context rather than relying on the acronym alone.
    muac = re.search(r"\bmuac\s*(?:of|=|:)?\s*(\d{1,2}(?:\.\d+)?)\s*cm?\b", t)
    child = bool(re.search(
        r"\b(infant|baby|toddler|child|girl|boy|yo|y/o|month old|months old|year old|years old)\b",
        t
    ))
    acute_malnutrition = bool(re.search(
        r"\b(sam|severe acute malnutrition|acute malnutrition|malnutrition)\b", t
    ))
    if muac and float(muac.group(1)) <= 11.5 and child and acute_malnutrition:
        if "acute malnutrition" in title and re.search(
            r"\b(infants|children|adolescents|child|paediatric|pediatric)\b", title
        ):
            score += 1.0

    return score


class ClinicalSignalsReranker:
    def __init__(self, categories, candidate_k: int = 100, signal_weight: float = 0.10):
        self.retriever = ICD11Retriever(categories)
        self.title_by_code = {row["code"]: str(row["title"]) for row in categories}
        self.candidate_k = candidate_k
        self.signal_weight = signal_weight

    def predict(self, text: str, k: int = 3):
        candidates = self.retriever.predict(text, k=self.candidate_k)
        if not candidates:
            return []
        base = {
            code: 1.0 - i / max(1, len(candidates) - 1)
            for i, code in enumerate(candidates)
        }
        final = {
            code: base[code] + self.signal_weight * clinical_attribute_score(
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
            "usage: python -m src.coder_v9_clinical_signals INPUT.jsonl OUTPUT.jsonl "
            "[SIGNAL_WEIGHT=0.10] [CANDIDATE_K=100] [MMS.json]"
        )

    input_path, output_path = Path(args[0]), Path(args[1])
    weight = float(args[2]) if len(args) >= 3 else 0.10
    candidate_k = int(args[3]) if len(args) >= 4 else 100
    mms_path = Path(args[4]) if len(args) >= 5 else DEFAULT_MMS

    categories = load_mms(mms_path)
    model = ClinicalSignalsReranker(categories, candidate_k, weight)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with input_path.open(encoding="utf-8") as src, output_path.open(
        "w", encoding="utf-8"
    ) as dst:
        for line in src:
            if not line.strip():
                continue
            row = json.loads(line)
            codes = model.predict(row.get("text", ""), 3)
            dst.write(json.dumps({
                "id": row["id"], "codes": codes
            }, ensure_ascii=False) + "\n")

    print(
        f"Wrote predictions to {output_path} "
        f"(signal_weight={weight}, candidate_k={candidate_k})"
    )


if __name__ == "__main__":
    main()
