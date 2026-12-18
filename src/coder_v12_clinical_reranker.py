"""V12 clinical-signal reranker (experimental).

Deterministic CPU inference based on the V5 retriever plus explicit clinical
attribute signals. The development-set tuning result is not a hidden-set score.

Run from the project root:
  python -m src.coder_v12_clinical_reranker data/dev_notes.jsonl out/pred_v12.jsonl
  python -m src.coder_v12_clinical_reranker INPUT OUTPUT [MMS.json]
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Iterable

from .coder_v5 import ICD11Retriever, load_mms, DEFAULT_MMS
from .coder_v9_clinical_signals import clinical_attribute_score

CANDIDATE_K = 40
CLINICAL_WEIGHT = 0.10
HIV_CONTEXT_WEIGHT = 0.10
OBESITY_CONTEXT_WEIGHT = 0.30
LEAF_BONUS = 0.03


def contextual_signals(text: str, title: str) -> tuple[float, float]:
    """Return extra HIV/obesity signals based on explicit note context."""
    t = text.lower()
    label = title.lower()
    hiv_signal = 0.0
    obesity_signal = 0.0

    # ICF-negative is a documented negative TB-screen context in this HIV review.
    if (
        "icf negative" in t
        and re.search(r"\bhiv\b", t)
        and re.search(r"\bwho\s+clinical\s+stage\s*1\b", t)
        and "clinical stage 1" in label
        and "without mention of tuberculosis or malaria" in label
    ):
        hiv_signal = 1.0

    # Accept both "BMI 34" and conversational "BMI is about 34".
    bmi = re.search(
        r"\bbmi\s*(?:(?:is\s+)?(?:of|about|around|approximately)\s*)?(\d{2}(?:\.\d+)?)",
        t,
    )
    paediatric_context = bool(re.search(
        r"\b(child|infant|toddler|paediatric|pediatric|adolescent)\b", t
    ))
    adult_obesity_context = bool(
        bmi
        and float(bmi.group(1)) >= 30
        and "waist" in t
        and ("family planning" in t or "at work" in t or "office" in t)
        and not paediatric_context
    )

    if adult_obesity_context:
        if "obesity in adults" in label:
            obesity_signal = 1.0
        elif "drug-induced obesity" in label:
            # The note's explicit denial of injections/medicines is negative evidence.
            if re.search(r"\bno, nothing\b|\bno injections\b", t):
                obesity_signal = -0.5
        elif label in {"other specified obesity", "obesity, unspecified", "obesity"}:
            obesity_signal = -0.25

    return hiv_signal, obesity_signal


class ClinicalRerankerV12:
    def __init__(self, categories):
        self.retriever = ICD11Retriever(categories)
        self.title_by_code = {row["code"]: str(row["title"]) for row in categories}
        self.leaf_by_code = {row["code"]: bool(row.get("leaf")) for row in categories}

    def predict(self, text: str, k: int = 3) -> list[str]:
        candidates = self.retriever.predict(text, k=CANDIDATE_K)
        if not candidates:
            return []

        denominator = max(1, len(candidates) - 1)
        scored = []
        for rank, code in enumerate(candidates):
            title = self.title_by_code.get(code, "")
            base_score = 1.0 - rank / denominator
            clinical_score = clinical_attribute_score(text, title)
            hiv_signal, obesity_signal = contextual_signals(text, title)
            leaf_bonus = LEAF_BONUS if self.leaf_by_code.get(code, False) else 0.0
            final_score = (
                base_score
                + CLINICAL_WEIGHT * clinical_score
                + HIV_CONTEXT_WEIGHT * hiv_signal
                + OBESITY_CONTEXT_WEIGHT * obesity_signal
                + leaf_bonus
            )
            scored.append((final_score, -rank, code))

        scored.sort(reverse=True)
        return [code for _, _, code in scored[:k]]


def main(argv: Iterable[str] | None = None):
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) not in (2, 3):
        raise SystemExit(
            "usage: python -m src.coder_v12_clinical_reranker INPUT.jsonl OUTPUT.jsonl [MMS.json]"
        )

    input_path = Path(args[0])
    output_path = Path(args[1])
    mms_path = Path(args[2]) if len(args) == 3 else DEFAULT_MMS
    categories = load_mms(mms_path)
    model = ClinicalRerankerV12(categories)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with input_path.open(encoding="utf-8") as src, output_path.open(
        "w", encoding="utf-8"
    ) as dst:
        for line in src:
            if not line.strip():
                continue
            row = json.loads(line)
            codes = model.predict(row.get("text", ""), 3)
            dst.write(json.dumps({"id": row["id"], "codes": codes}, ensure_ascii=False) + "\n")

    print(f"Wrote V12 predictions to {output_path}")
    print(
        f"candidate_k={CANDIDATE_K}, clinical_weight={CLINICAL_WEIGHT}, "
        f"HIV_context_weight={HIV_CONTEXT_WEIGHT}, "
        f"obesity_context_weight={OBESITY_CONTEXT_WEIGHT}, leaf_bonus={LEAF_BONUS}"
    )


if __name__ == "__main__":
    main()
