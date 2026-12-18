"""LLM layer: (1) normalise/translate the note into English ICD-style diagnosis
terms, (2) pick the best 3 codes from retrieved candidates. Falls back to the
deterministic retriever whenever there is no key, a call fails, or the budget
or time cap is reached."""
from __future__ import annotations

import json
import os
import re
import threading
import time

MODEL = os.environ.get("CODER_MODEL", "claude-haiku-4-5")
# USD per million tokens (haiku 4.5). Override via env if the model changes.
PRICE_IN = float(os.environ.get("CODER_PRICE_IN", "1.0"))
PRICE_OUT = float(os.environ.get("CODER_PRICE_OUT", "5.0"))
BUDGET_USD = float(os.environ.get("CODER_BUDGET", "0.80"))  # hard limit is $1
N_CAND = 30


class Budget:
    def __init__(self, limit=BUDGET_USD):
        self.limit, self.spent, self.lock = limit, 0.0, threading.Lock()

    def ok(self, est_in=2500, est_out=150):
        with self.lock:
            return self.spent + (est_in * PRICE_IN + est_out * PRICE_OUT) / 1e6 <= self.limit

    def add(self, tin, tout):
        with self.lock:
            self.spent += (tin * PRICE_IN + tout * PRICE_OUT) / 1e6


def make_client():
    if not os.environ.get("ANTHROPIC_API_KEY"):
        return None
    try:
        import anthropic
        return anthropic.Anthropic(timeout=30.0, max_retries=2)  # SDK honours HTTPS_PROXY
    except Exception:
        return None


def _call(client, budget, system, user, max_tokens):
    if not budget.ok():
        return None
    r = client.messages.create(model=MODEL, max_tokens=max_tokens, temperature=0,
                               system=system, messages=[{"role": "user", "content": user}])
    budget.add(r.usage.input_tokens, r.usage.output_tokens)
    return "".join(b.text for b in r.content if getattr(b, "type", "") == "text")


NORMALISE = (
    "You are an expert ICD-11 medical coder. The note may be in any language, a typed SOAP note, "
    "a short note, or a doctor-patient transcript. Identify the single main diagnosis the visit "
    "is coded for. Reply with JSON only: "
    '{"diagnosis_en": "<formal English ICD-11 style diagnosis name>", '
    '"synonyms": ["<up to 3 alternative English terms>"], '
    '"details": "<key specifics in English: site, laterality, severity, organism, acute/chronic, '
    'with/without complication, stage, pregnancy, age group; say \'none stated\' if absent>"}'
)

SELECT = (
    "You are an expert ICD-11 MMS coder. Choose the code for the note's main diagnosis from the "
    "candidate list ONLY. Rules: gold is the most specific code the note supports; never pick a "
    "parent when a child fits; if the note does not give the detail that distinguishes children, "
    "pick the 'unspecified' (.Z) code; ignore conditions that were ruled out or are only history. "
    'Reply JSON only: {"codes": ["best", "second", "third"]} using codes exactly as listed.'
)


def _json(txt):
    m = re.search(r"\{.*\}", txt or "", re.S)
    return json.loads(m.group(0)) if m else {}


def llm_predict(client, budget, retriever_predict, title_by_code, text, fallback):
    """retriever_predict(text, k) -> codes. Returns up to 3 valid codes."""
    try:
        info = _json(_call(client, budget, NORMALISE, text[:6000], 200))
        extra = " ".join([info.get("diagnosis_en", "")] + list(info.get("synonyms", []))[:3])
        details = info.get("details", "")
        # Retrieve with the English normalisation, plus the original note as fallback context.
        cands = retriever_predict(extra + " . " + extra + " . " + text[:1500], N_CAND) if extra.strip() \
            else retriever_predict(text, N_CAND)
        for c in fallback:  # keep original retrieval hits in the pool
            if c not in cands:
                cands.append(c)
        listing = "\n".join(f"{c}\t{title_by_code[c]}" for c in cands)
        user = f"NOTE:\n{text[:6000]}\n\nSUMMARY: {extra}\nDETAILS: {details}\n\nCANDIDATES (code<TAB>title):\n{listing}"
        out = _json(_call(client, budget, SELECT, user, 120)).get("codes", [])
        picked = []
        for c in out:
            c = str(c).strip()
            if c in title_by_code and c not in picked:
                picked.append(c)
        if not picked:
            return fallback
        for c in cands + fallback:  # pad to 3 with retrieval order
            if len(picked) >= 3:
                break
            if c not in picked:
                picked.append(c)
        return picked[:3]
    except Exception:
        return fallback
