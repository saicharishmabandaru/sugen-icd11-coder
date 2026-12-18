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

N_CAND = 30
ERRORS = []  # first few exceptions, printed by coder.py
BUDGET_USD = float(os.environ.get("CODER_BUDGET", "0.80"))  # hard limit is $1
# USD per million tokens (input, output). Defaults per provider; override via env.
PRICES = {"anthropic": (1.0, 5.0), "openai": (0.15, 0.60)}
DEFAULT_MODEL = {"anthropic": "claude-haiku-4-5", "openai": "gpt-4o-mini"}


class Budget:
    def __init__(self, limit=BUDGET_USD, price_in=1.0, price_out=5.0):
        self.limit, self.spent, self.lock = limit, 0.0, threading.Lock()
        self.pi = float(os.environ.get("CODER_PRICE_IN", price_in))
        self.po = float(os.environ.get("CODER_PRICE_OUT", price_out))

    def ok(self, est_in=2500, est_out=150):
        with self.lock:
            return self.spent + (est_in * self.pi + est_out * self.po) / 1e6 <= self.limit

    def add(self, tin, tout):
        with self.lock:
            self.spent += (tin * self.pi + tout * self.po) / 1e6


class AnthropicClient:
    provider = "anthropic"

    def __init__(self, model):
        import anthropic
        self.model = model
        self.c = anthropic.Anthropic(timeout=30.0, max_retries=2)  # SDK honours HTTPS_PROXY

    def complete(self, system, user, max_tokens):
        r = self.c.messages.create(model=self.model, max_tokens=max_tokens, temperature=0,
                                   system=system, messages=[{"role": "user", "content": user}])
        text = "".join(b.text for b in r.content if getattr(b, "type", "") == "text")
        return text, r.usage.input_tokens, r.usage.output_tokens


class OpenAIClient:
    """Any OpenAI-compatible chat API (OpenAI, Groq, ...). Uses httpx, which honours HTTPS_PROXY."""
    provider = "openai"

    def __init__(self, model):
        import httpx
        self.model = model
        base = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        self.url = base + "/chat/completions"
        self.key = os.environ["OPENAI_API_KEY"]
        self.http = httpx.Client(timeout=float(os.environ.get("CODER_TIMEOUT", "30")))
        self.httpx = httpx

    def complete(self, system, user, max_tokens):
        last = None
        for attempt in range(6):
            try:
                r = self.http.post(self.url, headers={"Authorization": f"Bearer {self.key}"}, json={
                    "model": self.model, "max_tokens": max_tokens, "temperature": 0,
                    "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]})
                if r.status_code == 429 or r.status_code >= 500:
                    try:
                        wait = float(r.headers.get("retry-after", 2 * (attempt + 1)))
                    except ValueError:
                        wait = 2 * (attempt + 1)
                    time.sleep(min(wait, 30))
                    last = RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
                    continue
                if r.status_code >= 400:
                    raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
                d = r.json()
                u = d.get("usage", {})
                return d["choices"][0]["message"]["content"], u.get("prompt_tokens", 1500), u.get("completion_tokens", 100)
            except self.httpx.TimeoutException as e:
                last = e
                continue  # slow reply: retry
            except Exception as e:  # noqa: BLE001
                last = e
                break  # only 429/5xx are retried (handled above); anything else will not improve
        raise last


def make_client():
    """Anthropic if ANTHROPIC_API_KEY is set, else OpenAI-compatible if OPENAI_API_KEY is set, else None."""
    try:
        if os.environ.get("ANTHROPIC_API_KEY"):
            return AnthropicClient(os.environ.get("CODER_MODEL", DEFAULT_MODEL["anthropic"]))
        if os.environ.get("OPENAI_API_KEY"):
            return OpenAIClient(os.environ.get("CODER_MODEL", DEFAULT_MODEL["openai"]))
    except Exception:
        return None
    return None


def new_budget(client):
    pi, po = PRICES.get(getattr(client, "provider", "anthropic"), (1.0, 5.0))
    return Budget(price_in=pi, price_out=po)


def _call(client, budget, system, user, max_tokens):
    if not budget.ok():
        return None
    text, tin, tout = client.complete(system, user, max_tokens)
    budget.add(tin, tout)
    return text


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
    """Parse a JSON reply; salvage fields from truncated or messy output."""
    txt = txt or ""
    m = re.search(r"\{.*\}", txt, re.S)
    if m:
        try:
            return json.loads(m.group(0))
        except Exception:
            pass
    out = {}
    d = re.search(r'"diagnosis_en"\s*:\s*"([^"]+)', txt)
    if d:
        out["diagnosis_en"] = d.group(1)
    c = re.search(r'"codes"\s*:\s*\[([^\]]*)', txt)
    if c:
        out["codes"] = re.findall(r'"([^"]+)"', c.group(1))
    return out


def llm_predict(client, budget, retriever_predict, title_by_code, text, fallback, children=None):
    """retriever_predict(text, k) -> codes. Returns up to 3 valid codes."""
    try:
        info = _json(_call(client, budget, NORMALISE, text[:6000], 400))
        extra = " ".join([info.get("diagnosis_en", "")] + list(info.get("synonyms", []))[:3])
        details = info.get("details", "")
        # Retrieve with the English normalisation, plus the original note as fallback context.
        cands = retriever_predict(extra + " . " + extra + " . " + text[:1500], N_CAND) if extra.strip() \
            else retriever_predict(text, N_CAND)
        for c in fallback:  # keep original retrieval hits in the pool
            if c not in cands:
                cands.append(c)
        if children:  # let the model see the more specific children of retrieved parents
            for c in list(cands[:12]):
                for ch in children.get(c, [])[:12]:
                    if ch not in cands and len(cands) < 70:
                        cands.append(ch)
        listing = "\n".join(f"{c}\t{title_by_code[c]}" for c in cands)
        user = f"NOTE:\n{text[:6000]}\n\nSUMMARY: {extra}\nDETAILS: {details}\n\nCANDIDATES (code<TAB>title):\n{listing}"
        out = _json(_call(client, budget, SELECT, user, 250)).get("codes", [])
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
    except Exception as e:  # noqa: BLE001
        ERRORS.append(repr(e)[:300])
        return fallback
