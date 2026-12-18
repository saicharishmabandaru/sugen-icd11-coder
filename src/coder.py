"""Entry point: python -m src.coder IN.jsonl OUT.jsonl
Deterministic retrieval first (always written), then LLM rerank when a key exists."""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .coder_v5 import ICD11Retriever, load_mms, extract_focus_text, DEFAULT_MMS  # noqa: F401
from .coder_v12_clinical_reranker import ClinicalRerankerV12
from . import llm_rerank

DEADLINE_S = 50 * 60  # brief allows 60 minutes


def write_atomic(path: Path, order, preds):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for i in order:
            f.write(json.dumps({"id": i, "codes": preds[i]}, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) not in (2, 3):
        raise SystemExit("usage: python -m src.coder INPUT.jsonl OUTPUT.jsonl [MMS.json]")
    src, dst = Path(args[0]), Path(args[1])
    cats = load_mms(Path(args[2]) if len(args) == 3 else DEFAULT_MMS)
    model = ClinicalRerankerV12(cats)
    titles = model.title_by_code
    dst.parent.mkdir(parents=True, exist_ok=True)

    rows = [json.loads(l) for l in src.open(encoding="utf-8-sig") if l.strip()]
    order = [r["id"] for r in rows]
    preds = {}
    for r in rows:  # stage 1: no-key answer for every note, on disk immediately
        try:
            preds[r["id"]] = model.predict(r.get("text", "") or "", 3)
        except Exception:
            preds[r["id"]] = []
    write_atomic(dst, order, preds)
    print(f"stage 1 done: {len(rows)} notes", flush=True)

    client = llm_rerank.make_client()
    if client is None:
        print("no API key: retrieval-only output", flush=True)
        return
    budget, t0 = llm_rerank.new_budget(client), time.time()
    children = {}
    r = model.retriever
    for i, p in enumerate(r.parent_indices):
        if p >= 0:
            children.setdefault(r.codes[p], []).append(r.codes[i])
    fb = dict(preds)

    def work(r):
        if time.time() - t0 > DEADLINE_S:
            return r["id"], fb[r["id"]]
        return r["id"], llm_rerank.llm_predict(
            client, budget, lambda t, k: model.retriever.predict(t, k=k), titles,
            r.get("text", "") or "", fb[r["id"]], children)

    done = 0
    with ThreadPoolExecutor(max_workers=int(os.environ.get("CODER_WORKERS", "8"))) as ex:
        for fut in as_completed([ex.submit(work, r) for r in rows]):
            i, codes = fut.result()
            preds[i] = codes
            done += 1
            if done % 10 == 0 or done == len(rows):
                write_atomic(dst, order, preds)
    write_atomic(dst, order, preds)
    print(f"stage 2 done; est. spend ${budget.spent:.3f}", flush=True)
    if llm_rerank.ERRORS:
        print(f"WARNING: {len(llm_rerank.ERRORS)} notes fell back to retrieval. First error: {llm_rerank.ERRORS[0]}", flush=True)


if __name__ == "__main__":
    main()
