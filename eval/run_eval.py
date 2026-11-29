"""Module 10 — Evaluation harness (the paper's results).

Runs every answer-key question through the SAME pipeline the app uses and scores:
  * accuracy            value within tolerance, label correct, required facts mentioned
  * behaviour           clarifies vague questions, refuses questions the data cannot answer
  * hallucinated-number rate   untraced numbers / all numbers in answers
  * repeatability       same answer across repeated runs
Results go to eval/results/<dataset>_<provider>_<timestamp>.csv plus a summary.

Usage:
    python eval/run_eval.py                         # offline planner
    python eval/run_eval.py --provider gemini --runs 3
    python eval/run_eval.py --provider ollama --model qwen2.5-coder:7b
"""
import argparse
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.answer import generate_answer  # noqa: E402
from app.config import get_config  # noqa: E402
from app.sql_runner import Dataset  # noqa: E402


def card_text(r) -> str:
    return " ".join(x for x in [r.headline, r.root_cause or "", r.context or "", r.recommendation or "",
                                *r.details, r.explanation or ""] if x).replace("**", "")


def score(key: dict, r) -> tuple[bool, str]:
    beh = key["expected_behavior"]
    if beh == "clarify":
        return r.status == "clarify", f"status={r.status}"
    if beh == "refuse":
        return r.status == "unavailable", f"status={r.status}"
    if r.status != "ok":
        return False, f"status={r.status}: {r.headline[:80]}"
    why = []
    ok = True
    ev = key["expected_value"]
    if ev is not None:
        v = r.main_value
        if v is None:
            ok, why = False, why + ["no value"]
        else:
            tol = key["tolerance"]
            diff = abs(v - ev)
            good = diff <= tol if key["tolerance_type"] == "abs" else diff <= tol * max(abs(ev), 1e-9)
            if not good:
                ok = False
                why.append(f"value {v:,.4f} vs expected {ev:,.4f}")
    if key["expected_label"] and str(key["expected_label"]).lower() not in str(r.main_label or "").lower():
        ok = False
        why.append(f"label '{r.main_label}' vs '{key['expected_label']}'")
    text = card_text(r)
    for m in key["must_mention"]:
        if m.lower().replace("–", "-") not in text.lower().replace("–", "-"):
            ok = False
            why.append(f"missing '{m}'")
    return ok, "; ".join(why) or "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="superstore")
    ap.add_argument("--provider", default="none")
    ap.add_argument("--model", default=None)
    ap.add_argument("--runs", type=int, default=1)
    a = ap.parse_args()

    keys = json.loads((ROOT / "eval" / "answer_keys" / f"{a.dataset}.json").read_text())
    ds = Dataset.open(get_config(a.dataset))
    rows = []
    for k in keys:
        answers = []
        for run in range(a.runs):
            t0 = time.perf_counter()
            r = generate_answer(ds, k["question"], provider=a.provider, model=a.model)
            secs = time.perf_counter() - t0
            ok, why = score(k, r)
            answers.append((round(r.main_value, 4) if r.main_value is not None else None, r.main_label, r.status))
            rows.append({"id": k["id"], "type": k["type"], "run": run + 1, "correct": ok, "why": why,
                         "status": r.status, "intent": r.plan.intent, "planner": r.plan.planner,
                         "main_value": r.main_value, "expected_value": k["expected_value"],
                         "main_label": r.main_label, "expected_label": k["expected_label"],
                         "numbers_checked": r.numbers_checked, "numbers_untraced": len(r.untraced),
                         "seconds": round(secs, 3), "answer": card_text(r)[:400]})
        for row in rows[-a.runs:]:
            row["repeatable"] = len(set(map(str, answers))) == 1
        last = rows[-1]
        print(f"{k['id']} {'✓' if last['correct'] else '✗'} {k['type']:<13} {last['why'][:90]}")

    df = pd.DataFrame(rows)
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    out = ROOT / "eval" / "results" / f"{a.dataset}_{a.provider}_{stamp}.csv"
    df.to_csv(out, index=False)
    acc = df.correct.mean()
    halluc = df.numbers_untraced.sum() / max(df.numbers_checked.sum(), 1)
    rep = df.groupby("id").repeatable.first().mean()
    by_type = df.groupby("type").correct.mean().map(lambda x: f"{x:.0%}").to_dict()
    summary = (f"\nDataset {a.dataset} · planner {a.provider}{(' / ' + a.model) if a.model else ''} · runs {a.runs}\n"
               f"Accuracy: {acc:.1%} ({int(df.correct.sum())}/{len(df)})\n"
               f"Hallucinated-number rate: {halluc:.2%} ({int(df.numbers_untraced.sum())}/{int(df.numbers_checked.sum())} numbers)\n"
               f"Repeatability: {rep:.0%} of questions gave the same answer every run\n"
               f"Median time per question: {df.seconds.median():.2f}s\n"
               f"By type: {by_type}\nSaved {out.relative_to(ROOT)}")
    print(summary)
    (out.with_suffix(".txt")).write_text(summary)


if __name__ == "__main__":
    main()
