"""Module 6 — Verification (the main differentiator).

Number tracing: every number that appears in the answer text must match a
value that was actually computed (query results or values recorded by the
executor). Untraced numbers are flagged and the sentence holding them is
removed. The share of untraced numbers is the "hallucinated-number rate"
reported in the paper.
"""
from __future__ import annotations

import math
import re

import pandas as pd

MONTH_WORDS = r"(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*"
NUM_RE = re.compile(
    r"(?<![A-Za-z\d.])(?P<neg>[-−])?\s?(?P<cur>R\$|[₹$£€])?\s?(?P<num>\d[\d,]*(?:\.\d+)?)\s?"
    r"(?P<suf>%|k\b|K\b|M\b|mn\b|L\b|lakh\b|lakhs\b|Cr\b|crore\b|million\b|thousand\b)?",
)
MULT = {"k": 1e3, "K": 1e3, "thousand": 1e3, "M": 1e6, "mn": 1e6, "million": 1e6,
        "L": 1e5, "lakh": 1e5, "lakhs": 1e5, "Cr": 1e7, "crore": 1e7}


def extract_numbers(text: str) -> list[dict]:
    text = text.replace("**", "")
    out = []
    for m in NUM_RE.finditer(text):
        raw = m.group("num")
        start, end = m.span()
        before, after = text[max(0, start - 12):start].lower(), text[end:end + 12].lower()
        # skip calendar parts: years, day-of-month next to a month name, quarter labels (Q1)
        plain = raw.replace(",", "")
        if not m.group("cur") and not m.group("suf"):
            if re.fullmatch(r"(19|20)\d\d", plain):
                continue
            if re.search(MONTH_WORDS + r"\s*$", before) or re.match(r"\s*" + MONTH_WORDS, after):
                continue
            if before.endswith("q") or before.endswith("week ") or re.search(r"top $|bottom $", before):
                continue
        val = float(plain)
        suf = m.group("suf")
        decimals = len(plain.split(".")[1]) if "." in plain else 0
        if suf in MULT:
            val *= MULT[suf]
        out.append({"text": m.group(0).strip(), "value": val, "percent": suf == "%", "decimals": decimals,
                    "scaled": suf in MULT, "neg": bool(m.group("neg"))})
    return out


def _matches(n: dict, e: float) -> bool:
    cands = [abs(e)]
    if n["percent"]:
        cands = [abs(e) * 100, abs(e)]
    v = abs(n["value"])
    step = 10 ** (-n["decimals"])
    for c in cands:
        if n["scaled"]:
            if abs(c - v) <= 0.051 * max(abs(c), 1):     # "8.2L" style rounding
                return True
        elif abs(c - v) <= 0.5 * step + 1e-9 or (c and abs(c - v) / abs(c) <= 0.0005):
            return True
    return False


def trace_numbers(text: str, evidence: list[float], allowed_text: str = "") -> tuple[list[dict], list[dict]]:
    """Return (traced, untraced) numbers found in `text`."""
    allowed = {round(n["value"], 6) for n in extract_numbers(allowed_text)}
    ev = [e for e in evidence if e is not None and not (isinstance(e, float) and math.isnan(e))]
    traced, untraced = [], []
    for n in extract_numbers(text):
        if round(n["value"], 6) in allowed or any(_matches(n, e) for e in ev):
            traced.append(n)
        else:
            untraced.append(n)
    return traced, untraced


def table_evidence(tables: list[tuple[str, pd.DataFrame]]) -> tuple[list[float], str]:
    nums, labels = [], []
    for _, df in tables:
        for c in df.columns:
            if pd.api.types.is_numeric_dtype(df[c]):
                nums += [float(x) for x in df[c].dropna().head(500)]
                # derived values people naturally quote: differences and shares are added by the executor
            else:
                labels += [str(x) for x in df[c].dropna().head(200)]
        labels += [str(c) for c in df.columns]
    return nums, " ".join(labels)


def drop_untraced_sentences(text: str, untraced: list[dict]) -> str:
    if not untraced:
        return text
    bad = {u["text"] for u in untraced}
    sentences = re.split(r"(?<=[.!?])\s+", text)
    keep = [s for s in sentences if not any(b in s.replace("**", "") for b in bad)]
    return " ".join(keep)
