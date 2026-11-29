"""generate_answer(question) — the full pipeline in one call.

Question → Plan → Execute (SQL / functions) → Verify → Answer card.
Used by the Streamlit app and by the evaluation harness, so the evaluation
measures exactly what users see.
"""
from __future__ import annotations

import re

import pandas as pd

from . import llm
from .executor import Executor, Result
from .planner import Plan, RulePlanner, get_planner
from .sql_runner import Dataset, UnsafeSQL
from .verify import drop_untraced_sentences, table_evidence, trace_numbers

NARRATIVE_SYSTEM = """You explain analysis results to a small-business owner with no data background.
Use ONLY numbers that appear in the facts and tables given. Do not calculate new numbers.
Write 2-4 short sentences: what happened, why (if the facts say), and one practical suggestion.
Plain English, no jargon, no markdown headers."""

SQL_FIX_SYSTEM = """You write one DuckDB SELECT query over the view `data`. Use only the listed columns and metric
expressions. Reply with JSON: {"sql": "..."}"""


def _card_text(r: Result) -> str:
    return " ".join(x for x in [r.headline, r.root_cause or "", r.context or "", r.recommendation or "", *r.details] if x)


def _verify(r: Result, question: str):
    nums, labels = table_evidence(r.tables)
    evidence = r.evidence + nums
    allowed = question + " " + labels + " " + (r.plan.period.label if r.plan.period else "") + " " + \
        (r.plan.period_b.label if r.plan.period_b else "")
    traced, untraced = trace_numbers(_card_text(r), evidence, allowed)
    r.numbers_checked = len(traced) + len(untraced)
    r.numbers_traced = len(traced)
    r.untraced = [u["text"] for u in untraced]
    if r.explanation:
        t2, u2 = trace_numbers(r.explanation, evidence, allowed)
        r.numbers_checked += len(t2) + len(u2)
        r.numbers_traced += len(t2)
        if u2:
            r.untraced += [u["text"] for u in u2]
            r.explanation = drop_untraced_sentences(r.explanation, u2) or None
    r.checks.append(("Every number in the answer traces to a computed result", not r.untraced,
                     f"{r.numbers_traced}/{r.numbers_checked} traced" + (f"; removed: {', '.join(r.untraced)}" if r.untraced else "")))
    if r.status == "ok":
        r.checks.append(("Query results are not empty", bool(r.queries), f"{len(r.queries)} queries run"))


def _llm_explanation(r: Result, question: str, provider: str | None, model: str | None) -> str | None:
    facts = _card_text(r).replace("**", "")
    tabs = "\n\n".join(f"{name}:\n{df.head(15).to_string(index=False)}" for name, df in r.tables[:3])
    prompt = f"Question: {question}\n\nFacts (computed):\n{facts}\n\nTables:\n{tabs}\n\nExplanation:"
    try:
        return llm.generate(prompt, system=NARRATIVE_SYSTEM, provider=provider, model=model, temperature=0.2).strip()
    except llm.LLMError:
        return None


def generate_answer(ds: Dataset, question: str, history: list[Plan] | None = None,
                    provider: str | None = None, model: str | None = None,
                    llm_explanation: bool = True) -> Result:
    prov = provider or llm.current_provider()
    planner = get_planner(ds, prov, model)
    plan = planner.plan(question, history)
    ex = Executor(ds)
    try:
        r = _execute_with_retry(ex, plan, ds, prov, model)
    except Exception as e:  # noqa: BLE001  (show the error, never crash the chat)
        r = Result(plan=plan, status="error", headline=f"Sorry, I couldn't compute that: {str(e).splitlines()[0][:200]}")
        r.queries = [(rec.purpose, rec.sql) for rec in ds.query_log[-3:]]
        return r

    # vague question: ask, but also show the most likely reading
    if r.status == "clarify" and r.options:
        try:
            guess = RulePlanner(ds).plan(r.options[0])
            if guess.intent not in ("clarify", "unavailable"):
                fb = Executor(ds).execute(guess)
                _verify(fb, r.options[0])
                r.fallback = fb
        except Exception:  # noqa: BLE001
            pass

    if r.status == "ok" and llm_explanation and prov != "none" and llm.is_available(prov):
        r.explanation = _llm_explanation(r, question, prov, model)
        r.narrative_source = f"llm:{prov}"
    _verify(r, question)
    return r


def _execute_with_retry(ex: Executor, plan: Plan, ds: Dataset, prov: str, model: str | None) -> Result:
    if plan.intent != "sql":
        return ex.execute(plan)
    err = None
    for attempt in range(3):
        try:
            return ex.execute(plan)
        except UnsafeSQL:
            raise
        except Exception as e:  # noqa: BLE001
            err = str(e).splitlines()[0]
            if not llm.is_available(prov):
                raise
            prompt = (f"{ds.config.schema_text()}\nColumns: {ds.columns()}\nThis query failed:\n{plan.sql}\n"
                      f"Error: {err}\nWrite a corrected query.")
            fixed = llm.parse_json(llm.generate(prompt, system=SQL_FIX_SYSTEM, provider=prov, model=model, json_mode=True))
            plan.sql = fixed["sql"]
            plan.assumptions.append(f"Query retried after error: {err[:80]}")
    raise RuntimeError(err or "query failed")


def suggested_questions(ds: Dataset) -> list[str]:
    cfg = ds.config
    m = cfg.metrics[cfg.default_metric].label.lower()
    dims = list(cfg.dimensions.values())
    tr = ds.time_range()
    qs = []
    if tr:
        qs.append(f"What was total {m} in {tr[1].year - 1}?")
        qs.append(f"How did monthly {m} change in {tr[1].year - (1 if tr[1].month < 6 else 0)}?")
    if dims:
        qs.append(f"Which {dims[0].label.lower()} has the highest {m}?")
    if "profit" in cfg.metrics:
        qs.append("Which 3 states lost the most money overall?" if "state" in cfg.dimensions else "Where do we lose money?")
    if cfg.drivers:
        k, d = next(iter(cfg.drivers.items()))
        tgt = "profit" if "profit" in cfg.metrics else cfg.default_metric
        if "avg_review" in cfg.metrics:
            tgt = "review score"
        qs.append(f"How does {d.label.lower()} affect {tgt}?")
    if tr:
        qs.append(f"Why did {m} fall last month?")
        qs.append(f"Forecast {m} for the next 3 months")
    if "discount_cap" in cfg.what_if:
        qs.append("What would 2017 profit have been if no discount had been above 20%?")
    if "promo_lift" in cfg.what_if:
        qs.append("What if every day had a promotion?")
    return qs[:8]


def result_to_dict(r: Result) -> dict:
    """Plain JSON form of an answer (used for saving answers and the PDF report)."""
    return {
        "intent": r.plan.intent, "status": r.status, "answer": r.headline, "root_cause": r.root_cause,
        "context": r.context, "recommendation": r.recommendation, "details": r.details,
        "main_value": r.main_value, "main_label": r.main_label,
        "queries": [q for _, q in r.queries], "checks": r.checks,
        "numbers_traced": f"{r.numbers_traced}/{r.numbers_checked}", "assumptions": r.plan.assumptions,
    }


def clean_md(s: str) -> str:
    return re.sub(r"\*\*", "", s or "")
