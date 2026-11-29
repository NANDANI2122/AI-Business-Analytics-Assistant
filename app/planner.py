"""Module 4 — Question understanding and planning (pipeline steps 3–4).

A question becomes a validated JSON Plan. Two planners produce the same Plan:
  * RulePlanner — offline, deterministic, no LLM (works everywhere, repeatable)
  * LLMPlanner  — asks the configured LLM for the Plan as JSON, validated by Pydantic

The Plan is then compiled to SQL by code we wrote and tested (executor.py), so
the LLM decides *what* to compute but never invents the numbers.
"""
from __future__ import annotations

import calendar
import re
from datetime import date
from typing import Literal, Optional

import pandas as pd
from pydantic import BaseModel, Field, ValidationError

from . import llm
from .fmt import plural
from .sql_runner import Dataset

Intent = Literal["metric", "breakdown", "trend", "compare_periods", "explain_change", "drivers",
                 "what_if", "forecast", "clarify", "unavailable", "sql"]


class Period(BaseModel):
    start: date          # inclusive
    end: date            # exclusive
    label: str


class Plan(BaseModel):
    intent: Intent
    question_type: Literal["descriptive", "diagnostic", "predictive", "prescriptive", "unclear"] = "descriptive"
    metric: Optional[str] = None
    dimension: Optional[str] = None
    filters: dict[str, list[str]] = Field(default_factory=dict)
    period: Optional[Period] = None          # main period (or "before" period for comparisons)
    period_b: Optional[Period] = None        # "after" period for comparisons
    grain: Optional[Literal["day", "week", "month", "quarter", "year"]] = None
    top_n: Optional[int] = None
    order: Literal["desc", "asc"] = "desc"
    per_group_best: bool = False             # e.g. "highest quarter in each year"
    driver: Optional[str] = None
    what_if: dict = Field(default_factory=dict)
    horizon: Optional[int] = None
    clarification: Optional[str] = None
    options: list[str] = Field(default_factory=list)
    sql: Optional[str] = None
    assumptions: list[str] = Field(default_factory=list)
    planner: str = "rules"


# ----------------------------------------------------------------------------
# Language normalisation (Hindi / Hinglish -> English intent words)
# ----------------------------------------------------------------------------
HINGLISH = [
    (r"sabse zyada|sabse jyada|sabse adhik|सबसे ज़्यादा|सबसे ज्यादा|सबसे अधिक", "most"),
    (r"sabse kam|सबसे कम", "least"),
    (r"kitni|kitna|kitne|कितनी|कितना|कितने", "how much"),
    (r"kyun|kyon|kyu|क्यों", "why"),
    (r"kaun ?sa|kaun ?si|konsa|konsi|कौन सा|कौन सी|कौनसा", "which"),
    (r"pichhle|pichle|पिछले|पिछला", "last"),
    (r"is saal|इस साल", "this year"),
    (r"pichle saal|पिछले साल", "last year"),
    (r"mahine|mahina|महीने|महीना", "month"),
    (r"\bsaal\b|साल", "year"),
    (r"bikri|बिक्री|sale ", "sales "),
    (r"munafa|munafaa|मुनाफा|मुनाफ़ा|fayda|फायदा", "profit"),
    (r"nuksaan|nuksan|घाटा|नुकसान|ghata", "loss"),
    (r"\bka\b|\bki\b|\bke\b|\bmein\b|\bme\b|\bhai\b|\bhua\b|\bhui\b|\bthi\b|\btha\b|\bkya\b|का|की|के|में|है|हुई|हुआ|क्या", " "),
    (r"\bhar\b|हर", "each"),
    (r"ke hisaab se|wise", " by "),
    (r"girna|gira|giri|kam hua|kam hui|गिरा|गिरी|घटा|घटी", "fell"),
    (r"badha|badhi|बढ़ा|बढ़ी", "rose"),
    (r"क्षेत्र", "region"),
    (r"श्रेणी", "category"),
    (r"ग्राहक|grahak", "customers"),
    (r"ऑर्डर", "orders"),
]
DEVANAGARI = re.compile(r"[ऀ-ॿ]")


def normalise(q: str) -> tuple[str, str]:
    lang = "hindi" if DEVANAGARI.search(q) else "english"
    s = q.lower()
    before = s
    for pat, rep in HINGLISH:
        s = re.sub(pat, rep, s)
    if lang == "english" and s != before and re.search(r"\b(kitni|kitna|kyun|kaun|bikri|munafa|sabse|saal|mahine|pichle)\b", before):
        lang = "hinglish"
    s = re.sub(r"\s+", " ", s).strip()
    return s, lang


MONTHS = {m.lower(): i for i, m in enumerate(calendar.month_name) if m}
MONTHS.update({m.lower(): i for i, m in enumerate(calendar.month_abbr) if m})
MONTHS.pop("may", None)
MONTHS["may"] = 5


def _month_period(y: int, m: int) -> Period:
    s = date(y, m, 1)
    e = date(y + (m == 12), m % 12 + 1, 1)
    return Period(start=s, end=e, label=f"{calendar.month_name[m]} {y}")


def _year_period(y: int) -> Period:
    return Period(start=date(y, 1, 1), end=date(y + 1, 1, 1), label=str(y))


def _quarter_period(y: int, q: int) -> Period:
    s = date(y, 3 * (q - 1) + 1, 1)
    e = date(y + (q == 4), (3 * q) % 12 + 1, 1)
    return Period(start=s, end=e, label=f"Q{q} {y}")


def _last_full_month(max_d: pd.Timestamp) -> tuple[int, int]:
    """Latest month that is complete in the data (data ending on the 9th means that month is partial)."""
    if max_d.day >= max_d.days_in_month - 2:  # data runs to (almost) the month's last day
        return max_d.year, max_d.month
    prev = max_d.replace(day=1) - pd.Timedelta(days=1)
    return prev.year, prev.month


def parse_periods(q: str, max_d: pd.Timestamp | None) -> tuple[list[Period], list[str]]:
    """Return periods mentioned in q, in chronological order, plus assumptions made."""
    found: list[tuple[int, Period]] = []
    notes: list[str] = []
    # Month + year ("April 2017", "apr 2017")
    for m in re.finditer(r"\b(" + "|".join(sorted(MONTHS, key=len, reverse=True)) + r")[a-z]*\.?,?\s+(\d{4})\b", q):
        found.append((m.start(), _month_period(int(m.group(2)), MONTHS[m.group(1)])))
    # Quarter ("Q1 2017", "quarter 2 of 2016")
    for m in re.finditer(r"\bq([1-4])\s*(?:of\s*)?(\d{4})\b", q):
        found.append((m.start(), _quarter_period(int(m.group(2)), int(m.group(1)))))
    # Bare years not already part of the above
    covered = {p.label[-4:] for _, p in found}
    for m in re.finditer(r"\b(19[89]\d|20[0-4]\d)\b", q):
        if m.group(1) not in covered:
            found.append((m.start(), _year_period(int(m.group(1)))))
    # Relative periods, anchored to the end of the data (not today's date)
    if max_d is not None:
        y, mo = _last_full_month(max_d)
        if re.search(r"\b(last|previous|past) month\b|\bthis month\b", q):
            p = _month_period(y, mo)
            prev = _month_period(y - (mo == 1), 12 if mo == 1 else mo - 1)
            if re.search(r"\b(why|fell|drop|fall|rose|change|compare|vs|grow)", q):
                found += [(0, prev), (1, p)]
            else:
                found.append((0, p))
            notes.append(f"'Last month' read as {p.label}, the latest complete month in the data")
        elif re.search(r"\b(last|previous|past) year\b|\bthis year\b", q):
            yr = max_d.year if "this year" in q else max_d.year - 1
            found.append((0, _year_period(yr)))
            notes.append(f"Read as calendar year {yr} (data ends {max_d:%d %b %Y})")
        elif re.search(r"\b(last|previous|past) quarter\b", q):
            qn = (mo - 1) // 3 + 1
            if mo % 3 != 0:      # current quarter not complete: step back one
                qn -= 1
            yq = y
            if qn == 0:
                qn, yq = 4, y - 1
            p = _quarter_period(yq, qn)
            pq, py = (qn - 1, yq) if qn > 1 else (4, yq - 1)
            found.append((1, p))
            if re.search(r"\b(vs|versus|before|compare|change|grow|fell|rose|why)", q):
                found.append((0, _quarter_period(py, pq)))
            notes.append(f"'Last quarter' read as {p.label}, the latest complete quarter in the data")
        elif re.search(r"\blast (\d+) months\b", q):
            n = int(re.search(r"\blast (\d+) months\b", q).group(1))
            end = _month_period(y, mo).end
            start = (pd.Timestamp(end) - pd.DateOffset(months=n)).date()
            found.append((1, Period(start=start, end=end, label=f"{n} months to {calendar.month_abbr[mo]} {y}")))
            if re.search(r"\b(vs|versus|before|compare|change|grow)", q):
                pstart = (pd.Timestamp(start) - pd.DateOffset(months=n)).date()
                found.append((0, Period(start=pstart, end=start, label=f"{n} months to {(pd.Timestamp(start) - pd.Timedelta(days=1)):%b %Y}")))
    found.sort(key=lambda t: t[1].start)
    # de-duplicate
    out, seen = [], set()
    for _, p in found:
        if p.label not in seen:
            out.append(p)
            seen.add(p.label)
    return out, notes


# ----------------------------------------------------------------------------
# Rule-based planner
# ----------------------------------------------------------------------------
def _find_phrases(q: str, phrases: dict[str, list[str]]) -> list[tuple[str, str, int]]:
    """Return (key, matched phrase, position) for every phrase found, longest phrases first,
    without letting a shorter phrase reuse characters of a longer match."""
    cands = sorted(((len(p), k, p) for k, ps in phrases.items() for p in ps if p), reverse=True)
    used = [False] * len(q)
    hits = []
    for _, key, p in cands:
        for m in re.finditer(r"(?<![a-z0-9])" + re.escape(p.lower()) + r"(?![a-z0-9])", q):
            if not any(used[m.start():m.end()]):
                hits.append((key, p, m.start()))
                for i in range(m.start(), m.end()):
                    used[i] = True
    return sorted(hits, key=lambda h: h[2])


def _syn(words: list[str]) -> list[str]:
    """Synonyms plus their normalised form, so a column called 'munafa' still matches after
    the question's 'munafa' has been translated to 'profit'."""
    out = []
    for w in words:
        out += [w.lower(), normalise(w)[0]]
    return [w for w in dict.fromkeys(out) if w.strip()]


class RulePlanner:
    def __init__(self, ds: Dataset):
        self.ds = ds
        self.cfg = ds.config
        tr = ds.time_range()
        self.max_d = tr[1] if tr else None
        self.min_d = tr[0] if tr else None
        # values for filters (only short categorical lists, text values)
        self.values: dict[str, list[str]] = {}
        for k, d in self.cfg.dimensions.items():
            vals = [v for v in ds.distinct_values(d.column) if not re.fullmatch(r"[\d.\-]+", v) and len(v) >= 3
                    and v.lower() not in ("none", "unknown", "other")]
            if vals:
                self.values[k] = vals

    def plan(self, question: str, history: list[Plan] | None = None) -> Plan:
        q, lang = normalise(question)
        cfg = self.cfg
        prev = history[-1] if history else None
        assumptions: list[str] = []
        if lang != "english":
            assumptions.append(f"Question understood as {lang}; translated internally to English terms")

        # ---- metric
        metric_hits = _find_phrases(q, {k: _syn(m.synonyms + [k.replace("_", " ")]) for k, m in cfg.metrics.items()})
        aff = re.search(r"\b(affect|affects|impact|effect|influence)\b", q)
        if aff:   # "how does A affect B": B is the target metric, A the driver
            metric_hits.sort(key=lambda h: (h[2] < aff.start(), h[2]))
        metric_keys = list(dict.fromkeys(h[0] for h in metric_hits))
        q_full = q
        for _, phrase, pos in metric_hits:   # hide metric words so "late delivery rate" is not read as a filter
            q = q[:pos] + " " * len(phrase) + q[pos + len(phrase):]

        # ---- unavailable concepts
        unav = _find_phrases(q, {"x": cfg.unavailable})
        if unav and not metric_keys:
            term = unav[0][1]
            return Plan(intent="unavailable", question_type="unclear", planner="rules",
                        clarification=f"This dataset has no information about **{term}**, so I can't answer "
                                      f"that without guessing. It does contain: "
                                      + ", ".join(m.label.lower() for m in cfg.metrics.values()) + ".")

        # ---- filters (dimension values named in the question)
        filters: dict[str, list[str]] = {}
        val_hits = _find_phrases(q, {f"{k}::{v}": [v.lower()] for k, vs in self.values.items() for v in vs})
        for key, _, _ in val_hits:
            dim, val = key.split("::", 1)
            filters.setdefault(dim, [])
            if val not in filters[dim]:
                filters[dim].append(val)

        # ---- dimension to break down by
        dim_syn = {k: _syn(d.synonyms) for k, d in cfg.dimensions.items()}
        dim_hits = _find_phrases(q, dim_syn)
        dimension = None
        trig = r"(which|by|per|each|every|top|best|worst|across|wise|bottom|most|least|kaun)"
        for key, phrase, pos in dim_hits:
            before = q[max(0, pos - 25):pos]
            after = q[pos + len(phrase): pos + len(phrase) + 8]
            triggered = re.search(trig + r"\s*(\d+\s*)?(the\s*)?$", before) or after.startswith("-wise") \
                or after.strip().startswith("wise")
            if triggered:
                dimension = key
                break
        if dimension is None:
            vals_lower = [v.lower() for vs in filters.values() for v in vs]
            for key, phrase, pos in dim_hits:
                before = q[:pos].rstrip()
                if key not in filters and not any(before.endswith(v) for v in vals_lower):
                    dimension = key
                    break

        # ---- periods
        periods, notes = parse_periods(q, self.max_d)
        assumptions += notes

        # ---- intent words
        is_why = bool(re.search(r"\bwhy\b|\breason\b|\bcause\b|what (caused|drove|explains)|how do(es)? .* affect|impact of|effect of", q_full))
        is_whatif = bool(re.search(r"\bwhat if\b|\bwhat would\b|\bif (we|i|no)\b|\bsuppose\b|\bwould have been\b|\bhad been\b", q))
        is_forecast = bool(re.search(r"\b(forecast|predict|projection|next (\d+ )?(month|quarter|year|week)s?|expected|will .* be)\b", q))
        is_trend = bool(re.search(r"\b(trend|over time|monthly|month by month|each month|per month|by month|"
                                  r"quarterly|each quarter|by quarter|yearly|each year|by year|per year|annual|"
                                  r"weekly|each week|daily|changed? (from|over|during)|how has|how did .* change)\b", q))
        is_growth = bool(re.search(r"\b(grow|growth|grew|increase|decrease|change|compared?|vs|versus|percentage|percent)\b", q))
        is_rank = bool(re.search(r"\b(top|best|worst|highest|lowest|most|least|biggest|largest|smallest|which|bottom|rank)\b", q))
        is_recent_vague = bool(re.search(r"\b(recently|lately|how did we do|how are we doing|how is business|overall performance)\b", q))
        top_n = None
        m = re.search(r"\b(top|bottom|which|best|worst)\s+(\d{1,3})\b", q) or re.search(r"\b(\d{1,3})\s+(?:best|worst|top)\b", q)
        if m:
            top_n = int(m.group(2) if m.lastindex and m.lastindex >= 2 else m.group(1))
        order = "asc" if re.search(r"\b(lowest|least|worst|bottom|lost|lose|loss|losing|smallest|fewest)\b", q_full) else "desc"

        # ---- follow-up questions inherit from the previous plan
        followup = prev is not None and bool(re.match(r"^(now|and|what about|how about|same|only|also|just|ok|then)\b", q))
        if followup and prev.intent not in ("clarify", "unavailable"):
            metric = metric_keys[0] if metric_keys else prev.metric
            new_filters = {**prev.filters, **filters}
            p = prev.model_copy(update={
                "metric": metric,
                "filters": new_filters,
                "dimension": dimension or prev.dimension,
                "period": periods[0] if len(periods) == 1 else (prev.period if not periods else periods[0]),
                "period_b": periods[1] if len(periods) > 1 else prev.period_b,
                "assumptions": assumptions + ["Follow-up: kept the previous question's settings and applied the change"],
                "planner": "rules",
            })
            return p

        # ---- vague questions -> ask
        if is_recent_vague and not periods:
            return Plan(intent="clarify", question_type="unclear", planner="rules",
                        clarification="\"Recently\" can mean different things. Which comparison do you want?",
                        options=["Sales last month vs the month before",
                                 "Sales last quarter vs the quarter before",
                                 "Sales in the last 12 months vs the 12 months before"] if "sales" in cfg.metrics else
                                [f"{cfg.metrics[cfg.default_metric].label} last month vs the month before",
                                 f"{cfg.metrics[cfg.default_metric].label} trend over the last 12 months"])
        lost_money = bool(re.search(r"\b(lost|lose|losing)\b.*\bmoney\b|\bloss", q_full))
        if is_rank and dimension and not metric_keys and not is_why and not lost_money:
            label = cfg.dimensions[dimension].label.lower()
            opts = [k for k in cfg.metrics if cfg.metrics[k].format in ("currency", "int")][:3]
            return Plan(intent="clarify", question_type="unclear", planner="rules", dimension=dimension,
                        clarification=f"\"Best\" {label} could mean several things. Best by which measure?",
                        options=[f"Top 10 {plural(label)} by {cfg.metrics[k].label.lower()}" for k in opts])

        metric = metric_keys[0] if metric_keys else cfg.default_metric
        if not metric_keys:
            assumptions.append(f"No measure named; used {cfg.metrics[metric].label.lower()}")
        # "lost money" -> profit, ascending
        if re.search(r"\b(lost|lose|losing|loss)\b", q_full):
            pk = next((k for k, m in cfg.metrics.items() if "profit" in _syn(m.synonyms + [k])), None)
            if pk:
                metric = pk

        base = dict(metric=metric, filters=filters, assumptions=assumptions, planner="rules", order=order)

        # ---- what-if
        if is_whatif:
            wi = self._what_if(q_full)
            if wi:
                return Plan(intent="what_if", question_type="prescriptive", period=periods[0] if periods else None,
                            what_if=wi, **{**base, "metric": wi.get("metric", metric)})

        # ---- forecast
        if is_forecast:
            hm = re.search(r"next (\d+) (month|quarter)", q)
            h = int(hm.group(1)) * (3 if hm and hm.group(2) == "quarter" else 1) if hm else (3 if "quarter" in q else 1)
            return Plan(intent="forecast", question_type="predictive", horizon=h, grain="month", **base)

        # ---- why
        if is_why:
            if len(periods) >= 2:
                return Plan(intent="explain_change", question_type="diagnostic", period=periods[0],
                            period_b=periods[-1], **base)
            driver = None
            drv_hits = _find_phrases(q_full, {k: [k, k + "s", d.label.lower(), d.column.replace("_", " ")] for k, d in cfg.drivers.items()})
            if drv_hits:
                driver = drv_hits[0][0]
            if len(metric_keys) >= 2 and {"profit", "sales"} <= set(metric_keys) and "margin" in cfg.metrics:
                base["metric"] = "margin"
                assumptions.append("'Profit low compared with sales' analysed as profit margin (profit ÷ sales)")
            if re.search(r"\b(fell|fall|drop|dropped|decline|declined|rose|rise|increase|increased|went down|went up|down|up)\b", q) and self.max_d is not None and not periods:
                y, mo = _last_full_month(self.max_d)
                a = _month_period(y - (mo == 1), 12 if mo == 1 else mo - 1)
                b = _month_period(y, mo)
                assumptions.append(f"No period named; compared {a.label} with {b.label}, the latest complete months")
                return Plan(intent="explain_change", question_type="diagnostic", period=a, period_b=b, **base)
            return Plan(intent="drivers", question_type="diagnostic", driver=driver,
                        period=periods[0] if periods else None, dimension=dimension, **base)

        # ---- compare two periods
        if len(periods) >= 2 and is_growth and not is_trend:
            return Plan(intent="compare_periods", period=periods[0], period_b=periods[-1], **base)

        # ---- trend
        if is_trend or (len(periods) >= 2 and not dimension):
            grain = ("quarter" if "quarter" in q else "year" if re.search(r"year|annual", q) and len(periods) != 1
                     else "week" if "week" in q else "day" if "daily" in q else "month")
            per_group = bool(re.search(r"\b(in |for )?(each|every) year\b", q)) and grain == "quarter"
            if per_group:
                assumptions.append("Found the best quarter separately for each year")
            per = periods[0] if len(periods) == 1 else (
                Period(start=periods[0].start, end=periods[-1].end, label=f"{periods[0].label}–{periods[-1].label}")
                if len(periods) > 1 else None)
            return Plan(intent="trend", grain=grain, period=per, per_group_best=per_group, **base)

        # ---- breakdown / ranking
        if dimension:
            if top_n is None and re.search(r"\b(which|highest|lowest|most|least|best|worst|biggest)\b", q) \
                    and not re.search(r"\b(top|bottom)\b", q):
                top_n = 1
            if dimension in filters and len(filters[dimension]) <= 1:
                filters.pop(dimension)
            return Plan(intent="breakdown", dimension=dimension, top_n=top_n,
                        period=periods[0] if periods else None, **base)

        return Plan(intent="metric", period=periods[0] if periods else None, **base)

    def _what_if(self, q: str) -> dict | None:
        cfg = self.cfg
        pct = re.search(r"(\d+(?:\.\d+)?)\s*(%|percent)", q)
        val = float(pct.group(1)) / 100 if pct else None
        if "discount_cap" in cfg.what_if and "discount" in q and val is not None:
            return {"type": "discount_cap", "cap": val, "metric": "profit"}
        if "promo_lift" in cfg.what_if and "promo" in q:
            mode = "none" if re.search(r"\b(no|stop|without|remove)\b", q) else "all"
            return {"type": "promo_lift", "mode": mode, "metric": cfg.what_if["promo_lift"].get("metric", "sales")}
        if re.search(r"\bprice", q) and val is not None:
            sign = -1 if re.search(r"\b(cut|lower|reduce|decrease|drop)\b", q) else 1
            return {"type": "price_change", "change": sign * val, "metric": cfg.default_metric}
        return None


# ----------------------------------------------------------------------------
# LLM planner
# ----------------------------------------------------------------------------
PLAN_SYSTEM = """You turn a business user's question into a JSON analysis plan.
You NEVER compute or guess numbers; code will run the plan on the real data.
Reply with ONE JSON object only, matching this schema:
{
 "intent": one of ["metric","breakdown","trend","compare_periods","explain_change","drivers","what_if","forecast","clarify","unavailable","sql"],
 "question_type": "descriptive"|"diagnostic"|"predictive"|"prescriptive"|"unclear",
 "metric": metric key from the list, or null,
 "dimension": dimension key from the list, or null,
 "filters": {dimension_key: [exact values]},
 "period": {"start":"YYYY-MM-DD","end":"YYYY-MM-DD (exclusive)","label":"..."} or null,
 "period_b": same, the LATER period for comparisons, or null,
 "grain": "day"|"week"|"month"|"quarter"|"year"|null,
 "top_n": integer or null, "order": "desc"|"asc",
 "per_group_best": true if asking the best sub-period within each year,
 "driver": driver key or null,
 "what_if": {"type":"discount_cap","cap":0.2} | {"type":"price_change","change":0.05,"metric":"..."} | {"type":"promo_lift","mode":"all"|"none"} | {},
 "horizon": months to forecast or null,
 "clarification": question to ask the user if the request is vague, else null,
 "options": [2-3 short suggested rephrasings] when clarifying,
 "sql": a DuckDB SELECT over the view `data` ONLY when intent is "sql" (no other intent fits),
 "assumptions": [short notes on how you interpreted the question]
}
Rules: use only metric/dimension keys listed. Relative dates ("last month") are relative to the END of the data, not today.
If the question needs data that does not exist, use intent "unavailable" and explain in "clarification".
If it is vague (e.g. "best products" without a measure, "how did we do recently"), use "clarify".
"explain_change" needs period (earlier) and period_b (later). "why X is low/high" without two periods is "drivers".
Questions may be in Hindi or Hinglish: understand them, reply in English JSON."""


class LLMPlanner:
    def __init__(self, ds: Dataset, provider: str | None = None, model: str | None = None):
        self.ds, self.provider, self.model = ds, provider, model
        self.rules = RulePlanner(ds)

    def plan(self, question: str, history: list[Plan] | None = None) -> Plan:
        cfg = self.ds.config
        tr = self.ds.time_range()
        date_context = (
            f"Data covers {tr[0]:%Y-%m-%d} to {tr[1]:%Y-%m-%d}."
            if tr and pd.notna(tr[0]) and pd.notna(tr[1])
            else "No usable date range is available for this dataset. Do not assume dates or relative periods."
        )
        vals = {k: v[:25] for k, v in self.rules.values.items()}
        prompt = (f"{cfg.schema_text()}\n{date_context}\n"
                  f"Known values for filters: {vals}\n"
                  f"Drivers: {list(cfg.drivers)}; what-if available: {list(cfg.what_if)}\n")
        if history:
            prompt += "Previous plan (for follow-up questions): " + history[-1].model_dump_json(exclude={"sql"}) + "\n"
        prompt += f"\nQuestion: {question}\nJSON plan:"
        err = None
        for _ in range(3):
            try:
                raw = llm.generate(prompt if not err else prompt + f"\nYour previous reply was invalid: {err}. Fix it.",
                                   system=PLAN_SYSTEM, provider=self.provider, model=self.model, json_mode=True)
                data = llm.parse_json(raw)
                data["planner"] = f"llm:{self.provider or llm.current_provider()}"
                plan = Plan(**{k: v for k, v in data.items() if v is not None or k in ("metric", "dimension")})
                self._validate(plan)
                return plan
            except (ValidationError, ValueError, llm.LLMError) as e:
                err = str(e)[:300]
                if isinstance(e, llm.LLMError):
                    break
        p = self.rules.plan(question, history)
        p.assumptions.append(f"LLM planner failed ({(err or '')[:220]}); used the rule-based planner")
        return p

    def _validate(self, p: Plan):
        cfg = self.ds.config
        if p.metric and p.metric not in cfg.metrics:
            raise ValueError(f"unknown metric {p.metric}; choose from {list(cfg.metrics)}")
        if p.dimension and p.dimension not in cfg.dimensions:
            raise ValueError(f"unknown dimension {p.dimension}; choose from {list(cfg.dimensions)}")
        for k in p.filters:
            if k not in cfg.dimensions:
                raise ValueError(f"unknown filter dimension {k}")
        if p.intent == "explain_change" and not (p.period and p.period_b):
            raise ValueError("explain_change needs period and period_b")
        if p.intent == "sql" and not p.sql:
            raise ValueError("intent sql needs sql")
        if p.intent not in ("clarify", "unavailable", "sql") and not p.metric:
            p.metric = cfg.default_metric


def get_planner(ds: Dataset, provider: str | None = None, model: str | None = None):
    p = provider or llm.current_provider()
    if p != "none" and llm.is_available(p):
        return LLMPlanner(ds, provider=p, model=model)
    return RulePlanner(ds)
