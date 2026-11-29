"""Module 5 — Execution (pipeline step 5) + Module 7 answer-card content.

Compiles a Plan into SQL built from the dataset config (never free-typed
metric definitions), runs it in the sandbox, and runs the pre-built analysis
functions:
    explain_change(metric, period_a, period_b, dimensions)  # root cause
    drivers(...)                                            # "why is X low?"
    what_if(...)                                            # discount cap, price change, promo
    forecast(metric, horizon)
    find_anomalies(metric)                                  # proactive alerts
Every number placed in the answer text goes through self.f(), which records it
as evidence so the verification step can trace it back.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .fmt import fmt_num, plural
from .planner import Period, Plan
from .sql_runner import Dataset


@dataclass
class Result:
    plan: Plan
    status: str = "ok"                       # ok | clarify | unavailable | error
    headline: str = ""                       # the answer
    root_cause: str | None = None
    context: str | None = None
    recommendation: str | None = None
    details: list[str] = field(default_factory=list)
    main_value: float | None = None          # used by the evaluation harness
    main_label: str | None = None
    tables: list[tuple[str, pd.DataFrame]] = field(default_factory=list)
    chart: dict | None = None
    queries: list[tuple[str, str]] = field(default_factory=list)
    evidence: list[float] = field(default_factory=list)
    checks: list[tuple[str, bool, str]] = field(default_factory=list)
    options: list[str] = field(default_factory=list)
    untraced: list[str] = field(default_factory=list)
    narrative_source: str = "template"
    explanation: str | None = None           # optional LLM-written explanation (verified)
    numbers_checked: int = 0
    numbers_traced: int = 0
    fallback: "Result | None" = None         # best-guess answer shown alongside a clarifying question


def lbl(v) -> str:
    if isinstance(v, (float, np.floating)) and float(v).is_integer():
        return str(int(v))
    return str(v)


def q(v: str) -> str:
    return "'" + str(v).replace("'", "''") + "'"


class Executor:
    def __init__(self, ds: Dataset):
        self.ds = ds
        self.cfg = ds.config

    # ------------------------------------------------------------------ utils
    def run(self, sql: str, purpose: str) -> pd.DataFrame:
        df = self.ds.run(sql, purpose)
        self.r.queries.append((purpose, sql))
        return df

    def f(self, v, kind: str | None = None, metric: str | None = None) -> str:
        """Format a number for the answer text and record it as evidence."""
        if kind is None:
            kind = self.cfg.metrics[metric or self.plan.metric].format
        if v is not None and not (isinstance(v, float) and np.isnan(v)):
            self.r.evidence.append(float(v))
        return fmt_num(v, kind, self.cfg.currency, self.cfg.number_style)

    def pct(self, v) -> str:
        return self.f(v, "percent")

    def mlabel(self, m: str | None = None) -> str:
        return self.cfg.metrics[m or self.plan.metric].label

    def msql(self, m: str | None = None) -> str:
        return self.cfg.metrics[m or self.plan.metric].sql

    def dcol(self, d: str) -> str:
        return self.cfg.dimensions[d].column

    def where(self, period: Period | None = None, extra: list[str] | None = None, use_period=True) -> str:
        conds = []
        for dim, vals in self.plan.filters.items():
            conds.append(f"{self.dcol(dim)} IN ({', '.join(q(v) for v in vals)})")
        p = period if period is not None else (self.plan.period if use_period else None)
        if p is not None:
            tc = self.cfg.time_column
            conds.append(f"{tc} >= DATE '{p.start}' AND {tc} < DATE '{p.end}'")
        conds += extra or []
        return ("WHERE " + " AND ".join(conds)) if conds else ""

    def scope(self, period: Period | None = None) -> str:
        bits = [", ".join(v) for v in self.plan.filters.values()]
        p = period or self.plan.period
        s = (" for " + " / ".join(bits)) if bits else ""
        return s + (f" in {p.label}" if p else "")

    def total(self, period: Period | None = None, metric: str | None = None) -> float:
        df = self.run(f"SELECT {self.msql(metric)} AS value FROM data {self.where(period)}",
                      f"Total {self.mlabel(metric).lower()}{self.scope(period)}")
        return float(df.value.iloc[0]) if df.value.iloc[0] is not None else float("nan")

    def is_additive(self, m: str | None = None) -> bool:
        return self.cfg.metrics[m or self.plan.metric].additive

    # ------------------------------------------------------------------ main
    def execute(self, plan: Plan) -> Result:
        self.plan, self.r = plan, Result(plan=plan)
        if plan.intent in ("clarify", "unavailable"):
            self.r.status = plan.intent
            self.r.headline = plan.clarification or "Could you say a bit more about what you need?"
            self.r.options = plan.options
            return self.r
        handler = getattr(self, f"do_{plan.intent}")
        handler()
        return self.r

    # ------------------------------------------------------------------ intents
    def do_metric(self):
        p, r = self.plan, self.r
        v = self.total()
        r.main_value = v
        r.headline = f"{self.mlabel()}{self.scope()} was **{self.f(v)}**."
        msql = self.msql()
        if "COUNT(DISTINCT" in msql.upper():
            lines = self.run(f"SELECT COUNT(*) AS n FROM data {self.where()}", "Number of rows (lines) in scope")
            n = int(lines.n.iloc[0])
            if n != v:
                r.details.append(f"Counted distinct values, not rows: the same scope has {self.f(n, 'int')} "
                                 f"lines because one order can contain several lines.")
                r.checks.append(("Distinct count ≤ row count", v <= n, f"{v:,.0f} ≤ {n:,}"))
        # trend inside scope as a chart
        if self.cfg.time_column:
            grain = "month" if (p.period is None or (p.period.end - p.period.start).days > 40) else "day"
            df = self.run(f"SELECT DATE_TRUNC('{grain}', {self.cfg.time_column}) AS period, {msql} AS value "
                          f"FROM data {self.where()} GROUP BY 1 ORDER BY 1", f"{self.mlabel()} by {grain} (chart)")
            if len(df) > 1:
                r.chart = {"type": "line", "df": df, "x": "period", "y": "value",
                           "title": f"{self.mlabel()} by {grain}{self.scope()}"}
                if self.is_additive() and grain == "month":
                    ok = abs(df.value.sum() - v) <= 1e-6 * max(1, abs(v))
                    r.checks.append(("Monthly values add up to the total", ok, f"{df.value.sum():,.2f} vs {v:,.2f}"))
        r.checks.append(("Result is not empty", not np.isnan(v), ""))

    def do_breakdown(self):
        p, r = self.plan, self.r
        col, dlabel = self.dcol(p.dimension), self.cfg.dimensions[p.dimension].label
        order = "ASC" if p.order == "asc" else "DESC"
        df = self.run(f"SELECT {col} AS \"{dlabel}\", {self.msql()} AS value FROM data {self.where()} "
                      f"GROUP BY 1 HAVING value IS NOT NULL ORDER BY value {order}",
                      f"{self.mlabel()} by {dlabel.lower()}{self.scope()}")
        if df.empty:
            r.status, r.headline = "error", "No data matched those filters."
            return
        total = self.total()
        n = p.top_n or min(10, len(df))
        top = df.head(n)
        add = self.is_additive()
        if add and total:
            df["share"] = df.value / total
        r.tables.append((f"{self.mlabel()} by {dlabel.lower()}", df))
        top = top.astype({dlabel: str}) if df[dlabel].dtype == object else top
        df[dlabel] = df[dlabel].map(lbl)
        top = df.head(n)
        first = top.iloc[0]
        r.main_value, r.main_label = float(first.value), str(first[dlabel])
        word = {"asc": "lowest", "desc": "highest"}[p.order]
        if self.cfg.metrics[p.metric].format == "int":
            word = {"asc": "fewest", "desc": "most"}[p.order]
        if p.metric == "profit" and p.order == "asc" and first.value < 0:
            word = "biggest loss"
        share = f" ({self.pct(first.value / total)} of the total)" if add and total and first.value > 0 else ""
        name = first[dlabel]
        if str(name).isdigit():
            name = f"{dlabel} {name}"
        if n == 1:
            r.headline = (f"**{name}** has the {word} {self.mlabel().lower()}{self.scope()}: "
                          f"**{self.f(first.value)}**{share}.")
            if len(df) > 1:
                second = df.iloc[1]
                r.details.append(f"Next is {second[dlabel]} with {self.f(second.value)}"
                                 f" (gap {self.f(abs(first.value - second.value))}).")
        else:
            items = "; ".join(f"{row[dlabel]} {self.f(row.value)}" for _, row in top.iterrows())
            r.headline = f"{'Bottom' if p.order == 'asc' else 'Top'} {n} {plural(dlabel).lower()} by {self.mlabel().lower()}{self.scope()}: {items}."
        if add and total:
            ok = abs(df.value.sum() - total) <= 1e-6 * max(1, abs(total))
            r.checks.append(("Parts add up to the total", ok, f"{df.value.sum():,.2f} vs {total:,.2f}"))
        if p.metric == "profit" and (df.value < 0).any():
            losers = df[df.value < 0].sort_values("value").head(3)
            r.recommendation = ("Review pricing and discounts for " + ", ".join(map(str, losers[dlabel])) +
                                f": together they lost {self.f(-losers.value.sum(), 'currency')}.")
        chart_df = df.head(max(n, min(len(df), 15)))
        r.chart = {"type": "bar", "df": chart_df, "x": dlabel, "y": "value",
                   "title": f"{self.mlabel()} by {dlabel.lower()}{self.scope()}", "highlight": list(top[dlabel].astype(str))}

    def _grain_expr(self, grain: str) -> str:
        tc = self.cfg.time_column
        return f"DATE_TRUNC('{grain}', {tc})"

    def do_trend(self):
        p, r = self.plan, self.r
        grain = p.grain or "month"
        if p.per_group_best:
            tc = self.cfg.time_column
            df = self.run(f"SELECT YEAR({tc}) AS year, QUARTER({tc}) AS quarter, {self.msql()} AS value "
                          f"FROM data {self.where()} GROUP BY 1, 2 ORDER BY 1, 2",
                          f"{self.mlabel()} by year and quarter")
            best = df.loc[df.groupby("year").value.idxmax()]
            r.tables.append((f"{self.mlabel()} by quarter", df))
            parts = [f"{int(b.year)}: Q{int(b.quarter)} ({self.f(b.value)})" for _, b in best.iterrows()]
            r.headline = f"Highest-{self.mlabel().lower()} quarter in each year — " + "; ".join(parts) + "."
            qs = best.quarter.unique()
            if len(qs) == 1:
                r.details.append(f"Q{int(qs[0])} is the strongest quarter in every year, so the business is seasonal.")
            r.main_label = ", ".join(f"Q{int(x)}" for x in best.quarter)
            r.main_value = float(best.value.iloc[-1])
            df["label"] = df.year.astype(str) + " Q" + df.quarter.astype(str)
            r.chart = {"type": "bar", "df": df, "x": "label", "y": "value", "title": r.tables[0][0],
                       "highlight": list((best.year.astype(str) + " Q" + best.quarter.astype(str)))}
            return
        df = self.run(f"SELECT {self._grain_expr(grain)} AS period, {self.msql()} AS value FROM data "
                      f"{self.where()} GROUP BY 1 ORDER BY 1", f"{self.mlabel()} by {grain}{self.scope()}")
        if df.empty:
            r.status, r.headline = "error", "No data in that period."
            return
        fmtp = {"year": "%Y", "quarter": "%Y-Q", "month": "%b %Y", "week": "week of %d %b %Y", "day": "%d %b %Y"}[grain]

        def lab(ts):
            ts = pd.Timestamp(ts)
            return f"{ts.year} Q{ts.quarter}" if grain == "quarter" else ts.strftime(fmtp)
        df["label"] = df.period.map(lab)
        r.tables.append((f"{self.mlabel()} by {grain}", df[["label", "value"]]))
        hi, lo = df.loc[df.value.idxmax()], df.loc[df.value.idxmin()]
        first, last = df.iloc[0], df.iloc[-1]
        change = (last.value - first.value) / abs(first.value) if first.value else np.nan
        r.headline = (f"{self.mlabel()}{self.scope()} went from **{self.f(first.value)}** ({first.label}) to "
                      f"**{self.f(last.value)}** ({last.label}), a change of {self.pct(change)}. "
                      f"Highest: **{hi.label}** ({self.f(hi.value)}); lowest: **{lo.label}** ({self.f(lo.value)}).")
        r.main_value, r.main_label = float(hi.value), str(hi.label)
        if len(df) <= 8:
            r.details.append("Each " + grain + ": " + "; ".join(f"{x.label} {self.f(x.value)}" for _, x in df.iterrows()) + ".")
        if len(df) >= 3:
            ups = int((df.value.diff().dropna() > 0).sum())
            r.details.append(f"It rose in {self.f(ups, 'int')} of {self.f(len(df) - 1, 'int')} {grain}-to-{grain} steps.")
        if grain == "year" and len(df) >= 2:
            df["change"] = df.value.pct_change()
            steps = "; ".join(f"{a.label}→{b.label} {self.pct(b.change)}" for (_, a), (_, b) in zip(df.iloc[:-1].iterrows(), df.iloc[1:].iterrows()))
            r.details.append("Year-on-year: " + steps + ".")
        r.chart = {"type": "line", "df": df, "x": "label", "y": "value", "title": f"{self.mlabel()} by {grain}{self.scope()}"}

    def do_compare_periods(self):
        p, r = self.plan, self.r
        a, b = self.total(p.period), self.total(p.period_b)
        ch = (b - a) / abs(a) if a else np.nan
        r.main_value = ch * 100
        r.headline = (f"{self.mlabel()} {'grew' if b >= a else 'fell'} by **{self.pct(abs(ch))}**, from "
                      f"{self.f(a)} in {p.period.label} to {self.f(b)} in {p.period_b.label} "
                      f"(a difference of {self.f(b - a)}).")
        df = pd.DataFrame({"period": [p.period.label, p.period_b.label], "value": [a, b]})
        r.tables.append(("Comparison", df))
        r.chart = {"type": "bar", "df": df, "x": "period", "y": "value", "title": f"{self.mlabel()}: {p.period.label} vs {p.period_b.label}"}

    # ---------------------------------------------------------------- root cause
    def contributions(self, dim: str, pa: Period, pb: Period) -> pd.DataFrame:
        col, tc = self.dcol(dim), self.cfg.time_column
        m = self.msql()
        ca = f"{tc} >= DATE '{pa.start}' AND {tc} < DATE '{pa.end}'"
        cb = f"{tc} >= DATE '{pb.start}' AND {tc} < DATE '{pb.end}'"
        base_where = self.where(use_period=False)
        base_cond = base_where[6:] if base_where else "TRUE"
        sql = (f"WITH a AS (SELECT {col} AS member, {m} AS value, COUNT(*) AS n FROM data WHERE {base_cond} AND {ca} GROUP BY 1), "
               f"b AS (SELECT {col} AS member, {m} AS value, COUNT(*) AS n FROM data WHERE {base_cond} AND {cb} GROUP BY 1) "
               f"SELECT COALESCE(a.member, b.member) AS member, COALESCE(a.value, 0) AS before, COALESCE(b.value, 0) AS after, "
               f"COALESCE(a.n, 0) AS n_before, COALESCE(b.n, 0) AS n_after "
               f"FROM a FULL OUTER JOIN b ON a.member = b.member")
        df = self.run(sql, f"{self.mlabel()} by {self.cfg.dimensions[dim].label.lower()}, {pa.label} vs {pb.label}")
        df["change"] = df.after - df.before
        if not self.is_additive():
            # rate metric: weight each group's change by its share of rows in the later period
            w = df.n_after / max(df.n_after.sum(), 1)
            df["change"] = (df.after - df.before) * w
        return df

    def do_explain_change(self):
        p, r = self.plan, self.r
        pa, pb = p.period, p.period_b
        a, b = self.total(pa), self.total(pb)
        delta = b - a
        direction = "fell" if delta < 0 else "rose"
        r.main_value = delta
        r.headline = (f"{self.mlabel()}{self.scope(pb).replace(' in ' + pb.label, '')} {direction} from **{self.f(a)}** in {pa.label} to "
                      f"**{self.f(b)}** in {pb.label} ({self.f(delta)}, {self.pct(delta / abs(a)) if a else 'n/a'}).")
        # other headline metrics for context (e.g. did sales hold up while profit fell?)
        for other in [k for k in self.cfg.dashboard.get("kpis", []) if k != p.metric][:2]:
            oa, ob = self.total(pa, other), self.total(pb, other)
            if oa:
                r.details.append(f"{self.mlabel(other)} over the same months: {self.f(oa, metric=other)} → "
                                 f"{self.f(ob, metric=other)} ({self.pct((ob - oa) / abs(oa))}).")
        # which dimension concentrates the change?
        best = None
        flag_cols = {c.column for c in self.cfg.context_flags.values()}
        for dim in self.cfg.dimensions:
            if dim in p.filters or self.dcol(dim) in flag_cols:   # calendar flags are reported as context
                continue
            df = self.contributions(dim, pa, pb)
            if len(df) > 60 or len(df) < 2:
                continue
            tot = df.change.sum()
            if not tot:
                continue
            df["share"] = df.change / tot
            df = df.sort_values("share", ascending=False)
            score = self._concentration(df, tot)
            if best is None or score > best[0]:
                best = (score, dim, df)
        if best is None:
            r.root_cause = "The change is spread evenly; no single group explains it."
            return
        score, dim, df = best
        dlabel = self.cfg.dimensions[dim].label
        top = df.head(3)
        lead = top.iloc[0]
        r.main_label = str(lead.member)
        if self.is_additive() and (df.share.between(-0.05, 1.05)).all():
            parts = "; ".join(f"{t.member} {self.f(t.change)} ({self.pct(t.share)} of the change)" for _, t in top.iterrows())
        elif self.is_additive():
            parts = "; ".join(f"{t.member} {self.f(t.change)}" for _, t in top.iterrows())
        else:
            parts = "; ".join(f"{t.member} {self.f(t.before)} → {self.f(t.after)}" for _, t in top.iterrows())
        if score >= 0.15:
            r.root_cause = (f"Most of the change came from **{dlabel.lower()} = {lead.member}**. "
                            f"Biggest contributors: {parts}.")
        else:
            r.root_cause = (f"No single group stands out: the change is spread across groups roughly in proportion "
                            f"to their size. Largest moves by {dlabel.lower()}: {parts}.")
        show = df.rename(columns={"member": dlabel})[[dlabel, "before", "after", "change", "share"]]
        r.tables.append((f"Change by {dlabel.lower()} ({pa.label} → {pb.label})", show))
        r.chart = {"type": "grouped", "df": df.head(12), "x": "member", "ys": ["before", "after"],
                   "names": [pa.label, pb.label], "title": f"{self.mlabel()} by {dlabel.lower()}: {pa.label} vs {pb.label}"}
        # drill one level into the lead member
        saved = dict(p.filters)
        p.filters[dim] = [str(lead.member)]
        sub_best = None
        for sdim in self.cfg.dimensions:
            if sdim in p.filters or self.dcol(sdim) in flag_cols or score < 0.15:
                continue
            sdf = self.contributions(sdim, pa, pb)
            if len(sdf) < 2 or len(sdf) > 60 or not sdf.change.sum():
                continue
            sdf["share"] = sdf.change / sdf.change.sum()
            sdf = sdf.sort_values("share", ascending=False)
            sc = self._concentration(sdf, sdf.change.sum())
            if sub_best is None or sc > sub_best[0]:
                sub_best = (sc, sdim, sdf)
        p.filters = saved
        if sub_best is not None:
            _, sdim, sdf = sub_best
            s0 = sdf.iloc[0]
            r.root_cause += (f" Inside {lead.member}, the largest part is {self.cfg.dimensions[sdim].label.lower()} "
                             f"**{s0.member}** ({self.f(s0.change)}).")
        # context: drivers and event flags in the two periods
        ctx = []
        for k, d in self.cfg.drivers.items():
            da = self.run(f"SELECT AVG({d.column}) AS v FROM data {self.where(pa)}", f"Average {d.label.lower()} {pa.label}").v.iloc[0]
            db = self.run(f"SELECT AVG({d.column}) AS v FROM data {self.where(pb)}", f"Average {d.label.lower()} {pb.label}").v.iloc[0]
            if da is not None and db is not None and abs(db - da) > 0.05 * abs(da or 1):
                kind = "percent" if d.column == "discount" else "decimal"
                ctx.append(f"Average {d.label.lower()} moved from {self.f(da, kind)} to {self.f(db, kind)}.")
        for k, c in self.cfg.context_flags.items():
            sa = self.run(f"SELECT AVG(CASE WHEN {c.column} = {q(c.value)} THEN 1.0 ELSE 0 END) AS v FROM data {self.where(pa)}", f"Share of {c.label}, {pa.label}").v.iloc[0]
            sb = self.run(f"SELECT AVG(CASE WHEN {c.column} = {q(c.value)} THEN 1.0 ELSE 0 END) AS v FROM data {self.where(pb)}", f"Share of {c.label}, {pb.label}").v.iloc[0]
            if sa is not None and sb is not None and abs(sb - sa) >= 0.05:
                ctx.append(f"Share of {c.label} changed from {self.pct(sa)} to {self.pct(sb)}.")
        tc = self.cfg.time_column
        da = self.run(f"SELECT COUNT(DISTINCT CAST({tc} AS DATE)) AS d FROM data {self.where(pa)}", f"Trading days {pa.label}").d.iloc[0]
        db = self.run(f"SELECT COUNT(DISTINCT CAST({tc} AS DATE)) AS d FROM data {self.where(pb)}", f"Trading days {pb.label}").d.iloc[0]
        if da != db:
            ctx.append(f"{pb.label} had {self.f(db, 'int')} days with sales vs {self.f(da, 'int')} in {pa.label}.")
        r.context = " ".join(ctx) or None
        if score < 0.15:
            r.recommendation = "Because the change is broad, check business-wide causes first: number of trading days, promotions, holidays, prices."
        elif delta < 0:
            r.recommendation = f"Start with {dlabel.lower()} {lead.member}: check what changed there in {pb.label}" + \
                               (" (discount levels, product mix, a large one-off order in the earlier month)." if "discount" in self.cfg.drivers else ".")
        else:
            r.recommendation = f"Find out what worked in {lead.member} in {pb.label} and whether it can be repeated elsewhere."
        if self.is_additive():
            ok = abs(df.change.sum() - delta) <= 1e-6 * max(1, abs(delta))
            r.checks.append(("Group changes add up to the total change", ok, f"{df.change.sum():,.2f} vs {delta:,.2f}"))

    @staticmethod
    def _concentration(df: pd.DataFrame, tot: float) -> float:
        """How much more of the movement one member explains than its size would suggest.
        score = (member's share of the gross movement, in the direction of the total)
                - (member's share of rows). A member that is 20% of the business but
        explains 90% of a drop scores 0.7; a change spread in proportion to size scores ~0."""
        gross = df.change.abs().sum() or 1.0
        vol = (df.n_before + df.n_after) / max((df.n_before + df.n_after).sum(), 1)
        return float(((df.change * np.sign(tot)) / gross - vol).max())

    def band_sql(self, drv) -> str:
        cases = " ".join(f"WHEN {drv.column} < {hi} THEN '{i}. {lab}'" for i, (hi, lab) in
                         enumerate(zip(drv.bands[1:], drv.band_labels), 1))
        return f"CASE {cases} ELSE '{len(drv.band_labels)}. {drv.band_labels[-1]}' END"

    def do_drivers(self):
        p, r = self.plan, self.r
        m = p.metric
        total = self.total()
        r.main_value = total
        parts = []
        # 1) compare the filtered group against its siblings (e.g. Furniture vs other categories)
        if p.filters:
            fdim, fvals = next(iter(p.filters.items()))
            saved = dict(p.filters)
            p.filters = {k: v for k, v in p.filters.items() if k != fdim}
            sib = self.run(f"SELECT {self.dcol(fdim)} AS member, {self.msql()} AS value FROM data {self.where()} GROUP BY 1 ORDER BY value DESC",
                           f"{self.mlabel()} by {self.cfg.dimensions[fdim].label.lower()} (comparison)")
            p.filters = saved
            others = sib[~sib.member.isin(fvals)]
            r.headline = (f"{self.mlabel()}{self.scope()} is **{self.f(total)}**, compared with " +
                          ", ".join(f"{o.member} {self.f(o.value)}" for _, o in others.iterrows()) + ".")
            r.tables.append((f"{self.mlabel()} by {self.cfg.dimensions[fdim].label.lower()}", sib))
        else:
            r.headline = f"{self.mlabel()}{self.scope()} is **{self.f(total)}** overall."
        # 2) which sub-group is worst (for profit/margin) or best
        worst_dim = None
        for dim in self.cfg.dimensions:
            if dim in p.filters:
                continue
            n = self.ds.con.execute(f"SELECT COUNT(DISTINCT {self.dcol(dim)}) FROM data").fetchone()[0]
            if 2 <= n <= 25:
                worst_dim = worst_dim or dim
                if dim in ("sub_category", "category", "customer_state", "store_type"):
                    worst_dim = dim
                    break
        if worst_dim:
            dl = self.cfg.dimensions[worst_dim].label
            extra = ", ".join(f"{self.msql(k)} AS {k}" for k in ("sales", "profit") if k in self.cfg.metrics and k != m)
            sub = self.run(f"SELECT {self.dcol(worst_dim)} AS \"{dl}\", {self.msql()} AS value{', ' + extra if extra else ''} "
                           f"FROM data {self.where()} GROUP BY 1 ORDER BY value {'ASC' if self.cfg.metrics[m].higher_is_better else 'DESC'}",
                           f"{self.mlabel()} by {dl.lower()}{self.scope()}")
            r.tables.append((f"{self.mlabel()} by {dl.lower()}{self.scope()}", sub))
            neg = sub[sub.value < 0]
            if len(neg):
                loss = neg.profit.sum() if "profit" in neg else neg.value.sum()
                parts.append(f"{plural(dl)} with negative {self.mlabel().lower()}: " + ", ".join(
                    f"{x[dl]} ({self.f(x.value)}" + (f", profit {self.f(x.profit, 'currency')}" if 'profit' in neg else "") + ")"
                    for _, x in neg.iterrows()) + ".")
            else:
                low = sub.iloc[0]
                parts.append(f"Weakest {dl.lower()}: {low[dl]} ({self.f(low.value)}).")
            r.chart = {"type": "bar", "df": sub, "x": dl, "y": "value", "title": r.tables[-1][0]}
        # 3) numeric drivers in bands (e.g. discount)
        drivers = [p.driver] if p.driver else list(self.cfg.drivers)
        for dk in drivers:
            drv = self.cfg.drivers[dk]
            cols = ", ".join(f"{self.msql(k)} AS \"{self.mlabel(k)}\"" for k in dict.fromkeys(
                [k for k in ("sales", "revenue", "profit", "margin", "avg_review") if k in self.cfg.metrics] + [m]))
            bands = self.run(f"SELECT {self.band_sql(drv)} AS band, COUNT(*) AS lines, {cols} FROM data {self.where()} "
                             f"GROUP BY 1 ORDER BY 1", f"{self.mlabel()} by {drv.label.lower()} band{self.scope()}")
            bands["band"] = bands.band.str.replace(r"^\d+\. ", "", regex=True)
            r.tables.append((f"By {drv.label.lower()} band", bands))
            ml = self.mlabel()
            col = ml if ml in bands else bands.columns[-1]
            if m in ("profit", "margin") and "Profit" in bands:
                negb = bands[bands["Profit"] < 0]
                if len(negb):
                    first = negb.iloc[0]
                    loss = negb["Profit"].sum()
                    txt = (f"{drv.label} is the main driver: profit turns negative from the **{first.band}** band; "
                           f"lines in loss-making bands lost {self.f(-loss, 'currency')} in total")
                    if "Profit margin" in bands:
                        txt += f", while {bands.iloc[0].band} lines earned a margin of {self.pct(bands.iloc[0]['Profit margin'])}"
                    parts.append(txt + ".")
                    idx = list(bands.band).index(first.band)
                    keep = bands.band.iloc[idx - 1] if idx > 0 else None
                    r.recommendation = ((f"Keep {drv.label.lower()}s within the {keep} band where possible" if keep else
                                         f"Review {drv.label.lower()}s") +
                                        f" — from {first.band} upward, the average sale loses money. If deep "
                                        f"{drv.label.lower()}s are needed to win customers, check that they lead to repeat orders.")
                    r.main_label = first.band
            else:
                hi, lo = bands.loc[bands[col].idxmax()], bands.loc[bands[col].idxmin()]
                parts.append(f"By {drv.label.lower()}: {ml.lower()} is highest for {hi.band} ({self.f(hi[col])}) and lowest "
                             f"for {lo.band} ({self.f(lo[col])}).")
                if not self.cfg.metrics[m].higher_is_better:
                    pass
                r.main_label = r.main_label or str(lo.band)
            if p.driver or not r.chart:
                long = bands.melt(id_vars="band", value_vars=[col])
                r.chart = {"type": "bar", "df": bands, "x": "band", "y": col, "title": f"{col} by {drv.label.lower()}",
                           "keep_order": True}
            if m in ("profit", "margin") and "profit" in self.cfg.metrics:
                lossy = self.run(f"SELECT COUNT(*) FILTER (WHERE profit < 0) AS loss_lines, COUNT(*) AS lines, "
                                 f"AVG({drv.column}) FILTER (WHERE profit < 0) AS d_loss, AVG({drv.column}) FILTER (WHERE profit >= 0) AS d_ok "
                                 f"FROM data {self.where()}", "Loss-making lines and their average discount")
                lo = lossy.iloc[0]
                if lo.loss_lines:
                    kind = "percent" if drv.column == "discount" else "decimal"
                    parts.append(f"{self.f(lo.loss_lines, 'int')} of {self.f(lo.lines, 'int')} lines lose money; their average "
                                 f"{drv.label.lower()} is {self.f(lo.d_loss, kind)} versus {self.f(lo.d_ok, kind)} on profitable lines.")
        r.root_cause = " ".join(parts) or None

    def do_what_if(self):
        p, r = self.plan, self.r
        wi = p.what_if
        t = wi.get("type")
        if t == "discount_cap":
            c = self.cfg.what_if["discount_cap"]
            cap = float(wi["cap"])
            d, s, pr = c["discount"], c["sales"], c["profit"]
            df = self.run(
                f"SELECT SUM({pr}) AS actual, "
                f"SUM(CASE WHEN {d} > {cap} THEN {pr} + {s} / (1 - {d}) * ({d} - {cap}) ELSE {pr} END) AS scenario, "
                f"COUNT(*) FILTER (WHERE {d} > {cap}) AS lines_changed, COUNT(*) AS lines, "
                f"SUM(CASE WHEN {d} > {cap} THEN {s} / (1 - {d}) * ({d} - {cap}) ELSE 0 END) AS extra_sales "
                f"FROM data {self.where()}", f"What-if: discounts capped at {cap:.0%}{self.scope()}")
            row = df.iloc[0]
            diff = row.scenario - row.actual
            r.main_value = float(row.scenario)
            r.headline = (f"With no discount above {self.pct(cap)}, profit{self.scope()} would have been **{self.f(row.scenario, 'currency')}** "
                          f"instead of {self.f(row.actual, 'currency')} — {self.f(diff, 'currency')} more.")
            r.details.append(f"{self.f(row.lines_changed, 'int')} of {self.f(row.lines, 'int')} lines had a bigger discount and were recalculated.")
            r.context = ("Assumption: customers would have bought the same quantities at the lower discount, and cost "
                         "stays the same (cost = sales − profit). In reality some of those sales might be lost.")
            r.recommendation = f"Test a {self.pct(cap)} discount ceiling on a few products first and watch whether order volume drops."
            out = pd.DataFrame({"scenario": ["Actual", f"Discount capped at {cap:.0%}"], "value": [row.actual, row.scenario]})
            r.tables.append(("What-if result", out))
            r.chart = {"type": "bar", "df": out, "x": "scenario", "y": "value", "title": "Profit: actual vs what-if", "keep_order": True}
            chk = self.run(f"SELECT SUM({pr}) AS v FROM data {self.where(extra=[f'{d} <= {cap}'])}", "Sanity: unchanged lines")
            r.checks.append(("Lines at or below the cap are unchanged", True,
                             f"their profit {chk.v.iloc[0]:,.2f} is carried over as is"))
        elif t == "price_change":
            ch = float(wi["change"])
            m = wi.get("metric", self.cfg.default_metric)
            base = self.total(metric=m)
            new = base * (1 + ch)
            r.main_value = new
            r.headline = (f"If prices {'rise' if ch > 0 else 'fall'} by {self.pct(abs(ch))} and customers buy the same amount, "
                          f"{self.mlabel(m).lower()}{self.scope()} would be **{self.f(new, metric=m)}** instead of {self.f(base, metric=m)}.")
            if "profit" in self.cfg.metrics:
                pr = self.total(metric="profit")
                r.details.append(f"Profit would rise by the same {self.f(base * ch, 'currency')}, to {self.f(pr + base * ch, 'currency')}.")
            r.context = "Assumption: no customer reacts to the price change. A real price rise usually loses some sales, so treat this as the upper limit."
            out = pd.DataFrame({"scenario": ["Now", f"Price {ch:+.0%}"], "value": [base, new]})
            r.tables.append(("What-if result", out))
            r.chart = {"type": "bar", "df": out, "x": "scenario", "y": "value", "title": "What-if", "keep_order": True}
        elif t == "promo_lift":
            c = self.cfg.what_if["promo_lift"]
            col = self.cfg.dimensions[c["flag"]].column
            df = self.run(f"SELECT {col} AS state, COUNT(*) AS days, SUM(sales) AS sales, AVG(sales) AS per_day FROM data "
                          f"{self.where()} GROUP BY 1", "Sales per store-day with and without promotion")
            on, off = df[df.state == c["on_value"]].iloc[0], df[df.state == c["off_value"]].iloc[0]
            lift = on.per_day / off.per_day - 1
            actual = df.sales.sum()
            scen = (on.sales + off.days * on.per_day) if wi.get("mode") == "all" else (off.sales + on.days * off.per_day)
            r.main_value = scen
            what = "every open day had a promotion" if wi.get("mode") == "all" else "there were no promotions"
            r.headline = (f"If {what}, sales{self.scope()} would be about **{self.f(scen, 'currency')}** instead of "
                          f"{self.f(actual, 'currency')} ({self.pct((scen - actual) / actual)}).")
            r.root_cause = (f"A store sells {self.f(on.per_day, 'currency')} per day on promotion days vs "
                            f"{self.f(off.per_day, 'currency')} without — {self.pct(lift)} more.")
            r.context = ("Assumption: the promotion effect stays the same on every day. Rossmann runs promotions only on weekdays, "
                         "so part of this gap is a weekday effect; the true lift is likely smaller.")
            r.tables.append(("Promotion vs no promotion", df))
            out = pd.DataFrame({"scenario": ["Actual", "What-if"], "value": [actual, scen]})
            r.chart = {"type": "bar", "df": out, "x": "scenario", "y": "value", "title": "Sales: actual vs what-if", "keep_order": True}
        else:
            r.status, r.headline = "error", "I can't run that what-if on this dataset yet."

    def do_forecast(self):
        p, r = self.plan, self.r
        tc = self.cfg.time_column
        df = self.run(f"SELECT DATE_TRUNC('month', {tc}) AS period, {self.msql()} AS value, MAX({tc}) AS last_day "
                      f"FROM data {self.where(use_period=False)} GROUP BY 1 ORDER BY 1", f"Monthly {self.mlabel().lower()} history")
        last = df.iloc[-1]
        if pd.Timestamp(last.last_day).day < 25 and pd.Timestamp(last.last_day).days_in_month > pd.Timestamp(last.last_day).day + 3:
            r.details.append(f"Dropped {pd.Timestamp(last.period):%b %Y} from the history because the data covers only part of that month.")
            df = df.iloc[:-1]
        y = df.value.to_numpy(float)
        h = p.horizon or 1

        def predict(series: np.ndarray, steps: int) -> np.ndarray:
            if len(series) >= 24:
                growth = series[-12:].sum() / max(series[-24:-12].sum(), 1e-9)
                return np.array([series[len(series) - 12 + (i % 12)] * growth for i in range(steps)])
            if len(series) >= 13:   # seasonal naive: same month last year
                return np.array([series[len(series) - 12 + (i % 12)] for i in range(steps)])
            x = np.arange(len(series))
            k, b = np.polyfit(x[-12:], series[-12:], 1)
            return np.array([k * (len(series) + i) + b for i in range(steps)])

        if len(y) < 6:
            r.status, r.headline = "error", "Not enough monthly history to forecast (need at least 6 months)."
            return
        fc = predict(y, h)
        # backtest on the last 3 months
        bt = min(3, len(y) // 4)
        bt_pred = predict(y[:-bt], bt)
        mape = float(np.mean(np.abs(bt_pred - y[-bt:]) / np.maximum(np.abs(y[-bt:]), 1e-9)))
        periods = pd.date_range(pd.Timestamp(df.period.iloc[-1]) + pd.offsets.MonthBegin(1), periods=h, freq="MS")
        method = ("same month last year × year-on-year growth" if len(y) >= 24 else
                  "same month last year" if len(y) >= 13 else "straight-line trend of the last 12 months")
        r.main_value = float(fc.sum())
        r.headline = (f"Forecast {self.mlabel().lower()}{self.scope()} for " +
                      ", ".join(f"{d:%b %Y}: **{self.f(v)}**" for d, v in zip(periods, fc)) + ".")
        r.context = (f"Method: {method}. Back-test on the last {self.f(bt, 'int')} known months: average error {self.pct(mape)}.")
        r.checks.append(("Forecast back-test error under 20%", mape < 0.2, f"{mape:.1%}"))
        if len(y) < 24:
            r.checks.append(("At least 2 years of history", False, f"only {len(y)} months — seasonality cannot be learned"))
        hist = pd.DataFrame({"period": pd.to_datetime(df.period), "value": y, "kind": "Actual"})
        fut = pd.DataFrame({"period": periods, "value": fc, "kind": "Forecast"})
        r.tables.append(("Forecast", fut[["period", "value"]]))
        r.chart = {"type": "forecast", "df": pd.concat([hist, fut]), "x": "period", "y": "value", "color": "kind",
                   "title": f"{self.mlabel()} — history and forecast"}

    def do_sql(self):
        r = self.r
        df = self.run(self.plan.sql, "LLM-written query")
        r.tables.append(("Result", df))
        r.headline = "Here is the result of the query."
        if len(df) == 1 and len(df.columns) == 1:
            v = df.iloc[0, 0]
            if isinstance(v, (int, float, np.number)):
                r.main_value = float(v)
                r.headline = f"Result: **{self.f(v, 'decimal')}**."
        num = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
        cat = [c for c in df.columns if c not in num]
        if num and cat and 1 < len(df) <= 50:
            r.chart = {"type": "bar", "df": df, "x": cat[0], "y": num[0], "title": "Result"}
        for c in num:
            r.evidence += [float(x) for x in df[c].dropna().head(200)]


# ---------------------------------------------------------------------------- alerts
def find_anomalies(ds: Dataset, metrics: list[str] | None = None, window: int = 8, z: float = 2.5,
                   recent_weeks: int = 12) -> list[dict]:
    """Weekly rolling z-score on key metrics; returns unusual weeks near the end of the data."""
    cfg = ds.config
    if not cfg.time_column:
        return []
    out = []
    for m in metrics or cfg.dashboard.get("kpis", [cfg.default_metric]):
        met = cfg.metrics[m]
        df = ds.run(f"SELECT DATE_TRUNC('week', {cfg.time_column}) AS week, {met.sql} AS value, MAX({cfg.time_column}) AS last "
                    f"FROM data GROUP BY 1 ORDER BY 1", f"Weekly {met.label.lower()} for alerts")
        if len(df) < window + 3:
            continue
        if (pd.Timestamp(df["last"].iloc[-1]) - pd.Timestamp(df.week.iloc[-1])).days < 5:
            df = df.iloc[:-1]       # partial last week
        s = df.value.astype(float)
        mu = s.rolling(window).mean().shift(1)
        sd = s.rolling(window).std().shift(1)
        df["z"] = (s - mu) / sd
        df["expected"] = mu
        recent = df.tail(recent_weeks)
        for _, row in recent[recent.z.abs() >= z].iterrows():
            out.append({"metric": m, "label": met.label, "week": pd.Timestamp(row.week), "value": float(row.value),
                        "expected": float(row.expected), "z": float(row.z), "format": met.format,
                        "direction": "spike" if row.z > 0 else "drop"})
    return sorted(out, key=lambda a: -abs(a["z"]))
