"""Module 3 — Auto dashboard (fixed SQL from the config; no LLM, instant, always correct)
and Module 2 profiler."""
from __future__ import annotations

import pandas as pd

from .sql_runner import Dataset


def kpis(ds: Dataset) -> list[dict]:
    """Each KPI for the latest complete year in the data vs the year before (or overall if no time column)."""
    cfg = ds.config
    keys = cfg.dashboard.get("kpis", [cfg.default_metric])
    out = []
    tr = ds.time_range()
    if tr:
        tc = cfg.time_column
        last_year = tr[1].year if (tr[1].month == 12 and tr[1].day >= 28) else tr[1].year - 1
        prev = last_year - 1
        sel = ", ".join(f"{cfg.metrics[k].sql} FILTER (WHERE YEAR({tc}) = {last_year}) AS \"{k}_cur\", "
                        f"{cfg.metrics[k].sql} FILTER (WHERE YEAR({tc}) = {prev}) AS \"{k}_prev\"" for k in keys)
        # FILTER cannot wrap an expression that already contains FILTER; fall back per metric
        try:
            row = ds.run(f"SELECT {sel} FROM data", "Dashboard KPIs").iloc[0]
            vals = {k: (row[f"{k}_cur"], row[f"{k}_prev"]) for k in keys}
        except Exception:  # noqa: BLE001
            vals = {}
            for k in keys:
                c = ds.run(f"SELECT {cfg.metrics[k].sql} AS v FROM data WHERE YEAR({tc}) = {last_year}", f"KPI {k}").v.iloc[0]
                p = ds.run(f"SELECT {cfg.metrics[k].sql} AS v FROM data WHERE YEAR({tc}) = {prev}", f"KPI {k}").v.iloc[0]
                vals[k] = (c, p)
        for k in keys:
            c, p = vals[k]
            out.append({"key": k, "label": cfg.metrics[k].label, "value": c, "prev": p, "format": cfg.metrics[k].format,
                        "period": str(last_year), "prev_period": str(prev),
                        "higher_is_better": cfg.metrics[k].higher_is_better})
    else:
        for k in keys:
            v = ds.run(f"SELECT {cfg.metrics[k].sql} AS v FROM data", f"KPI {k}").v.iloc[0]
            out.append({"key": k, "label": cfg.metrics[k].label, "value": v, "prev": None,
                        "format": cfg.metrics[k].format, "period": "all", "prev_period": None, "higher_is_better": True})
    return out


def monthly_trend(ds: Dataset, metric: str | None = None) -> pd.DataFrame | None:
    cfg = ds.config
    if not cfg.time_column:
        return None
    m = metric or cfg.default_metric
    return ds.run(f"SELECT DATE_TRUNC('month', {cfg.time_column}) AS month, {cfg.metrics[m].sql} AS value "
                  f"FROM data GROUP BY 1 ORDER BY 1", "Dashboard monthly trend")


def breakdown(ds: Dataset, dim: str, metric: str | None = None, limit: int = 12) -> pd.DataFrame:
    cfg = ds.config
    m = metric or cfg.default_metric
    col = cfg.dimensions[dim].column
    return ds.run(f"SELECT CAST({col} AS VARCHAR) AS member, {cfg.metrics[m].sql} AS value FROM data "
                  f"GROUP BY 1 ORDER BY value DESC NULLS LAST LIMIT {limit}", f"Dashboard {dim}")


def profile(ds: Dataset) -> pd.DataFrame:
    """Profiler: type, nulls, distinct values, range and samples for every column of the analysis view."""
    rows = []
    n = ds.con.execute("SELECT COUNT(*) FROM data").fetchone()[0]
    for col, typ in ds.columns():
        r = ds.con.execute(f'SELECT COUNT("{col}"), COUNT(DISTINCT "{col}"), MIN("{col}"), MAX("{col}") FROM data').fetchone()
        samples = [str(x[0])[:30] for x in ds.con.execute(f'SELECT DISTINCT "{col}" FROM data WHERE "{col}" IS NOT NULL LIMIT 4').fetchall()]
        flag = []
        if n and (n - r[0]) / n > 0.05:
            flag.append(f"{(n - r[0]) / n:.0%} missing")
        if "DOUBLE" in typ or "INT" in typ or "DECIMAL" in typ:
            if r[2] is not None and float(r[2]) < 0:
                flag.append("has negative values")
        rows.append({"column": col, "type": typ, "non_null": r[0], "missing_%": round(100 * (n - r[0]) / n, 1) if n else 0,
                     "distinct": r[1], "min": str(r[2])[:19], "max": str(r[3])[:19], "samples": ", ".join(samples),
                     "notes": "; ".join(flag)})
    return pd.DataFrame(rows)
