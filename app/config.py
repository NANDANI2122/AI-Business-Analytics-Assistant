"""Dataset config layer: one YAML file per dataset (tables, joins, metrics, dimensions).

get_config(name) reads and validates configs/<name>.yaml.
auto_config(df, name) proposes a config for an uploaded file (Module 2: data understanding).
"""
from __future__ import annotations

from pathlib import Path
from typing import Literal

import pandas as pd
import yaml
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"


class Metric(BaseModel):
    sql: str
    label: str
    format: Literal["currency", "int", "percent", "decimal"] = "decimal"
    additive: bool = True              # can parts be summed to the whole?
    higher_is_better: bool = True
    synonyms: list[str] = Field(default_factory=list)


class Dimension(BaseModel):
    column: str
    label: str
    synonyms: list[str] = Field(default_factory=list)


class Driver(BaseModel):
    column: str
    label: str
    bands: list[float]
    band_labels: list[str]


class ContextFlag(BaseModel):
    column: str
    value: str
    label: str


class DatasetConfig(BaseModel):
    name: str
    title: str
    description: str = ""
    currency: str = ""
    number_style: Literal["western", "indian"] = "western"
    tables: dict[str, str]               # table name -> parquet file in data/working
    view: str                            # SQL that builds the single analysis view `data`
    time_column: str
    default_metric: str
    metrics: dict[str, Metric]
    dimensions: dict[str, Dimension]
    drivers: dict[str, Driver] = Field(default_factory=dict)
    context_flags: dict[str, ContextFlag] = Field(default_factory=dict)
    what_if: dict[str, dict] = Field(default_factory=dict)
    unavailable: list[str] = Field(default_factory=list)
    dashboard: dict = Field(default_factory=dict)

    def schema_text(self) -> str:
        """Compact description of the view for LLM prompts."""
        lines = [f"Dataset: {self.title}. {self.description}",
                 f"Time column: {self.time_column}. Currency: {self.currency or 'none'}.",
                 "Metrics (use these exact SQL expressions):"]
        for k, m in self.metrics.items():
            lines.append(f"  - {k}: {m.label} = {m.sql}")
        lines.append("Dimensions (column names in view `data`):")
        for k, d in self.dimensions.items():
            lines.append(f"  - {k}: column `{d.column}` ({d.label})")
        if self.drivers:
            lines.append("Numeric drivers: " + ", ".join(f"{k} (`{d.column}`)" for k, d in self.drivers.items()))
        if self.unavailable:
            lines.append("NOT in this data: " + ", ".join(self.unavailable))
        return "\n".join(lines)


def list_configs() -> list[str]:
    return sorted(p.stem for p in CONFIGS.glob("*.yaml"))


def get_config(name: str) -> DatasetConfig:
    data = yaml.safe_load((CONFIGS / f"{name}.yaml").read_text())
    cfg = DatasetConfig(**data)
    for m in (cfg.default_metric, *cfg.dashboard.get("kpis", [])):
        if m not in cfg.metrics:
            raise ValueError(f"{name}.yaml: unknown metric '{m}'")
    return cfg


# ----------------------------------------------------------------------------
# Auto config for an uploaded file (heuristic column mapping; user can edit)
# ----------------------------------------------------------------------------
MONEY_WORDS = ("sales", "revenue", "amount", "price", "total", "profit", "value", "fee", "cost",
               "income", "bikri", "rakam", "kimat", "fees", "collection", "munafa", "labh", "kharcha", "vetan",
               "amt", "rs", "inr")
ID_WORDS = ("id", "invoice", "order", "bill", "receipt", "roll", "admission")


def auto_config(df: pd.DataFrame, name: str, title: str | None = None, currency: str = "₹") -> DatasetConfig:
    date_cols = [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])]
    num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    txt_cols = [c for c in df.columns if df[c].dtype == object or pd.api.types.is_string_dtype(df[c])]

    metrics: dict[str, Metric] = {}
    id_col = next((c for c in df.columns if any(w == c or c.endswith("_" + w) or c.startswith(w + "_")
                                               for w in ID_WORDS)), None)
    drivers: dict[str, Driver] = {}
    for c in num_cols:
        if c == id_col or c.endswith("_id") or c in ("id", "row_id"):
            continue
        is_money = any(w in c for w in MONEY_WORDS)
        lo, hi = df[c].min(), df[c].max()
        label = c.replace("_", " ").title()
        if not is_money and lo >= 0 and hi <= 1:     # a rate such as discount or tax %: average it, band it
            metrics[c] = Metric(sql=f"AVG({c})", label=f"Average {label.lower()}", format="percent",
                                additive=False, synonyms=[c.replace("_", " "), c])
            drivers[c] = Driver(column=c, label=label, bands=[0, 0.000001, 0.100001, 0.200001, 0.400001, 1.01],
                                band_labels=["0%", "1–10%", "11–20%", "21–40%", "Over 40%"])
            continue
        metrics[c] = Metric(sql=f"SUM({c})", label=label,
                            format="currency" if is_money else "decimal",
                            synonyms=[c.replace("_", " "), c])
    if id_col:
        metrics["count"] = Metric(sql=f"COUNT(DISTINCT {id_col})", label=f"Number of {id_col.replace('_', ' ')}s",
                                  format="int", additive=False, synonyms=["orders", "count", "how many", "number of"])
    else:
        metrics["count"] = Metric(sql="COUNT(*)", label="Number of rows", format="int",
                                  synonyms=["count", "how many", "number of", "rows"])
    money = [k for k, m in metrics.items() if m.format == "currency"]
    default_metric = money[0] if money else next(iter(metrics))

    dims = {}
    for c in txt_cols:
        nun = df[c].nunique()
        if 1 < nun <= max(60, int(len(df) * 0.2)) and c != id_col:
            dims[c] = Dimension(column=c, label=c.replace("_", " ").title(),
                                synonyms=[c.replace("_", " "), c, c.replace("_", " ") + "s"])
    kpis = [default_metric] + [k for k in metrics if k != default_metric][:3]
    return DatasetConfig(
        name=name, title=title or name, description="Uploaded file (columns mapped automatically).",
        currency=currency, number_style="indian" if currency == "₹" else "western",
        tables={"uploaded": "__dataframe__"}, view="SELECT * FROM uploaded",
        time_column=date_cols[0] if date_cols else "", default_metric=default_metric,
        metrics=metrics, dimensions=dims, drivers=drivers,
        dashboard={"kpis": kpis, "breakdowns": list(dims)[:2], "top": list(dims)[2] if len(dims) > 2 else (list(dims)[0] if dims else None)},
    )
