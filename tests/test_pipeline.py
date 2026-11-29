"""Run with:  pytest -q"""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import llm  # noqa: E402
from app.answer import generate_answer  # noqa: E402
from app.config import auto_config, get_config, list_configs  # noqa: E402
from app.loaders import WORKING, clean_uploaded  # noqa: E402
from app.planner import LLMPlanner, RulePlanner, normalise  # noqa: E402
from app.sql_runner import Dataset, UnsafeSQL, check_sql  # noqa: E402
from app.verify import trace_numbers  # noqa: E402

needs_data = pytest.mark.skipif(not (WORKING / "superstore.parquet").exists(),
                                reason="run scripts/prepare_data.py first")


@pytest.fixture(scope="module")
def ss():
    return Dataset.open(get_config("superstore"))


# ---------------------------------------------------------------- loaders / config
@needs_data
def test_superstore_loader_rows_and_dates():
    df = pd.read_parquet(WORKING / "superstore.parquet")
    assert len(df) == 9994
    assert df.order_date.min() == pd.Timestamp("2014-01-03")
    assert df.order_date.max() == pd.Timestamp("2017-12-30")
    assert df.order_date.isna().sum() == 0


def test_all_configs_valid():
    for name in list_configs():
        cfg = get_config(name)
        assert cfg.default_metric in cfg.metrics


# ---------------------------------------------------------------- SQL safety
@pytest.mark.parametrize("bad", ["DROP TABLE data", "DELETE FROM data", "SELECT 1; DROP TABLE data",
                                 "SELECT * FROM read_csv('/etc/passwd')", "COPY data TO 'x.csv'",
                                 "ATTACH 'x.db'", "INSTALL httpfs", "PRAGMA version"])
def test_unsafe_sql_blocked(bad):
    with pytest.raises(UnsafeSQL):
        check_sql(bad)


@needs_data
def test_sandbox_blocks_files_even_without_checker(ss):
    with pytest.raises(Exception):
        ss.con.execute("SELECT * FROM read_csv('/etc/hostname')").fetchall()


@needs_data
def test_sql_matches_pandas(ss):
    got = ss.run("SELECT region, SUM(sales) AS s FROM data GROUP BY 1").set_index("region").s
    df = pd.read_parquet(WORKING / "superstore.parquet")
    exp = df.groupby("region").sales.sum()
    assert (got.sort_index() - exp.sort_index()).abs().max() < 1e-6


# ---------------------------------------------------------------- verification
def test_number_tracing():
    traced, untraced = trace_numbers("Sales were $733,215 (20.4% up), not $999,999.", [733215.2552, 0.2036])
    assert [n["text"] for n in untraced] == ["$999,999."] or len(untraced) == 1
    assert len(traced) == 2


def test_tracing_ignores_years_and_dates():
    _, untraced = trace_numbers("In April 2017 and on 3 Jan 2014, Q4 was best.", [])
    assert untraced == []


# ---------------------------------------------------------------- planner
def test_hinglish_normalise():
    q, lang = normalise("2017 mein sabse zyada munafa kis region ka hua?")
    assert "most" in q and "profit" in q and lang == "hinglish"


@needs_data
@pytest.mark.parametrize("q,intent", [
    ("What were total sales in 2017?", "metric"),
    ("Which region made the most profit in 2017?", "breakdown"),
    ("Why did profit fall in April 2017 compared with March 2017?", "explain_change"),
    ("What are our best products?", "clarify"),
    ("What is the customer satisfaction score?", "unavailable"),
    ("What would 2017 profit have been if no discount had been above 20%?", "what_if"),
    ("Forecast sales for the next 3 months", "forecast"),
])
def test_rule_planner_intents(ss, q, intent):
    assert RulePlanner(ss).plan(q).intent == intent


@needs_data
def test_followup_keeps_context(ss):
    rp = RulePlanner(ss)
    p1 = rp.plan("What was profit in 2016?")
    p2 = rp.plan("now only for Furniture", [p1])
    assert p2.metric == "profit" and p2.period.label == "2016" and p2.filters == {"category": ["Furniture"]}


@needs_data
def test_llm_planner_validates_and_falls_back(ss, monkeypatch):
    """A fake LLM that names a metric that doesn't exist must be rejected, then fall back to rules."""
    monkeypatch.setattr(llm, "generate", lambda *a, **k: '{"intent": "metric", "metric": "made_up_metric"}')
    p = LLMPlanner(ss, provider="gemini").plan("What were total sales in 2017?")
    assert p.planner == "rules" and p.metric == "sales"


@needs_data
def test_llm_planner_accepts_valid_json(ss, monkeypatch):
    monkeypatch.setattr(llm, "generate", lambda *a, **k: (
        '{"intent":"breakdown","metric":"profit","dimension":"region","top_n":1,'
        '"period":{"start":"2017-01-01","end":"2018-01-01","label":"2017"}}'))
    p = LLMPlanner(ss, provider="gemini").plan("anything")
    assert p.planner.startswith("llm") and p.dimension == "region"


@needs_data
def test_llm_explanation_with_invented_number_is_cleaned(ss, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "x")
    calls = iter(['{"intent":"metric","metric":"sales","period":{"start":"2017-01-01","end":"2018-01-01","label":"2017"}}',
                  "Sales in 2017 were $733,215. That is about 37% of all sales ever. Keep going!"])
    monkeypatch.setattr(llm, "generate", lambda *a, **k: next(calls))
    r = generate_answer(ss, "total sales 2017", provider="gemini")
    assert "37%" in r.untraced and "37%" not in (r.explanation or "")


# ---------------------------------------------------------------- end to end
@needs_data
def test_answer_q01(ss):
    r = generate_answer(ss, "What were total sales in 2017?")
    assert abs(r.main_value - 733215.2552) < 0.01
    assert r.numbers_traced == r.numbers_checked


def test_upload_messy_file():
    raw = pd.DataFrame({"Bill No": ["B1", "B2", "B3", None], "Date": ["13-01-2025", "02-02-2025", "15-02-2025", None],
                        "Kshetra": ["North", "South", "North", None], "Rakam": ["₹1,20,000", "₹45,500", "₹2,000", None]})
    df, log = clean_uploaded(raw, "shop")
    assert df["rakam"].sum() == 167500
    assert df["date"].iloc[0] == pd.Timestamp("2025-01-13")
    cfg = auto_config(df, "shop")
    ds = Dataset.open(cfg, frames={"uploaded": df})
    r = generate_answer(ds, "Which kshetra has the highest rakam?")
    assert r.main_label == "North" and r.main_value == 122000
