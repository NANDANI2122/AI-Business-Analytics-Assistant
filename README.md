# AI Business Analytics Assistant — working prototype

Upload your data, ask in plain English (or Hindi / Hinglish), and get the analysis an analyst would give you: the answer, the root cause, a chart, context, a recommendation, and **"Show how I calculated this"**.

**Core rule:** the LLM (when one is switched on) only *plans* the analysis and words the explanation. Every number comes from SQL that runs on the real data, and the verification step checks every number in the answer before the user sees it.

---

## 1. Setup (about 5 minutes)

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Put the raw datasets in `data/raw/` with the folder names from the dataset reference document:

```
data/raw/Superstore Dataset/Sample - Superstore.csv
data/raw/Online Retail II/online_retail_II.xlsx
data/raw/Brazilian E-Commerce Public Dataset by Olist/*.csv
data/raw/Rossmann Store Sales/train.csv, store.csv
```

Clean them into Parquet (Online Retail II takes about a minute because the Excel file is large):

```bash
python scripts/prepare_data.py              # all four
python scripts/prepare_data.py superstore   # just one
```

## 2. Run the app

```bash
streamlit run ui/streamlit_app.py
```

It works **offline with no API key** (rule-based planner). To use an LLM, pick it in the sidebar and paste a key, or set environment variables (see `.env.example`):

| Planner | What you need | Notes |
|---|---|---|
| Offline (default) | nothing | deterministic, 100% repeatable, English + basic Hinglish |
| Gemini | `GEMINI_API_KEY` (free tier) | good default for development |
| Groq | `GROQ_API_KEY` (free tier) | Llama 3.3 70B, very fast |
| OpenAI / Anthropic | API key | for the baseline comparison |
| Ollama | Ollama running locally, `ollama pull qwen2.5-coder:7b` | "low cost, data stays local" angle |

## 3. What the prototype does

| Feature (from the project overview) | Where |
|---|---|
| Chat with answer cards: answer → root cause → chart → context → recommendation → show-how | 💬 Ask tab |
| Auto dashboard right after loading data (no LLM, always correct) | 📈 Dashboard tab |
| Proactive alerts (unusual weekly spikes/drops) | top of the Dashboard |
| Forecasts and what-if ("What if no discount above 20%?", "What if we raise prices 5%?", "What if every day had a promotion?") | ask in chat |
| Downloadable PDF report of saved answers | 📄 Report tab |
| Upload your own CSV/Excel (₹ and lakh numbers, DD-MM dates, blank rows, Hinglish column names) + column mapping you can confirm | sidebar → "Upload my own file" |
| Questions in English, Hindi, Hinglish; follow-ups ("now only for 2016") | chat |
| Vague questions get a clarifying question + a best guess; questions the data can't answer are refused, not invented | chat |
| Cleaning log and data profile | 🧾 Data & cleaning tab |

Try these on Superstore:
- *Why did profit fall in April 2017 compared with March 2017?*
- *How do discounts affect profit? Why do some orders lose money?*
- *What would 2017 profit have been if no discount had been above 20%?*
- *2017 mein sabse zyada munafa kis region ka hua?*
- *What are our best products?* (→ asks which measure)

## 4. Architecture (maps to Modules 0–10)

```
Upload → Clean & profile → Dataset config → Question → Plan
       → Execute (SQL / functions) → Verify → Answer card
```

| File | Module | What it does |
|---|---|---|
| `app/loaders.py` | 1 Ingestion & cleaning | one loader per dataset, writes Parquet + a cleaning log (rows removed and why); generic cleaner for uploads |
| `app/config.py`, `configs/*.yaml` | 2 Data understanding | one YAML per dataset: tables, joins, metric definitions, dimensions, drivers; `auto_config()` proposes a mapping for uploads |
| `app/dashboard.py` | 2–3 Profiler, auto dashboard | fixed SQL from the config |
| `app/planner.py` | 4 Question understanding | Hindi/Hinglish normalisation, intent classification, periods ("last month" = end of the data), clarifying questions, follow-up memory; `RulePlanner` (offline) and `LLMPlanner` (JSON plan validated by Pydantic, falls back to rules) |
| `app/sql_runner.py` | 5 Execution (sandbox) | DuckDB in memory, file access switched off and config locked, SELECT-only checker, timeout, query log |
| `app/executor.py` | 5 + 7 | compiles the plan to SQL from the config; `explain_change` (root cause + one-level drill-down + context), `drivers`, `what_if`, `forecast` (with back-test), `find_anomalies` |
| `app/verify.py` | 6 Verification | **number tracing**: every number in the answer must match a computed value; untraced numbers are removed and counted |
| `app/answer.py` | pipeline | `generate_answer(question)` — used by both the app and the evaluation, so the evaluation measures what users see |
| `app/report.py` | 8 PDF report | ReportLab + matplotlib |
| `scripts/make_messy.py` | 9 Messy copies | real Superstore rows re-formatted as an Indian shop sheet (₹, lakh commas, DD-MM dates, Hinglish columns, blank rows) |
| `eval/` | 10 Evaluation | answer keys + harness |
| `ui/streamlit_app.py` | UI | Streamlit |

## 5. Evaluation (for the paper)

```bash
python eval/build_answer_keys.py          # expected answers, computed independently with plain pandas on the raw CSV
python eval/run_eval.py --runs 3          # offline planner
python eval/run_eval.py --provider gemini --runs 3
python eval/run_eval.py --provider ollama --model qwen2.5-coder:7b --runs 3
pytest -q                                 # 28 unit/integration tests
```

The harness reports accuracy (overall and by question type), hallucinated-number rate, repeatability across runs and time per question, and writes a CSV per run to `eval/results/`.

**Current result (offline planner, Superstore, 21 questions × 2 runs):** 100% accuracy, 0 untraced numbers out of 236, 100% repeatable.
⚠️ Read this honestly: the rule-based planner was built while looking at these 20 questions, so this is a *development* score, not a fair test. For the paper you need (a) a **held-out question set** written by someone who has not seen the planner rules, (b) the manual answer keys from Google Sheets / MySQL entered into `manual_value` in `eval/answer_keys/superstore.json`, and (c) the same questions run through plain ChatGPT and one existing tool as baselines.

## 6. Known limits / next steps

- Answer keys exist only for Superstore. Write 15–20 questions with answers for Online Retail II, Olist and Rossmann.
- The offline planner understands common phrasings; unusual wording needs the LLM planner. The LLM path is covered by tests with a mocked model but has not been run against a live API in this build — run `eval/run_eval.py --provider gemini` first thing once you have a key.
- Forecasting is deliberately simple (seasonal naive × growth, with a back-test). Prophet/LightGBM for Rossmann would be the upgrade.
- Root cause looks at one dimension plus one drill-down level; it scores groups by how much more of the change they explain than their size would suggest.
- The upload cleaner drops exact duplicate rows. On the messy Superstore copy this removes one genuine repeated order line (Row ID was the only difference) — a nice concrete example for the "messy data" section of the paper.
