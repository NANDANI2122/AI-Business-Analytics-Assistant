"""Module 1 — Ingestion and cleaning.

One loader per dataset. Each loader reads the raw files, applies the cleaning
rules from the dataset reference document, writes cleaned Parquet files to
data/working/, and returns a cleaning log (list of steps: what changed, how
many rows, and why). The log is saved to data/logs/<dataset>_cleaning.json and
is shown to the user under "Show how I calculated this".

Run all loaders once with:  python scripts/prepare_data.py
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
WORKING = ROOT / "data" / "working"
LOGS = ROOT / "data" / "logs"


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
class CleaningLog:
    def __init__(self, dataset: str):
        self.dataset = dataset
        self.steps: list[dict] = []

    def add(self, step: str, rows_before: int, rows_after: int, why: str):
        self.steps.append({
            "step": step,
            "rows_before": int(rows_before),
            "rows_after": int(rows_after),
            "rows_removed": int(rows_before - rows_after),
            "why": why,
        })

    def note(self, step: str, why: str, rows_affected: int | None = None):
        self.steps.append({"step": step, "rows_affected": rows_affected, "why": why})

    def save(self):
        LOGS.mkdir(parents=True, exist_ok=True)
        path = LOGS / f"{self.dataset}_cleaning.json"
        path.write_text(json.dumps(self.steps, indent=2))
        return path


def snake(name: str) -> str:
    name = re.sub(r"[^0-9a-zA-Z]+", "_", str(name)).strip("_")
    name = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name)
    return name.lower()


def _write(df: pd.DataFrame, name: str) -> Path:
    WORKING.mkdir(parents=True, exist_ok=True)
    path = WORKING / f"{name}.parquet"
    df.to_parquet(path, index=False)
    return path


def load_log(dataset: str) -> list[dict]:
    path = LOGS / f"{dataset}_cleaning.json"
    return json.loads(path.read_text()) if path.exists() else []


# ----------------------------------------------------------------------------
# Sample Superstore (clean baseline)
# ----------------------------------------------------------------------------
def load_superstore(raw_dir: Path = RAW) -> CleaningLog:
    log = CleaningLog("superstore")
    path = raw_dir / "Superstore Dataset" / "Sample - Superstore.csv"
    # The file is Windows-1252, not UTF-8 (product names contain characters like ®).
    df = pd.read_csv(path, encoding="cp1252", dtype={"Postal Code": str})
    n = len(df)
    log.note("Read CSV with cp1252 encoding", "File is not UTF-8; reading as UTF-8 fails", n)

    df.columns = [snake(c) for c in df.columns]
    log.note("Column names to snake_case", "e.g. 'Sub-Category' -> 'sub_category' so SQL is simple")

    for col in ("order_date", "ship_date"):
        df[col] = pd.to_datetime(df[col], format="%m/%d/%Y")
    log.note("Parse dates as US MM/DD/YYYY", "11/8/2016 is 8 November, not 11 August")

    for col in ("sales", "profit", "discount"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["quantity"] = pd.to_numeric(df["quantity"], errors="coerce").astype("Int64")

    before = len(df)
    df = df.dropna(subset=["order_date", "sales"])
    log.add("Drop rows with no date or sales", before, len(df), "Cannot be placed in time or totalled")

    before = len(df)
    df = df.drop_duplicates()
    log.add("Drop exact duplicate rows", before, len(df), "Same line counted twice")

    _write(df, "superstore")
    log.note("Wrote working/superstore.parquet", f"{len(df):,} order lines, "
             f"{df.order_date.min():%d %b %Y} to {df.order_date.max():%d %b %Y}")
    log.save()
    return log


# ----------------------------------------------------------------------------
# UCI Online Retail II (real, messy)
# ----------------------------------------------------------------------------
NON_PRODUCT_CODES = {
    "POST", "DOT", "M", "m", "C2", "D", "S", "B", "BANK CHARGES", "AMAZONFEE",
    "CRUK", "PADS", "ADJUST", "ADJUST2", "TEST001", "TEST002", "GIFT",
}


def _is_non_product(code: str) -> bool:
    code = str(code).strip()
    if code in NON_PRODUCT_CODES:
        return True
    # gift vouchers and other non-stock codes look like letters only
    return bool(re.fullmatch(r"(gift_\d+_\d+|[A-Z ]{4,})", code))


def load_online_retail(raw_dir: Path = RAW) -> CleaningLog:
    log = CleaningLog("online_retail")
    path = raw_dir / "Online Retail II" / "online_retail_II.xlsx"
    sheets = pd.read_excel(path, sheet_name=None, dtype={"Invoice": str, "StockCode": str})
    df = pd.concat(sheets.values(), ignore_index=True)
    log.note("Read both Excel sheets and stack them",
             f"Sheets: {', '.join(sheets)}; the data is split across two sheets", len(df))

    df = df.rename(columns={"Customer ID": "customer_id"})
    df.columns = [snake(c) for c in df.columns]

    before = len(df)
    df = df.drop_duplicates()
    log.add("Drop exact duplicate lines", before, len(df), "Same invoice line recorded twice")

    df["invoice"] = df["invoice"].astype(str).str.strip()
    df["stock_code"] = df["stock_code"].astype(str).str.strip()
    df["is_cancellation"] = df["invoice"].str.startswith("C")
    log.note("Flag cancellations", "Invoice starting with 'C' is a cancellation/return; kept as "
             "'returns', excluded from revenue", int(df["is_cancellation"].sum()))

    before = len(df)
    df = df[~df["stock_code"].map(_is_non_product)]
    log.add("Remove non-product codes", before, len(df),
            "POST (postage), M (manual), BANK CHARGES, AMAZONFEE, DOT etc. are not products")

    before = len(df)
    df = df[~df["invoice"].str.startswith("A")]  # 'A' invoices are bad-debt adjustments
    log.add("Remove bad-debt adjustments", before, len(df), "Invoices starting with 'A' adjust debt, not sales")

    before = len(df)
    df = df[df["price"] > 0]
    log.add("Remove zero or negative prices", before, len(df), "Free samples, write-offs and data errors")

    before = len(df)
    df = df[(df["quantity"] > 0) | df["is_cancellation"]]
    log.add("Remove negative quantities that are not cancellations", before, len(df),
            "Stock corrections (damaged, lost) — not customer sales")

    df["invoice_date"] = pd.to_datetime(df["invoice_date"])
    df["revenue"] = (df["quantity"] * df["price"]).round(2)
    log.note("Create revenue = quantity × price", "The file has no revenue column")

    missing_cust = int(df["customer_id"].isna().sum())
    df["customer_id"] = df["customer_id"].astype("Int64").astype(str).replace("<NA>", None)
    log.note("Keep rows with missing Customer ID", "They are real sales, so revenue includes them; "
             "customer counts ignore them", missing_cust)
    df["description"] = df["description"].fillna("(no description)").str.strip()

    _write(df, "online_retail")
    log.note("Wrote working/online_retail.parquet", f"{len(df):,} lines, "
             f"{df.invoice_date.min():%d %b %Y} to {df.invoice_date.max():%d %b %Y}")
    log.save()
    return log


# ----------------------------------------------------------------------------
# Olist Brazilian E-Commerce (9 linked files)
# ----------------------------------------------------------------------------
def load_olist(raw_dir: Path = RAW) -> CleaningLog:
    log = CleaningLog("olist")
    d = raw_dir / "Brazilian E-Commerce Public Dataset by Olist"
    orders = pd.read_csv(d / "olist_orders_dataset.csv")
    items = pd.read_csv(d / "olist_order_items_dataset.csv")
    products = pd.read_csv(d / "olist_products_dataset.csv")
    trans = pd.read_csv(d / "product_category_name_translation.csv")
    customers = pd.read_csv(d / "olist_customers_dataset.csv")
    sellers = pd.read_csv(d / "olist_sellers_dataset.csv")
    reviews = pd.read_csv(d / "olist_order_reviews_dataset.csv")
    payments = pd.read_csv(d / "olist_order_payments_dataset.csv")
    log.note("Read 8 of 9 CSV files", "Geolocation file (1M rows) is not needed for business questions")

    for c in ["order_purchase_timestamp", "order_approved_at", "order_delivered_carrier_date",
              "order_delivered_customer_date", "order_estimated_delivery_date"]:
        orders[c] = pd.to_datetime(orders[c], errors="coerce")

    before = len(orders)
    orders = orders[orders["order_status"] == "delivered"]
    log.add("Keep delivered orders only", before, len(orders),
            "Cancelled, unavailable and in-transit orders are not completed sales")
    before = len(orders)
    orders = orders.dropna(subset=["order_delivered_customer_date"])
    log.add("Drop delivered orders with no delivery date", before, len(orders),
            "Delivery time cannot be computed")
    orders["delivery_days"] = (orders["order_delivered_customer_date"]
                               - orders["order_purchase_timestamp"]).dt.total_seconds() / 86400
    orders["late"] = orders["order_delivered_customer_date"].dt.normalize() > orders["order_estimated_delivery_date"]
    log.note("Create delivery_days and late flag", "Needed for 'why are reviews low' questions")

    # one review per order: keep the latest
    before = len(reviews)
    reviews["review_answer_timestamp"] = pd.to_datetime(reviews["review_answer_timestamp"])
    reviews = reviews.sort_values("review_answer_timestamp").drop_duplicates("order_id", keep="last")
    log.add("Keep one review per order (latest)", before, len(reviews),
            "Some orders have several reviews; averaging would double-count them")

    products = products.merge(trans, on="product_category_name", how="left")
    products["category"] = products["product_category_name_english"].fillna(
        products["product_category_name"]).fillna("unknown")
    log.note("Translate categories to English", "Using product_category_name_translation.csv")

    pay = payments.groupby("order_id").agg(payment_value=("payment_value", "sum"),
                                           payment_type=("payment_type", "first"),
                                           installments=("payment_installments", "max")).reset_index()
    log.note("Collapse payments to one row per order", "An order can have several payment rows")

    out = {
        "olist_orders": orders,
        "olist_items": items,
        "olist_products": products[["product_id", "category", "product_weight_g"]],
        "olist_customers": customers,
        "olist_sellers": sellers,
        "olist_reviews": reviews[["order_id", "review_score", "review_comment_message"]],
        "olist_payments": pay,
    }
    for name, frame in out.items():
        _write(frame, name)
    log.note("Wrote 7 Parquet tables", "Joined at query time through the dataset config (olist.yaml)")
    log.save()
    return log


# ----------------------------------------------------------------------------
# Rossmann Store Sales (known drivers: promotions, holidays)
# ----------------------------------------------------------------------------
def load_rossmann(raw_dir: Path = RAW) -> CleaningLog:
    log = CleaningLog("rossmann")
    d = raw_dir / "Rossmann Store Sales"
    train = pd.read_csv(d / "train.csv", dtype={"StateHoliday": str})
    store = pd.read_csv(d / "store.csv")
    log.note("Read train.csv and store.csv", "StateHoliday read as text: it mixes 0 and '0'", len(train))

    train.columns = [snake(c) for c in train.columns]
    store.columns = [snake(c) for c in store.columns]
    train["date"] = pd.to_datetime(train["date"])

    before = len(train)
    train = train[train["open"] == 1]
    log.add("Remove closed store-days", before, len(train),
            "Closed days have zero sales and would drag averages down")
    before = len(train)
    train = train[train["sales"] > 0]
    log.add("Remove open days with zero sales", before, len(train), "Likely data errors (open but no sales)")

    hol = {"0": "None", "a": "Public holiday", "b": "Easter", "c": "Christmas"}
    train["state_holiday"] = train["state_holiday"].astype(str).map(hol).fillna("None")
    train["promo"] = train["promo"].map({1: "Promo", 0: "No promo"})
    train["school_holiday"] = train["school_holiday"].astype(int).map({1: "School holiday", 0: "No school holiday"})
    train["day_name"] = train["date"].dt.day_name()
    log.note("Decode codes into words", "state_holiday a/b/c, promo 0/1 -> readable labels")

    store["store_type"] = "Type " + store["store_type"].str.upper()
    store["assortment"] = store["assortment"].map({"a": "Basic", "b": "Extra", "c": "Extended"})
    _write(train.drop(columns=["open"]), "rossmann_sales")
    _write(store, "rossmann_stores")
    log.note("Wrote working/rossmann_sales.parquet and rossmann_stores.parquet",
             f"{len(train):,} open store-days, {train.date.min():%d %b %Y} to {train.date.max():%d %b %Y}")
    log.save()
    return log


LOADERS = {
    "superstore": load_superstore,
    "online_retail": load_online_retail,
    "olist": load_olist,
    "rossmann": load_rossmann,
}


# ----------------------------------------------------------------------------
# Generic upload (any CSV / Excel a small business brings)
# ----------------------------------------------------------------------------
INDIAN_NUM = re.compile(r"^\s*-?\s*(Rs\.?|INR|[₹$£€])?\s*-?[\d,]+(\.\d+)?\s*$")


def clean_uploaded(df: pd.DataFrame, name: str) -> tuple[pd.DataFrame, CleaningLog]:
    """Best-effort cleaning for an unknown file: names, blanks, ₹/lakh numbers, DD-MM dates."""
    log = CleaningLog(name)
    log.note("Read uploaded file", "", len(df))

    before = len(df)
    df = df.dropna(how="all").dropna(axis=1, how="all")
    log.add("Drop fully blank rows/columns", before, len(df), "Blank rows are common in Excel exports")

    df.columns = [snake(c) or f"col_{i}" for i, c in enumerate(df.columns)]
    for col in df.columns:
        s = df[col]
        if s.dtype == object or pd.api.types.is_string_dtype(s):
            sample = s.dropna().astype(str).head(200)
            if len(sample) and sample.map(lambda v: bool(INDIAN_NUM.match(v))).mean() > 0.9:
                df[col] = pd.to_numeric(s.astype(str).str.replace(r"Rs\.?|INR|[₹$£€,\s]", "", regex=True),
                                        errors="coerce")
                log.note(f"Convert '{col}' to number", "Removed currency symbols and lakh/thousand commas")
                continue
            if sample.str.match(r"^\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}").mean() > 0.9:
                dayfirst = sample.str.match(r"^(1[3-9]|2\d|3[01])[-/.]").any() or not \
                    sample.str.match(r"^\d{1,2}[-/.](1[3-9]|2\d|3[01])[-/.]").any()
                df[col] = pd.to_datetime(s, dayfirst=bool(dayfirst), errors="coerce")
                log.note(f"Parse '{col}' as date", "Day-first (DD-MM-YYYY)" if dayfirst else "Month-first")
    before = len(df)
    df = df.drop_duplicates()
    log.add("Drop exact duplicates", before, len(df), "Same row entered twice")
    return df, log
