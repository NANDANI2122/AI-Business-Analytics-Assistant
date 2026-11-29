"""Module 9 — Messy copies derived from the real data (not synthetic).

Creates data/messy/superstore_messy.xlsx: the real Superstore rows, but formatted
the way an Indian small business often keeps its sheet:
  * Hinglish column names (Bikri, Munafa, Kshetra, ...)
  * DD-MM-YYYY dates stored as text
  * amounts as text with ₹ and lakh-style commas (1,20,000.50)
  * blank rows every ~200 rows and an empty column
Upload it in the app ("Upload my own file") to test the clean-vs-messy gap.
Publish this script, not the file, if a dataset licence does not allow sharing.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def lakh(x: float) -> str:
    s = f"{abs(x):.2f}"
    whole, dec = s.split(".")
    if len(whole) > 3:
        head, tail = whole[:-3], whole[-3:]
        parts = []
        while len(head) > 2:
            parts.insert(0, head[-2:])
            head = head[:-2]
        parts.insert(0, head) if head else None
        whole = ",".join(parts) + "," + tail
    return ("-" if x < 0 else "") + "₹" + whole + "." + dec


df = pd.read_parquet(ROOT / "data" / "working" / "superstore.parquet")
m = pd.DataFrame({
    "Bill No": df.order_id,
    "Tareekh": df.order_date.dt.strftime("%d-%m-%Y"),
    "Kshetra": df.region,
    "Shreni": df.category,
    "Up Shreni": df.sub_category,
    "Grahak Prakar": df.segment,
    "Saman": df.product_name,
    "Matra": df.quantity,
    "Chhoot": df.discount,
    "Bikri": df.sales.map(lakh),
    "Munafa": df.profit.map(lakh),
    "Remarks": "",
})
blank = pd.DataFrame([[np.nan] * len(m.columns)], columns=m.columns)
chunks = [pd.concat([m.iloc[i:i + 200], blank]) for i in range(0, len(m), 200)]
out = pd.concat(chunks, ignore_index=True)
(ROOT / "data" / "messy").mkdir(parents=True, exist_ok=True)
path = ROOT / "data" / "messy" / "superstore_messy.xlsx"
out.to_excel(path, index=False)
print(f"wrote {path.relative_to(ROOT)} ({len(out):,} rows incl. blanks)")
