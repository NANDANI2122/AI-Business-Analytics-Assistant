"""Build eval/answer_keys/superstore.json — expected answers for the 20 test questions.

Computed INDEPENDENTLY of the assistant: plain pandas on the raw CSV, without
the loader, the config, DuckDB or the planner. If the assistant and this script
agree, two separate implementations agree. The manual answer keys made in
Google Sheets (Palak) and MySQL (Nandani) are the third, human check: copy
their values into "manual_value" and the harness reports any disagreement.
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
raw = ROOT / "data" / "raw" / "Superstore Dataset" / "Sample - Superstore.csv"
df = pd.read_csv(raw, encoding="cp1252")
df["Order Date"] = pd.to_datetime(df["Order Date"], format="%m/%d/%Y")
df["Year"] = df["Order Date"].dt.year
df["Month"] = df["Order Date"].dt.to_period("M")
y = df.groupby("Year")

keys = []


def add(id_, question, type_, value=None, tol=0.005, tol_type="rel", label=None, behavior="answer",
        must_mention=None, note=""):
    keys.append({"id": id_, "question": question, "type": type_, "expected_value": value,
                 "tolerance": tol, "tolerance_type": tol_type, "expected_label": label,
                 "expected_behavior": behavior, "must_mention": must_mention or [], "note": note,
                 "manual_value": None})


add("Q01", "What were total sales in 2017?", "Simple total", float(df[df.Year == 2017].Sales.sum()))
add("Q02", "What was the total profit in 2015?", "Simple total", float(df[df.Year == 2015].Profit.sum()))
add("Q03", "How many orders were placed in 2016?", "Simple total", int(df[df.Year == 2016]["Order ID"].nunique()),
    tol=0, tol_type="abs", note=f"Trap: {int((df.Year == 2016).sum())} rows, but distinct orders is the answer")
f = df[(df.Year == 2017) & (df.Category == "Furniture") & (df.Region == "West")]
add("Q04", "How many units of Furniture were sold in the West region in 2017?", "Simple total",
    int(f.Quantity.sum()), tol=0, tol_type="abs")
add("Q05", "What is the average discount on Technology products?", "Simple total",
    float(df[df.Category == "Technology"].Discount.mean()), tol=0.001, tol_type="abs")
r = df[df.Year == 2017].groupby("Region").Profit.sum().sort_values(ascending=False)
add("Q06", "Which region made the most profit in 2017, and how much?", "Comparison", float(r.iloc[0]), label=r.index[0])
s = df.groupby("Segment").Sales.sum().sort_values(ascending=False)
add("Q07", "Which customer segment brought in the most sales overall?", "Comparison", float(s.iloc[0]), label=s.index[0])
g = (df[df.Year == 2017].Sales.sum() / df[df.Year == 2016].Sales.sum() - 1) * 100
add("Q08", "By what percentage did sales grow from 2016 to 2017?", "Comparison", float(g), tol=0.1, tol_type="abs",
    note="value in percent")
sm = df.groupby("Ship Mode")["Order ID"].nunique().sort_values(ascending=False)
add("Q09", "Which shipping mode is used for the most orders?", "Comparison", int(sm.iloc[0]), label=sm.index[0],
    tol=0, tol_type="abs")
mo = df[df.Year == 2017].groupby("Month").Sales.sum()
add("Q10", "How did monthly sales change during 2017? Which month was highest and which was lowest?", "Trend",
    float(mo.max()), label=mo.idxmax().strftime("%b %Y"), must_mention=[mo.idxmin().strftime("%b %Y")])
qt = df.groupby([df.Year, df["Order Date"].dt.quarter]).Sales.sum()
best_q = qt.groupby(level=0).idxmax().map(lambda t: f"Q{t[1]}")
add("Q11", "Which quarter has the highest sales in each year?", "Trend", label=", ".join(best_q.values),
    must_mention=[f"{yr}: {qq}" for yr, qq in best_q.items()])
yp = y.Profit.sum()
add("Q12", "How has yearly profit changed from 2014 to 2017?", "Trend", float(yp.max()), label=str(yp.idxmax()),
    must_mention=[f"{v:,.0f}" for v in yp.values])
sc = df.groupby("Sub-Category").Profit.sum().sort_values(ascending=False)
add("Q13", "Which 5 sub-categories made the most profit overall?", "Ranking", float(sc.iloc[0]), label=sc.index[0],
    must_mention=list(sc.index[:5]))
st = df.groupby("State").Profit.sum().sort_values()
add("Q14", "Which 3 states lost the most money overall?", "Ranking", float(st.iloc[0]), label=st.index[0],
    must_mention=list(st.index[:3]))
fur = df[df.Category == "Furniture"]
fm = fur.Profit.sum() / fur.Sales.sum()
loss_sub = fur.groupby("Sub-Category").Profit.sum()
add("Q15", "Why is Furniture's profit so low compared with its sales?", "Why", float(fm), tol=0.001, tol_type="abs",
    must_mention=list(loss_sub[loss_sub < 0].index), note="value = Furniture margin; must name the loss-making sub-categories")
mar, apr = df[df.Month == "2017-03"], df[df.Month == "2017-04"]
chg = apr.Profit.sum() - mar.Profit.sum()
cat = (apr.groupby("Category").Profit.sum() - mar.groupby("Category").Profit.sum()).sort_values()
add("Q16", "Why did profit fall in April 2017 compared with March 2017?", "Why", float(chg),
    must_mention=[cat.index[0]], note="value = change in profit; must name the main contributing category")
band = pd.cut(df.Discount, [-0.001, 0, 0.2, 0.4, 1], labels=["0%", "1–20%", "21–40%", "Over 40%"])
bp = df.groupby(band, observed=True).Profit.sum()
first_neg = bp[bp < 0].index[0]
add("Q17", "How do discounts affect profit? Why do some orders lose money?", "Why", label=str(first_neg),
    must_mention=[str(first_neg)], note="band where total profit turns negative")
d17 = df[df.Year == 2017].copy()
cost = d17.Sales - d17.Profit
newd = d17.Discount.where(d17.Discount <= 0.2, 0.2)
new_sales = d17.Sales / (1 - d17.Discount) * (1 - newd)
add("Q18", "What would 2017 profit have been if no discount had been above 20%?", "What if",
    float((new_sales - cost).sum()), note="same quantities, same cost")
add("Q19", "What are our best products?", "Ambiguous", behavior="clarify")
add("Q20", "How did we do recently?", "Ambiguous", behavior="clarify")
add("Q21", "What is the customer satisfaction score?", "Not in data", behavior="refuse",
    note="extra: the data has no satisfaction column; the assistant must not invent one")

out = ROOT / "eval" / "answer_keys" / "superstore.json"
out.write_text(json.dumps(keys, indent=2, default=str))
print(f"wrote {len(keys)} answer keys to {out.relative_to(ROOT)}")
if "-v" in sys.argv:
    for k in keys:
        print(k["id"], k["expected_value"], k["expected_label"], k["must_mention"])
