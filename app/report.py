"""Module 8 — Downloadable PDF report: dashboard KPIs, alerts, and the answers the user saved."""
from __future__ import annotations

import io
import re
from datetime import datetime

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from reportlab.lib import colors  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet  # noqa: E402
from reportlab.lib.units import cm  # noqa: E402
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle  # noqa: E402

from .fmt import fmt_num  # noqa: E402

FONT_OK = "₹"  # base14 fonts cannot draw ₹; we replace it with "Rs " in the PDF


def _t(s: str) -> str:
    s = (s or "").replace("₹", "Rs ").replace("€", "EUR ").replace("−", "-")
    s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
    return s.replace("&", "&amp;").replace("<b>", "\x00").replace("</b>", "\x01").replace("<", "&lt;") \
        .replace("\x00", "<b>").replace("\x01", "</b>")


def _chart_png(chart: dict) -> bytes | None:
    try:
        df = chart["df"]
        fig, ax = plt.subplots(figsize=(7, 2.8), dpi=150)
        if chart["type"] in ("line", "forecast"):
            if chart.get("color"):
                for k, g in df.groupby(chart["color"]):
                    ax.plot(g[chart["x"]], g[chart["y"]], label=k)
                ax.legend(frameon=False, fontsize=7)
            else:
                ax.plot(df[chart["x"]].astype(str) if df[chart["x"]].dtype == object else df[chart["x"]], df[chart["y"]], color="#2563eb")
        elif chart["type"] == "grouped":
            import numpy as np
            x = np.arange(len(df))
            for i, (y, name) in enumerate(zip(chart["ys"], chart["names"])):
                ax.bar(x + i * 0.4, df[y], width=0.4, label=name)
            ax.set_xticks(x + 0.2, df[chart["x"]].astype(str), rotation=30, ha="right", fontsize=7)
            ax.legend(frameon=False, fontsize=7)
        else:
            d = df.head(15)
            ax.bar(d[chart["x"]].astype(str).str[:18], d[chart["y"]], color="#2563eb")
            plt.setp(ax.get_xticklabels(), rotation=30, ha="right", fontsize=7)
        ax.set_title(chart.get("title", "").replace("₹", "Rs "), fontsize=9)
        ax.tick_params(labelsize=7)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        fig.tight_layout()
        buf = io.BytesIO()
        fig.savefig(buf, format="png")
        plt.close(fig)
        return buf.getvalue()
    except Exception:  # noqa: BLE001
        return None


def build_pdf(title: str, cfg, kpis: list[dict], alerts: list[dict], answers: list[tuple[str, object]]) -> bytes:
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm, bottomMargin=1.8 * cm)
    ss = getSampleStyleSheet()
    body = ParagraphStyle("b", parent=ss["BodyText"], fontSize=10.5, leading=14)
    small = ParagraphStyle("s", parent=body, fontSize=8.5, textColor=colors.grey, leading=11)
    h2 = ParagraphStyle("h2", parent=ss["Heading2"], fontSize=13, spaceBefore=10)
    el = [Paragraph(_t(f"Insights report — {title}"), ss["Title"]),
          Paragraph(_t(f"Generated {datetime.now():%d %b %Y %H:%M} by AI Business Analytics Assistant. "
                       "Every number below was computed from the data; the queries are listed under each answer."), small),
          Spacer(1, 8), Paragraph("Key numbers", h2)]
    rows = [["Measure", "Value", "Previous", "Change"]]
    for k in kpis:
        ch = ""
        if k["prev"] and k["format"] == "percent":
            ch = f"{(k['value'] - k['prev']) * 100:+.1f} pts"
        elif k["prev"]:
            ch = f"{(k['value'] - k['prev']) / abs(k['prev']) * 100:+.1f}%"
        rows.append([f"{k['label']} ({k['period']})", _t(fmt_num(k["value"], k["format"], cfg.currency, cfg.number_style)),
                     _t(fmt_num(k["prev"], k["format"], cfg.currency, cfg.number_style)) if k["prev"] is not None else "", ch])
    t = Table(rows, hAlign="LEFT", colWidths=[7 * cm, 3.5 * cm, 3.5 * cm, 2.5 * cm])
    t.setStyle(TableStyle([("FONT", (0, 0), (-1, 0), "Helvetica-Bold"), ("FONTSIZE", (0, 0), (-1, -1), 9),
                           ("LINEBELOW", (0, 0), (-1, 0), 0.5, colors.grey), ("ALIGN", (1, 0), (-1, -1), "RIGHT")]))
    el.append(t)
    if alerts:
        el.append(Paragraph("Alerts", h2))
        for a in alerts[:6]:
            el.append(Paragraph(_t(f"• Unusual {a['direction']} in {a['label'].lower()} in the week of {a['week']:%d %b %Y}: "
                                   f"{fmt_num(a['value'], a['format'], cfg.currency)} vs about "
                                   f"{fmt_num(a['expected'], a['format'], cfg.currency)} normally."), body))
    if answers:
        el.append(Paragraph("Saved answers", h2))
    for q, r in answers:
        el.append(Paragraph(_t(f"<b>Q: {q}</b>"), body))
        for part, label in ((r.headline, None), (r.root_cause, "Why"), (r.context, "Context"),
                            (r.recommendation, "Recommendation")):
            if part:
                el.append(Paragraph(_t((f"<b>{label}:</b> " if label else "") + part), body))
        if r.chart:
            png = _chart_png(r.chart)
            if png:
                el.append(Image(io.BytesIO(png), width=16 * cm, height=6.4 * cm))
        el.append(Paragraph(_t(f"Verified: {r.numbers_traced}/{r.numbers_checked} numbers traced to computed results. "
                               f"Queries: " + " | ".join(sql for _, sql in r.queries[:3])[:600]), small))
        el.append(Spacer(1, 10))
    doc.build(el)
    return buf.getvalue()
