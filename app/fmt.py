"""Number formatting. Every number shown to the user goes through here, so the
number-tracing check knows exactly how values were rounded."""
from __future__ import annotations

import math


def indian_group(n: int) -> str:
    s = str(abs(int(n)))
    if len(s) <= 3:
        out = s
    else:
        head, tail = s[:-3], s[-3:]
        parts = []
        while len(head) > 2:
            parts.insert(0, head[-2:])
            head = head[:-2]
        if head:
            parts.insert(0, head)
        out = ",".join(parts) + "," + tail
    return ("-" if n < 0 else "") + out


def fmt_num(v, kind: str = "decimal", currency: str = "", style: str = "western") -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "n/a"
    v = float(v)
    if kind == "percent":
        return f"{v * 100:.1f}%"
    if kind == "int":
        return indian_group(round(v)) if style == "indian" else f"{round(v):,}"
    if kind == "currency":
        sign = "-" if v < 0 else ""
        a = abs(v)
        body = indian_group(round(a)) if style == "indian" else f"{a:,.0f}"
        if a < 100:
            body = f"{a:,.2f}"
        return f"{sign}{currency}{body}"
    if abs(v) >= 1000:
        return f"{v:,.0f}"
    return f"{v:,.2f}"


def fmt_pct_change(a: float, b: float) -> str:
    if not a:
        return "n/a"
    return f"{(b - a) / abs(a) * 100:+.1f}%"


def plural(w: str) -> str:
    if w.endswith("y") and not w.endswith(("ay", "ey", "oy")):
        return w[:-1] + "ies"
    return w if w.endswith("s") else w + "s"
