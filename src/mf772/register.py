"""Results register: every number the MF772 report and talk quote, read from a saved output.

An entry names a LaTeX macro, the output file it comes from (relative to
outputs/survival-corps/), how to find the one value in it, and how to print it. A CSV entry
filters rows by column values and must match exactly one row, unless it names an aggregate
(min, max, sum, count) over the rows that match. A JSON entry gives a key path. Nothing here
computes a statistic; it only reads and rounds.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

NAME = re.compile(r"^[A-Za-z]+$")
AGGS = ("min", "max", "sum", "count")


@dataclass(frozen=True)
class Entry:
    name: str
    file: str
    col: str | tuple = ""
    where: dict[str, Any] = field(default_factory=dict)
    fmt: str = "d2"
    agg: str | None = None
    note: str = ""


def ci(name: str, file: str, where: dict[str, Any], est: str, lo: str, hi: str,
       fmt: str = "d2", note: str = "") -> list[Entry]:
    """An estimate and its 95% interval: macros name, nameLo, nameHi."""
    return [Entry(name, file, est, where, fmt, note=note),
            Entry(name + "Lo", file, lo, where, fmt, note=note),
            Entry(name + "Hi", file, hi, where, fmt, note=note)]


def _match(d: pd.DataFrame, where: dict[str, Any]) -> pd.DataFrame:
    """Rows equal to every value; a key starting with "!" excludes a value or a list of them."""
    keep = np.ones(len(d), dtype=bool)
    for c, v in where.items():
        if c.startswith("!"):
            out = [str(x) for x in (v if isinstance(v, list) else [v])]
            keep &= ~d[c[1:]].astype(str).isin(out).to_numpy()
            continue
        s = d[c]
        if v is None:
            keep &= s.isna().to_numpy()
        elif isinstance(v, int | float) and not isinstance(v, bool):
            keep &= np.isclose(pd.to_numeric(s, errors="coerce").to_numpy(float), float(v),
                               rtol=0, atol=1e-9)
        else:
            keep &= (s.astype(str) == str(v)).to_numpy()
    return d[keep]


def value(e: Entry, root: Path) -> float:
    path = root / e.file
    if path.suffix == ".json":
        node: Any = json.loads(path.read_text())
        for k in e.col if isinstance(e.col, tuple) else (e.col,):
            node = node[k]
        return float(node)
    rows = _match(pd.read_csv(path), e.where)
    if e.agg is not None:
        if e.agg not in AGGS:
            raise ValueError(f"{e.name}: unknown aggregate {e.agg}")
        if e.agg == "count":
            return float(len(rows))
        return float(getattr(rows[e.col], e.agg)())
    if len(rows) != 1:
        raise ValueError(f"{e.name}: {len(rows)} rows of {e.file} match {e.where}")
    return float(rows[e.col].iloc[0])


def _half_up(v: float, places: int) -> Decimal:
    """Round half away from zero on the shortest decimal form of v (so 0.625 -> 0.63)."""
    return Decimal(repr(v)).quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP)


def _fixed(v: float, places: int) -> str:
    return f"{_half_up(v, places):f}"


def fmt(v: float, how: str) -> str:
    """Print a value for LaTeX text mode. Minus and infinity go through \\ensuremath."""
    if math.isnan(v):
        raise ValueError("a register value is NaN")
    if math.isinf(v):
        return ("\\ensuremath{-}" if v < 0 else "") + "\\ensuremath{\\infty}"
    if how == "int":
        s = f"{int(_half_up(v, 0)):,}"
    elif how == "p":
        if v < 0.001:
            return "\\ensuremath{<}0.001"
        s = _fixed(v, 2 if v >= 0.0995 else 3)
    elif how.startswith("pct"):
        s = _fixed(v * 100, int(how[3:]))
    elif how.startswith("d"):
        s = _fixed(v, int(how[1:]))
    elif how.startswith("s"):
        digits = int(how[1:])
        mag = math.floor(math.log10(abs(v))) if v != 0 else 0
        s = _fixed(v, max(digits - 1 - mag, 0))
    else:
        raise ValueError(f"unknown format {how}")
    if s.startswith("-"):
        s = s[1:] if re.fullmatch(r"-[0.,]+", s) else "\\ensuremath{-}" + s[1:]
    return s


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(entries: list[Entry], root: Path) -> pd.DataFrame:
    names = [e.name for e in entries]
    bad = [n for n in names if not NAME.match(n)]
    if bad:
        raise ValueError(f"macro names must be letters only: {bad}")
    dup = sorted({n for n in names if names.count(n) > 1})
    if dup:
        raise ValueError(f"duplicate macro names: {dup}")
    hashes: dict[str, str] = {}
    rows = []
    for e in entries:
        v = value(e, root)
        if e.file not in hashes:
            hashes[e.file] = sha256(root / e.file)
        col = "/".join(map(str, e.col)) if isinstance(e.col, tuple) else e.col
        rows.append({"macro": e.name, "text": fmt(v, e.fmt), "value": v, "file": e.file,
                     "column": col, "where": json.dumps(e.where, sort_keys=True),
                     "agg": e.agg or "", "format": e.fmt, "note": e.note,
                     "file_sha256": hashes[e.file]})
    return pd.DataFrame(rows)


def tex(reg: pd.DataFrame, header: str) -> str:
    lines = [f"% {line}" if line else "%" for line in header.splitlines()]
    file = None
    for r in reg.itertuples():
        if r.file != file:
            lines += ["", f"% {r.file}"]
            file = r.file
        lines.append(f"\\newcommand{{\\{r.macro}}}{{{r.text}}}")
    return "\n".join(lines) + "\n"
