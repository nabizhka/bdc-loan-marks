"""Results register: selection, rounding, and the file it writes."""
from __future__ import annotations

import json
import math

import pandas as pd
import pytest

from src.mf772 import register as rg


@pytest.mark.parametrize(("v", "how", "out"), [
    (0.625, "pct0", "63"), (7.0404, "d1", "7.0"), (6.75, "d1", "6.8"), (-0.354, "d2",
                                                                         "\\ensuremath{-}0.35"),
    (-0.0001, "d2", "0.00"), (81058.0, "int", "81,058"), (0.2005, "p", "0.20"),
    (0.0431, "p", "0.043"), (3e-94, "p", "\\ensuremath{<}0.001"), (0.865, "s3", "0.865"),
    (26.34, "s3", "26.3"), (math.inf, "d2", "\\ensuremath{\\infty}"),
    (0.0005849766, "d5", "0.00058")])
def test_fmt(v: float, how: str, out: str) -> None:
    assert rg.fmt(v, how) == out


def test_fmt_rejects_nan() -> None:
    with pytest.raises(ValueError):
        rg.fmt(math.nan, "d2")


def _files(tmp_path):
    pd.DataFrame({"spec": ["base", "base", "alt"], "k": [1, 2, 1], "beta": [1.5, 1.2, 0.9],
                  "lo": [1.0, 0.8, 0.1], "hi": [2.0, 1.6, 1.7]}).to_csv(tmp_path / "t.csv",
                                                                       index=False)
    (tmp_path / "s.json").write_text(json.dumps({"a": {"b": [3.0, 4.25]}}))


def test_value_csv_json_and_aggregates(tmp_path) -> None:
    _files(tmp_path)
    assert rg.value(rg.Entry("X", "t.csv", "beta", {"spec": "base", "k": 2}), tmp_path) == 1.2
    assert rg.value(rg.Entry("X", "s.json", ("a", "b", 1)), tmp_path) == 4.25
    assert rg.value(rg.Entry("X", "t.csv", "beta", {"!spec": "alt"}, agg="min"), tmp_path) == 1.2
    assert rg.value(rg.Entry("X", "t.csv", "beta", {"spec": "base"}, agg="count"),
                    tmp_path) == 2


def test_value_needs_exactly_one_row(tmp_path) -> None:
    _files(tmp_path)
    for where in ({"spec": "base"}, {"spec": "none"}):
        with pytest.raises(ValueError, match="rows"):
            rg.value(rg.Entry("X", "t.csv", "beta", where), tmp_path)


def test_build_and_tex(tmp_path) -> None:
    _files(tmp_path)
    reg = rg.build(rg.ci("Slope", "t.csv", {"spec": "alt"}, "beta", "lo", "hi"), tmp_path)
    assert list(reg["macro"]) == ["Slope", "SlopeLo", "SlopeHi"]
    assert reg["file_sha256"].nunique() == 1
    tex = rg.tex(reg, "header")
    assert "\\newcommand{\\SlopeLo}{0.10}" in tex and tex.startswith("% header")


@pytest.mark.parametrize("names", [["Ok", "Ok"], ["Bad1"]])
def test_build_rejects_bad_names(tmp_path, names) -> None:
    _files(tmp_path)
    with pytest.raises(ValueError):
        rg.build([rg.Entry(n, "s.json", ("a", "b", 0)) for n in names], tmp_path)
