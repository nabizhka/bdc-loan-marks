"""H7: do non-traded funds mark the same borrower-quarter higher than listed funds?

sample()     accruing loans in the Phase 3 classes, mark in points of face, stress and wave flags
across()     rows on borrower-quarters held by a non-traded fund and a listed fund of another
             manager (a listed row is dropped if its manager runs a non-traded holder there)
within()     rows on manager-by-borrower-quarter cells with both fund types, both-type managers
design()     y, X (non-traded first), manager clusters, after absorbing the cell effects
Rules: docs/preregistration.md, the fund-type section.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import absorb, prereg

BQ = ["borrower_key", "period"]


def sample(q: pd.DataFrame) -> pd.DataFrame:
    d = q[q["lien_main"].isin(prereg.LIENS_IN) & q["principal"].gt(0)
          & ~q["non_accrual"].fillna(False).astype(bool) & q["mark"].notna()].copy()
    d["period"] = d["period"].astype(str)
    d["pts"] = 100 * d["mark"]
    d["nt"] = (~d["traded"].astype(bool)).astype(float)
    g = d.groupby(BQ)["pts"]
    n, tot = g.transform("size"), g.transform("sum")
    d["others_mean"] = np.where(n > 1, (tot - d["pts"]) / (n - 1).clip(lower=1), np.nan)
    d["stress"] = (d["others_mean"] < prereg.H7_STRESS).astype(float).where(n > 1)
    d["wave"] = (d["period"] >= prereg.H7_WAVE_FROM).astype(float)
    return d.reset_index(drop=True)


def across(d: pd.DataFrame) -> pd.DataFrame:
    nt_mgr = d[d["nt"] == 1].groupby(BQ)["manager"].agg(set).rename("nt_mgrs").reset_index()
    x = d.merge(nt_mgr, on=BQ, how="inner")
    keep = (x["nt"] == 1) | ~np.array([m in s for m, s in zip(x["manager"], x["nt_mgrs"],
                                                               strict=True)])
    x = x[keep]
    has = x.groupby(BQ)["nt"].agg(["min", "max"])
    ok = has[(has["min"] == 0) & (has["max"] == 1)].index
    x = x.set_index(BQ).loc[ok].reset_index().drop(columns="nt_mgrs")
    x["cell"] = x["borrower_key"].astype(str) + "|" + x["period"]
    return x


def within(d: pd.DataFrame) -> pd.DataFrame:
    both = d.groupby("manager")["nt"].nunique()
    x = d[d["manager"].isin(both[both == 2].index)].copy()
    x["cell"] = x["manager"].astype(str) + "|" + x["borrower_key"].astype(str) + "|" + x["period"]
    has = x.groupby("cell")["nt"].agg(["min", "max"])
    return x[x["cell"].isin(has[(has["min"] == 0) & (has["max"] == 1)].index)]


def single_tranche(x: pd.DataFrame) -> pd.DataFrame:
    g = x.groupby("cell")
    ok = (g["tranches"].transform("max") == 1) & (g["lien_main"].transform("nunique") == 1)
    x = x[ok]
    has = x.groupby("cell")["nt"].agg(["min", "max"])
    return x[x["cell"].isin(has[(has["min"] == 0) & (has["max"] == 1)].index)]


def design(x: pd.DataFrame, y: str = "pts", flag: str | None = None) -> dict:
    """X = [nt] or [nt, nt*flag, flag]; the flag main effect drops if it is constant in cells."""
    x = x.dropna(subset=[y] + ([flag] if flag else []))
    cols = [x["nt"]]
    if flag:
        cols += [x["nt"] * x[flag], x[flag]]
    X = np.column_stack(cols)
    Z = absorb.demean(np.column_stack([x[y].to_numpy(float), X]), x["cell"].to_numpy())
    X = Z[:, 1:]
    keep = [k for k in range(X.shape[1]) if np.abs(X[:, k]).max() > 1e-9]
    return {"y": Z[:, 0], "X": X[:, keep], "groups": x["manager"].to_numpy(),
            "df_absorbed": absorb.n_effects(x["cell"].to_numpy()), "n": len(x),
            "cells": int(x["cell"].nunique()), "managers": int(x["manager"].nunique()),
            "funds": int(x["ticker"].nunique()), "raw_gap": float(
                x.loc[x["nt"] == 1, y].mean() - x.loc[x["nt"] == 0, y].mean()), "x": x}
