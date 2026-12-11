"""Build the MF772 project database: nine panels from pinned, hash-checked snapshots (2026-11-20).

    python scripts/build_mf772_db.py [--tag 2026-11-20] [--only loan_quarter,...]

Inputs are pinned in src/mf772db/io.py. Panels go to data/panels/mf772/ (gitignored: they are
built from licensed data). Committed alongside, in outputs/survival-corps/db/:
  coverage_<tag>.csv      rows, entities, date span and fill rate of every column, per panel
  build_<tag>.json        every input file with its sha256, every panel with rows and sha256
The data dictionary is written by scripts/write_mf772_dictionary.py from the same panels.
Nothing is imputed silently: filled values carry a flag column (ttm_filled_flag, link_extended).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import pandas as pd

ANALYSIS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ANALYSIS))
from src import manifest  # noqa: E402
from src.mf772db import banks, bonds, extras, funds, loans, market, models  # noqa: E402
from src.mf772db.io import OUTPUTS, PANELS, SNAP, SOURCES, Reader  # noqa: E402

KEYS = {"loan_position": ["accession", "identifier"],
        "loan_quarter": ["ticker", "borrower_key", "period"],
        "fund_quarter": ["ticker", "date"], "fund_week": ["ticker", "week"],
        "fund_daily": ["ticker", "date"], "fund_note_week": ["cusip", "week", "source"],
        "bond_week": ["cusip", "week"], "issuer_month": ["permno", "month_end"],
        "bank_week": ["permno", "week"], "market_daily": ["date"]}
ENTITY = {"loan_position": "ticker", "loan_quarter": "borrower_key", "fund_quarter": "ticker",
          "fund_week": "ticker", "fund_daily": "ticker", "fund_note_week": "cusip",
          "bond_week": "cusip", "issuer_month": "permno", "bank_week": "permno",
          "market_daily": None}
TIME = {"loan_position": "period", "loan_quarter": "period", "fund_quarter": "date",
        "fund_week": "week", "fund_daily": "date", "fund_note_week": "week", "bond_week": "week",
        "issuer_month": "month_end", "bank_week": "week", "market_daily": "date"}


def fund_cds(r: Reader) -> pd.DataFrame:
    v3 = r.load("bbg_cds_v3")
    v3 = v3[v3["security"].isin(["ARCC US Equity", "OBDC US Equity"])]
    v3 = v3.assign(ticker=v3["security"].str.split().str[0])
    v5 = r.load("bbg_cds_funds").assign(ticker=lambda x: x["label"].str.split().str[1])
    both = pd.concat([v3, v5], ignore_index=True)[["ticker", "date", "value"]]
    return both.drop_duplicates(["ticker", "date"], keep="last")


def build(r: Reader, only: set[str] | None) -> dict[str, pd.DataFrame]:
    want = (lambda name: only is None or name in only)  # noqa: E731
    out: dict[str, pd.DataFrame] = {}
    text_path = SNAP / SOURCES["schedule_text"]
    text = r.load("schedule_text") if text_path.exists() else None
    pos = loans.positions(r.load("positions"), text, r.load("context_axes"))
    quarters, dropped = loans.borrower_quarters(pos)
    print(f"loan_quarter: {dropped} borrower-quarters with mark > 1.5 left out", flush=True)
    out["loan_position"], out["loan_quarter"] = pos, quarters
    gsw = r.load("gsw")
    if want("fund_daily") or want("fund_week") or want("fund_quarter"):
        day = funds.daily(r.load("crsp_bdc"), r.load("bbg_prices"))
        week = funds.weekly(day, r.load("bbg_iv"), r.load("bbg_iv_deep"),
                            r.load("bbg_fund_weekly"), fund_cds(r))
        out["fund_daily"], out["fund_week"] = day, week
        facts = pd.concat([r.load("fundamentals"), r.optional("sec_extra")], ignore_index=True)
        out["fund_quarter"] = funds.quarterly(r.load("nav"), facts, day, week,
                                              quarters, r.optional("bbg_v7_fund_quarterly"))
        out["fund_quarter"] = funds.filing_dates(
            out["fund_quarter"], pos[["ticker", "period", "form", "filed"]].drop_duplicates())
    link = r.load("bond_link")
    if want("bond_week") or want("fund_note_week") or want("issuer_month"):
        trace = r.trace()
        dtrace, dterms = r.defaulters()
        out["bond_week"] = bonds.bond_week(trace, r.bond_terms(), link, r.load("bbg_ratings_sp"),
                                           gsw, dtrace, dterms, r.optional("bbg_v7_ratings_fix"),
                                           r.optional("bbg_v7_bench_2026"))
        weekly_notes = [r.load("bbg_notes_weekly_v5"), r.load("bbg_notes_weekly_v6")]
        retry = r.load("bbg_notes_retry")
        for v in ("v8", "v9"):  # v9 re-asks the notes v8's List lost, in v8's layout
            got, got_terms = r.optional(f"bbg_{v}_notes"), r.optional(f"bbg_{v}_terms")
            if got is not None and got_terms is not None:  # labels carry the Bloomberg ID
                cusip = got_terms.dropna(subset=["security"]).set_index("security")["ID_CUSIP"]
                got = got[got["sheet"] == "Notes_Weekly"].copy()
                got["label"] = got["label"].str.split().str[0] + " " + got["security"].map(cusip)
                weekly_notes.append(got.dropna(subset=["label"]))
            if got_terms is not None:  # name, coupon and maturity for the spread
                retry = pd.concat([retry, got_terms.rename(columns={"ID_CUSIP": "CUSIP"})],
                                  ignore_index=True)
        nt, nt_terms = r.optional("bbg_v9_nt_weekly"), r.optional("bbg_v9_nt_terms")
        ow, ot = r.optional("bbg_v10_ocic_weekly"), r.optional("bbg_v10_ocic_terms")
        if ow is not None and ot is not None:  # v10 re-asks 4 OCIC notes by /cusip/ and /isin/
            ow = ow.sort_values("security").drop_duplicates(["label", "date", "field"])
            ot = ot[~ot["NAME"].fillna("#").str.startswith("#")].drop_duplicates("CUSIP")
            nt = ow if nt is None else pd.concat([nt, ow], ignore_index=True)
            nt_terms = ot if nt_terms is None else pd.concat([nt_terms, ot], ignore_index=True)
        if nt is not None and nt_terms is not None:  # non-traded funds' notes, labels "fund CUSIP"
            weekly_notes.append(nt)
            retry = pd.concat([retry, nt_terms], ignore_index=True)
        notes, wrong = bonds.fund_note_week(trace, link, r.load("crsp_bdc"), weekly_notes,
                                            r.load("bbg_note_terms"), retry, gsw)
        print(f"fund_note_week: dropped Bloomberg CUSIPs that resolve to another issuer: {wrong}")
        out["fund_note_week"] = notes
        bw = out["bond_week"]
        permnos = {s: set(bw.loc[bw["sample"] == s, "permno"].dropna().astype(int))
                   for s in ("benchmark", "defaulter")}
        out["issuer_month"] = bonds.issuer_month(r.load("firm_month"), r.load("delists"),
                                                 permnos["benchmark"],
                                                 set(link["permno"].dropna().astype(int)),
                                                 permnos["benchmark"] | permnos["defaulter"])
    if want("bank_week"):
        ids, crsp_banks = r.load("bank_ids"), r.load("crsp_banks")
        fix = r.load("bbg_banks_fix")
        v7 = r.optional("bbg_v7_banks")
        if v7 is not None:
            fix = pd.concat([fix, v7], ignore_index=True)
        txcp = r.optional("bbg_v10_txcp")  # TCBI under its Texas Stock Exchange ticker
        if txcp is not None:
            txcp = txcp.drop_duplicates(["date", "field"])  # the typed block repeats it
            fix = pd.concat([fix, txcp], ignore_index=True)
        bday = banks.daily(crsp_banks, r.load("bbg_prices"), fix, ids)
        out["bank_week"] = banks.weekly(bday, r.load("bbg_cds_v3"), r.load("bbg_cds_v4"), ids,
                                        r.load("y9c"), r.load("y9c_split"), r.load("bank_link"),
                                        crsp_banks)
    if want("market_daily"):
        out["market_daily"] = market.daily(r.load("fred"), gsw, r.load("bbg_market"),
                                           r.load("bbg_rates"), r.load("crsp_loan_etf"),
                                           r.load("ff"))
    if {"fund_week", "fund_note_week", "market_daily"} <= out.keys():
        out["fund_week"], out["_model_checks"] = models.add(
            out["fund_week"], out["fund_daily"], out["fund_quarter"], out["fund_note_week"],
            out["market_daily"])
    v9 = {n: r.optional(f"bbg_v9_{n}") for n in ("fund_ratings", "dividends",
                                                  "fund_quarterly2", "fund_short", "bank_cds",
                                                  "credit_market")}
    v10 = {n: r.optional(f"bbg_v10_{n}") for n in ("ratings_retry", "fund_cds", "fund_income",
                                                    "index")}
    if v10["ratings_retry"] is not None:  # v9 first: a retry note only fills an empty grade
        v9["fund_ratings"] = pd.concat([v9["fund_ratings"], v10["ratings_retry"]],
                                       ignore_index=True)
    if "fund_quarter" in out:  # v9 joins come after the models, so model inputs are unchanged
        out["fund_quarter"] = extras.fund_quarter(out["fund_quarter"], v9["fund_ratings"],
                                                  v9["dividends"], v9["fund_quarterly2"])
        out["fund_quarter"] = extras.income_fill(out["fund_quarter"], v10["fund_income"])
    if "fund_week" in out:
        out["fund_week"] = extras.fund_cds(extras.fund_week(out["fund_week"], v9["fund_short"]),
                                           v10["fund_cds"])
    if "market_daily" in out:
        out["market_daily"] = extras.cliffwater(
            extras.market_daily(out["market_daily"], v9["credit_market"]), v10["index"])
    if "bank_week" in out:
        out["bank_week"] = extras.bank_week(out["bank_week"], v9["bank_cds"], r.load("bank_ids"))
    return {k: v for k, v in out.items() if want(k) or k == "_model_checks"}


def coverage(name: str, frame: pd.DataFrame) -> list[dict]:
    t = pd.to_datetime(frame[TIME[name]])
    ent = frame[ENTITY[name]].nunique() if ENTITY[name] else 1
    return [{"panel": name, "column": c, "dtype": str(frame[c].dtype), "rows": len(frame),
             "entities": ent, "start": t.min().date(), "end": t.max().date(),
             "fill_rate": round(float(frame[c].notna().mean()), 4)} for c in frame.columns]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default=dt.date.today().isoformat())
    parser.add_argument("--only", default=None)
    args = parser.parse_args()
    only = set(args.only.split(",")) if args.only else None
    PANELS.mkdir(parents=True, exist_ok=True)
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    reader = Reader()
    panels = build(reader, only)
    checks = panels.pop("_model_checks", None)
    report, rows = {"tag": args.tag, "inputs": reader.read, "panels": {}}, []
    for name, frame in panels.items():
        dup = int(frame.duplicated(KEYS[name]).sum())
        if dup:
            raise RuntimeError(f"{name}: {dup} duplicate keys on {KEYS[name]}")
        path = PANELS / f"{name}.parquet"
        frame.reset_index(drop=True).to_parquet(path, index=False)
        report["panels"][name] = {"rows": len(frame), "columns": len(frame.columns),
                                  "keys": KEYS[name], "sha256": manifest.sha256_of(path)}
        rows += coverage(name, frame)
        print(f"  {name}: {len(frame):,} rows x {len(frame.columns)} columns", flush=True)
    if only is None:
        pd.DataFrame(rows).to_csv(OUTPUTS / f"coverage_{args.tag}.csv", index=False)
        if checks is not None:
            checks.to_csv(OUTPUTS / f"model_checks_{args.tag}.csv", index=False)
            print(checks.round(3).to_string(index=False), flush=True)
        (OUTPUTS / f"build_{args.tag}.json").write_text(json.dumps(report, indent=1, default=str))


if __name__ == "__main__":
    main()
