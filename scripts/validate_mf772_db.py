"""Validation gate for the MF772 database (2026-11-20). Exit code 1 on any failure.

    python scripts/validate_mf772_db.py --tag 2026-11-20 [--rebuild]

1. Provenance: every input in build_<tag>.json still hashes to what the build recorded, and
   every manifested input still matches its manifest row.
2. Reproducibility (--rebuild): a fresh build gives byte-identical panels.
3. Structure: keys unique; flags consistent (a filled value always has its flag; observed
   maturity is never overwritten).
4. Known answers, each from an earlier, independent output:
   - 203,761 funded loan-quarters (proposal v2.1, Data section) before subtotal and joint-venture
     rows come out; 470 first non-accruals (480 in the proposal, which counted 10 such rows)
   - Prospect's First Brands marks: about 94% at 2025-06-30, about 36% at 2025-09-30
   - ARCC fair value total at 2026-09-30: $34.52bn (pivot-datasets note, XBRL vs inline check)
   - 7,755 benchmark bonds (proposal v2.1); GE S&P rating AA+ at 2015-06-30 (v6 test sheet)
   - market cap units continuous across the CRSP/Bloomberg splice (within 6% day to day)
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

ANALYSIS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ANALYSIS))
from src import manifest  # noqa: E402
from src.mf772db.io import ANALYSIS as ROOT  # noqa: E402
from src.mf772db.io import OUTPUTS, PANELS, Reader  # noqa: E402

FAILS: list[str] = []


def check(ok: bool, what: str) -> None:
    print(("PASS " if ok else "FAIL ") + what)
    if not ok:
        FAILS.append(what)


def panel(name: str, columns: list[str] | None = None) -> pd.DataFrame:
    return pd.read_parquet(PANELS / f"{name}.parquet", columns=columns)


def provenance(report: dict) -> None:
    hashes = Reader().hashes
    for name, item in report["inputs"].items():
        path = ROOT.parent / item["file"]
        now = manifest.sha256_of(path)
        check(now == item["sha256"], f"input {name} unchanged since build")
        if item["manifested"] == "True":
            check(hashes.get(str(path.resolve())) == now, f"input {name} matches manifest")


def reproducible(report: dict, tag: str) -> None:
    subprocess.run([sys.executable, str(ANALYSIS / "scripts" / "build_mf772_db.py"),
                    "--tag", f"{tag}-rebuild"], check=True, capture_output=True)
    again = json.loads((OUTPUTS / f"build_{tag}-rebuild.json").read_text())
    for name, item in report["panels"].items():
        check(again["panels"][name]["sha256"] == item["sha256"], f"{name} rebuilds identically")
    for leftover in OUTPUTS.glob(f"*_{tag}-rebuild.*"):
        leftover.unlink()


def structure(report: dict) -> None:
    for name, item in report["panels"].items():
        frame = panel(name, item["keys"])
        check(not frame.duplicated().any(), f"{name} keys unique on {item['keys']}")
        check(manifest.sha256_of(PANELS / f"{name}.parquet") == item["sha256"],
              f"{name} file matches build record")
    pos = panel("loan_position", ["ttm_years", "ttm_years_filled", "ttm_filled_flag",
                                  "maturity_source", "maturity_date"])
    check(bool((pos.loc[pos["ttm_filled_flag"], "ttm_years"].isna()).all()),
          "filled maturity only where none was observed")
    obs = pos["ttm_years"].between(-5, 30) & pos["ttm_years_filled"].notna()
    check(bool((pos.loc[obs, "ttm_years"] == pos.loc[obs, "ttm_years_filled"]).all()),
          "observed maturity never overwritten")
    check(set(pos["maturity_source"].unique()) <= {"xbrl", "schedule", "position name", "none"},
          "maturity_source values")


# KFIT's whole schedule, before any filter, sums to about 1.2x its balance-sheet total assets in
# every quarter since 2024, with no venture tags: the gap is in the filing, not in our rows
RATIO_EXCEPTIONS = {"KFIT": 1.20}


def assets_ratio(pos: pd.DataFrame) -> None:
    """Summed funded value can't exceed total assets: a guard against subtotal and joint-venture
    rows (src/mf772db/rollup.py)."""
    fq = panel("fund_quarter", ["ticker", "date", "assets"])
    fq["period"] = fq["date"].astype(str).str[:10]
    fv = pos[pos["funded"]].assign(period=lambda d: d["period"].astype(str).str[:10])
    ratio = (fv.groupby(["ticker", "period"])["fair_value"].sum()
             / fq.set_index(["ticker", "period"])["assets"]).dropna()
    limit = ratio.index.get_level_values(0).map(lambda t: RATIO_EXCEPTIONS.get(t, 1.10))
    over = ratio[ratio.to_numpy() > limit.to_numpy()]
    check(over.empty, f"funded value / total assets <= 1.10 in every fund-quarter (KFIT "
          f"<= 1.20; worst other {ratio.drop(list(RATIO_EXCEPTIONS), level=0).max():.2f})"
          + ("" if over.empty else f"; over: {over.round(2).to_dict()}"))


def model_columns(tag: str) -> None:
    """Model stand-ins (src/mf772db/models.py) sit in their own columns and are scored."""
    fw = panel("fund_week", ["ticker", "cds5y_bp", "iv3m_100", "iv3m_100_model",
                             "cds5y_equity_model_bp", "cds5y_note_model_bp"])
    fw_src = panel("fund_week", ["ticker", "cds5y_bp", "cds5y_source"])
    traded = set(fw_src.loc[fw_src["cds5y_source"] == "v10", "ticker"]) | {"ARCC", "OBDC"}
    check(set(fw.loc[fw["cds5y_bp"].notna(), "ticker"]) <= traded,
          f"observed CDS only where Bloomberg has a CDS ticker ({', '.join(sorted(traded))})")
    check(fw_src.loc[fw_src["cds5y_source"] == "v3/v5", "ticker"].isin(["ARCC", "OBDC"]).all(),
          "the models' CDS (v3/v5) is ARCC and OBDC only")
    check(fw.loc[fw["ticker"] == "KBDC", "iv3m_100"].isna().all()
          and fw.loc[fw["ticker"] == "KBDC", "iv3m_100_model"].notna().any(),
          "KBDC: no observed implied vol, model vol filled")
    scores = pd.read_csv(OUTPUTS / f"model_checks_{tag}.csv")
    iv = scores[scores["model"].str.startswith("iv3m_100_model (har")].iloc[0]
    check(iv["rmse_log"] < iv["rmse_log_rv3m"],
          f"IV model beats realized vol out of sample ({iv['rmse_log']:.3f} vs "
          f"{iv['rmse_log_rv3m']:.3f} log points, leave one fund out)")
    cg = scores[scores["model"].str.startswith("cds5y_equity") & scores["test"].str.startswith(
        "test")].iloc[0]
    check(cg["obs"] > 0, f"CreditGrades scored out of sample: {int(cg['obs'])} weeks, RMSE "
          f"{cg['rmse_bp']:.1f}bp, correlation {cg['corr']:.2f}")


def known_answers() -> None:
    pos = panel("loan_position", ["ticker", "period", "fair_value", "principal", "cost", "funded",
                                  "unit_slip", "rollup", "borrower_key", "mark"])
    base = (pos["principal"] > 0) & (pos["cost"] >= 0.5 * pos["principal"])
    rolled = base & pos["rollup"].ne("")
    check(int(base.sum()) == 203_761
          and int((base & ~pos["funded"]).sum()) == int((base & (pos["unit_slip"] | rolled)).sum()),
          f"funded loan-quarters {int(base.sum())} == 203,761 as published, before the unit-slip "
          f"rows and {int(rolled.sum())} subtotal/joint-venture rows; "
          f"{int(pos['funded'].sum())} after")
    assets_ratio(pos)
    arcc = pos[(pos["ticker"] == "ARCC") & (pos["period"] == "2026-09-30")]["fair_value"].sum()
    check(abs(arcc / 34.52e9 - 1) < 0.005, f"ARCC 2026-09-30 fair value ${arcc / 1e9:.2f}bn")
    lq = panel("loan_quarter")
    # 480 in the proposal; 10 of those were joint-venture or subtotal rows (2026-11-20)
    check(int(lq["first_na"].sum()) == 470, f"first non-accruals {int(lq['first_na'].sum())}"
          " == 470")
    # published figure: median tranche mark (principal > 0); the borrower-level mark in
    # loan_quarter weights by principal, so it is lower once the second lien is written off
    fb = pos[(pos["ticker"] == "PSEC") & pos["borrower_key"].str.startswith("firstbrands")
             & (pos["principal"] > 0)]
    marks = fb.groupby("period")["mark"].median()
    check(abs(marks.get("2025-06-30", 0) - 0.94) < 0.02 and abs(marks.get("2025-09-30", 0)
                                                               - 0.36) < 0.02,
          f"First Brands median tranche marks {marks.get('2025-06-30', 0):.2f} then "
          f"{marks.get('2025-09-30', 0):.2f}")
    bw = panel("bond_week", ["cusip", "week", "issuer_equity", "sp_grade", "sample"])
    bench = bw.loc[bw["sample"] == "benchmark", "cusip"].nunique()
    check(bench == 7_755, f"benchmark bonds {bench} == 7,755")
    check(not set(bw.loc[bw["sample"] == "defaulter", "cusip"]) & set(
        bw.loc[bw["sample"] == "benchmark", "cusip"]), "defaulter bonds are not benchmark bonds")
    ge = bw[(bw["issuer_equity"] == "GE US Equity") & (bw["week"].between("2015-07-03",
                                                                          "2015-12-25"))]
    check(set(ge["sp_grade"].dropna()) == {"AA+"}, f"GE grade H2 2015 {set(ge['sp_grade'])}")
    day = panel("fund_daily")
    day = day.sort_values(["ticker", "date"])
    step = day.groupby("ticker")["mktcap_usd"].pct_change().abs()
    at = day["date"].between("2026-01-02", "2026-01-06")
    worst = step[at].max()
    check(worst < 0.06, f"market cap continuous across splice (worst move {worst:.3f})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()
    report = json.loads((OUTPUTS / f"build_{args.tag}.json").read_text())
    provenance(report)
    structure(report)
    known_answers()
    model_columns(args.tag)
    if args.rebuild:
        reproducible(report, args.tag)
    print(f"\n{len(FAILS)} failure(s)" if FAILS else "\nall checks passed")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
