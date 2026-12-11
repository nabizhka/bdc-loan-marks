"""Phase 6 diagnostic (not a pre-registered test): leads and ranks with broken note fits out.

    python scripts/mf772_phase6_diag_fits.py     # after mf772_phase6_rank.py

Dated at the filing, two fund-quarters (BBDC and MAIN at 2025-12-31) get a 5-year note
intensity above 0.2 from notes that barely reach past the 3-year knot, so the last curve piece is
unidentified. This sets note intensities above 0.2 missing and reruns the lead and rank tests.
Reported beside the pre-registered result, never in its place (change log 2026-11-25).
Writes outputs/survival-corps/phase6/h5_lead_diag_two_fits_dropped.csv.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ANALYSIS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ANALYSIS))
CUT = 0.2


def main() -> None:
    spec = importlib.util.spec_from_file_location("p6", ANALYSIS / "scripts" /
                                                  "mf772_phase6_rank.py")
    p6 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(p6)
    g = pd.read_csv(p6.DERIVED / "fund_quarter_h5.csv")
    bad = g["note_lq_5y"] > CUT
    print(g.loc[bad, ["ticker", "period", "note_lq_5y"]].to_string(index=False))
    g.loc[bad, "note_lq_5y"] = np.nan
    ok = (g["qi"] - g.groupby("ticker")["qi"].shift(1)) == 1
    g["d_note_lq_5y"] = (g["note_lq_5y"] - g.groupby("ticker")["note_lq_5y"].shift(1)).where(ok)
    r = pd.DataFrame(p6.lead_rows(g, f"note fits above {CUT} dropped (diagnostic)"))
    r = r[r["quarter_effects"].astype(bool)]
    r.to_csv(p6.OUT / "h5_lead_diag_two_fits_dropped.csv", **p6.FMT)
    print(r[["direction", "x", "y", "h", "rows", "coef", "lo95", "hi95", "p_boot"]]
          .to_string(index=False))


if __name__ == "__main__":
    main()
