"""Full rebuild check for the MF772 study: rerun every phase from the saved database and
compare each output file byte for byte with what was there before.

    python scripts/mf772_rebuild_check.py              # rerun all, then compare
    python scripts/mf772_rebuild_check.py --compare-only
    python scripts/mf772_rebuild_check.py --compare-only --against <copy of outputs>

The database build itself (pulls and panels) is not rerun; it has its own validator. Before the
rerun, every file under outputs/survival-corps/ is hashed into register/rebuild_before.csv.
After it, the files are hashed again and register/rebuild_check.csv lists every file that
changed, appeared or vanished, with each step's exit code in register/rebuild_steps.csv.
Folders kept only as history (before_*, pivot, phase1, db) are never rewritten and are skipped.
A gate that exits 1 on purpose (a failed simulation kept on record) is not an error here; only
a changed file is. With --against, each changed CSV or JSON is also compared number by number
with the copy, and `max_rel_diff` says how far apart they are (floating-point noise shows up as
1e-10 or smaller; text that differs shows as inf).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

ANALYSIS = Path(__file__).resolve().parents[1]
OUT = ANALYSIS / "outputs" / "survival-corps"
REG = OUT / "register"
PY = sys.executable
SKIP = ("before_filing_fix", "before_key_fix", "pivot", "phase1", "db")
OWN = {"rebuild_before.csv", "rebuild_check.csv", "rebuild_steps.csv"}
NEW, OLD = "2026-11-25b", "2026-11-25"   # tags the saved summaries carry

STEPS: list[list[str]] = [
    ["mf772_derive.py", "--tag", NEW],
    ["mf772_phase2_sim.py"],
    ["mf772_phase3_loans.py", "--tag", NEW],
    ["mf772_phase4_sim.py"],
    ["mf772_phase4_bonds.py", "--tag", NEW],
    ["mf772_phase4_rating_check.py"],
    ["mf772_phase5_breach.py", "--tag", NEW, "--sim"],
    ["mf772_phase5_breach.py", "--tag", NEW],
    ["mf772_phase6_rank.py", "--tag", NEW, "--sim"],
    ["mf772_phase6_rank.py", "--tag", NEW],
    ["mf772_phase6_diag_fits.py"],
    ["mf772_phase7_banks.py", "--tag", OLD, "--sim"],
    ["mf772_phase7_banks.py", "--tag", OLD],
    ["mf772_phase7_marks.py", "--tag", OLD, "--sim"],
    ["mf772_phase7_marks.py", "--tag", OLD],
    ["mf772_phase8_disagree.py", "--sim"],
    ["mf772_phase8_disagree.py", "--sim-re"],
    ["mf772_phase8_disagree.py"],
    ["mf772_phase8_broad.py"],
    ["mf772_phase8_maturity.py"],
    ["mf772_phase8_inference.py"],
    ["mf772_phase8_riskmatch.py"],
    ["mf772_phase8_components.py"],
    ["mf772_phase8_curveid.py"],
    ["mf772_phase8_deeper_loans.py"],
    ["mf772_phase8_deeper_breach.py"],
    ["mf772_phase8_deeper_banks.py"],
    ["mf772_phase8_rest_curves.py"],
    ["mf772_phase8_rest_funds.py"],
    ["mf772_phase8_power.py"],
    ["mf772_phase8_recovery.py"],
    ["mf772_phase8_cdo.py"],
    ["mf772_register.py"],
]


def hashes() -> pd.DataFrame:
    rows = []
    for p in sorted(OUT.rglob("*")):
        rel = p.relative_to(OUT)
        if not p.is_file() or rel.parts[0] in SKIP or p.name in OWN:
            continue
        rows.append((str(rel), hashlib.sha256(p.read_bytes()).hexdigest()))
    return pd.DataFrame(rows, columns=["file", "sha256"])


def _numbers(path: Path) -> list[float | str]:
    if path.suffix == ".json":
        out: list[float | str] = []

        def walk(o: object) -> None:
            if isinstance(o, dict):
                for k in sorted(o):
                    out.append(str(k))
                    walk(o[k])
            elif isinstance(o, list):
                for v in o:
                    walk(v)
            elif isinstance(o, bool) or o is None or isinstance(o, str):
                out.append(str(o))
            else:
                out.append(float(o))
        walk(json.loads(path.read_text()))
        return out
    d = pd.read_csv(path)
    return [v if isinstance(v, str) else float(v) for v in d.to_numpy().ravel()] + list(d.columns)


def max_rel_diff(a: Path, b: Path) -> float:
    """Largest relative difference between two CSV or JSON files; inf if text differs."""
    if a.suffix not in (".csv", ".json"):
        return math.inf
    x, y = _numbers(a), _numbers(b)
    if len(x) != len(y):
        return math.inf
    worst = 0.0
    for u, v in zip(x, y, strict=True):
        if isinstance(u, str) or isinstance(v, str):
            if u != v:
                return math.inf
            continue
        if math.isnan(u) and math.isnan(v) or u == v:
            continue
        if math.isnan(u) or math.isnan(v) or math.isinf(u) or math.isinf(v):
            return math.inf
        worst = max(worst, abs(u - v) / max(abs(u), abs(v), 1e-300))
    return worst


def run_steps() -> pd.DataFrame:
    rows = []
    for step in STEPS:
        t = time.time()
        r = subprocess.run([PY, f"scripts/{step[0]}", *step[1:]], cwd=ANALYSIS,
                           capture_output=True, text=True)
        rows.append((" ".join(step), r.returncode, round(time.time() - t, 1),
                     r.stderr.strip().splitlines()[-1] if r.returncode and r.stderr else ""))
        print(f"{rows[-1][0]}: exit {r.returncode}, {rows[-1][2]} s", flush=True)
    return pd.DataFrame(rows, columns=["step", "exit", "seconds", "last_stderr_line"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--compare-only", action="store_true")
    ap.add_argument("--against", type=Path, help="a copy of outputs/survival-corps from before")
    args = ap.parse_args()
    fmt = {"index": False, "lineterminator": "\n"}
    if not args.compare_only:
        hashes().to_csv(REG / "rebuild_before.csv", **fmt)
        run_steps().to_csv(REG / "rebuild_steps.csv", **fmt)
    before = pd.read_csv(REG / "rebuild_before.csv")
    m = before.merge(hashes(), on="file", how="outer", suffixes=("_before", "_after"),
                     indicator=True)
    m["status"] = m["_merge"].astype(str).map({"left_only": "vanished", "right_only": "new",
                                   "both": "same"})
    m.loc[(m["status"] == "same") & (m["sha256_before"] != m["sha256_after"]),
          "status"] = "changed"
    diff = m[m["status"] != "same"][["file", "status", "sha256_before", "sha256_after"]].copy()
    if args.against is not None:
        diff["max_rel_diff"] = [
            max_rel_diff(args.against / f, OUT / f) if s == "changed" else math.inf
            for f, s in zip(diff["file"], diff["status"], strict=True)]
    diff.to_csv(REG / "rebuild_check.csv", **fmt)
    print(f"{len(before)} files before, {int((m['status'] == 'same').sum())} identical, "
          f"{len(diff)} not")
    print(diff.drop(columns=["sha256_before", "sha256_after"]).to_string(index=False))
    sys.exit(0 if diff.empty else 1)


if __name__ == "__main__":
    main()
