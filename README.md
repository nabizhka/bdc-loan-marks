# What private-credit loan marks know about default

Code and data for the MF 772 Credit Risk final project (Boston University, Fall 2026, Group 10).

Business development companies (BDCs) file a fair value for every loan they hold each quarter. We price each mark with the reduced-form CDS pricing equation, solve for the flat risk-neutral hazard rate that reprices it, and test that intensity against the fund's own non-accrual flag on 81,058 loan-quarters in 35 funds. We then set it beside bond-implied intensities and the fund's traded prices (shares, options, notes, bank CDS).

## Layout

| Folder | What it holds |
| --- | --- |
| `src/mf772/` | The models: mark-implied intensity solver, bond hazard curves, Merton and Black-Cox breach probability, large-pool Gaussian copula (LHP), calibration and hazard tests, wild and block bootstraps, the pre-registered settings (`prereg.py`) and the results register. |
| `src/mf772db/` | Builds the project database (nine panels) from pinned, hash-checked data pulls. |
| `src/survival/` | SEC schedule-of-investments parsers (XBRL and HTML), sector mapping, WRDS connection. |
| `scripts/pivot_*.py` | Data pulls: SEC EDGAR, WRDS (TRACE, CRSP, Compustat, FISD), Fed curves, Bloomberg ingest. |
| `scripts/mf772_*.py` | The analysis, phase by phase (2 to 8), plus the register and a full rebuild check. |
| `queries/survival/` | The SQL sent to WRDS. |
| `bloomberg/` | Builders for the Bloomberg Excel pull sheets run at a terminal. |
| `tests/` | 149 unit tests, including solver round trips and simulation gates. |
| `outputs/survival-corps/` | Every saved result the paper quotes (aggregates only, CSV and JSON). |
| `data/` | The public-data panels (see below). |
| `docs/preregistration.md` | The tests and settings, fixed before the outcomes were joined, with a dated change log. |

## Data

**Included.** Everything here is built from public SEC filings and the Federal Reserve's Treasury curve:

- `data/panels/mf772/loan_position.parquet`: 358,749 loan positions from BDC 10-Q and 10-K schedules of investments, 2022Q3 to 2026Q3.
- `data/panels/mf772/loan_quarter.parquet`: the same rolled up to borrower, fund and quarter, with the non-accrual flag.
- `data/csv/mf772/derived/loan_quarter_lq.csv`: the mark-implied intensity per loan-quarter, at recoveries from 30% to 70%.

**Not included.** TRACE, CRSP, Compustat and Mergent FISD come from WRDS, and fund options, CDS, ratings and index levels come from Bloomberg. Neither license allows redistribution. The code that pulls them is here (`scripts/pivot_*.py`, `queries/survival/`, `bloomberg/`). Running it needs your own WRDS account (credentials in `~/.pgpass`, read by `src/survival/wrds_db.py`) and a Bloomberg terminal. Scripts that need these inputs stop with a missing-file error. Their saved results are in `outputs/`.

## Running

```bash
pip install -r requirements.txt
python -m pytest -q                        # 149 tests, about 20 s

python scripts/mf772_register.py           # every number in the paper, from outputs/
# writes report/numbers.tex and outputs/survival-corps/register/register.csv
```

`register.csv` lists each number the paper quotes with its source file, row filter, column and that file's SHA-256, so any figure in the text can be traced to the output that produced it.

With the licensed data in place, the full pipeline is:

```bash
python scripts/pivot_sec_bdc_holdings.py --set all     # SEC loan schedules (public)
python scripts/pivot_wrds_pull.py                      # plus the other pivot_* pulls
python scripts/build_mf772_db.py                       # nine panels
python scripts/validate_mf772_db.py --tag 2026-11-20
python scripts/mf772_derive.py --tag 2026-11-21        # mark-implied intensities, breach probabilities
python scripts/mf772_rebuild_check.py                  # reruns every analysis phase, compares every output
```

Phase 3 (`scripts/mf772_phase3_loans.py`) uses the included loan files plus one Bloomberg series, the quarterly return of the leveraged loan index, as a control.
