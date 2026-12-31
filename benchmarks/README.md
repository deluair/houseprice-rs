# Reproducing the checks

Run `scripts/verify.sh` from the repository root. It uses the committed numeric extracts and needs no network. Python needs NumPy and SciPy with HiGHS. Timing covers log-index estimation from prelinked endpoints and log changes, including clearing, assembly, factorization and solution. Each process runs a warmup batch followed by nine batches of 2,000 fits. NumPy uses endpoint histograms and SciPy's lower-triangle SPD solver. Rust and C reuse storage. The C executable is compiled with Clang -O3. The CLI is invoked separately for correctness checks only.

The integer checksum sums `(period + 1) * round(1e10 * log_level)`. Every implementation must match exactly on that checksum and agree within 2e-13 on each unrounded coefficient. The JSON includes all three floating-point vectors. The reference for quantile fits compares loss because optimal coefficient vectors can be nonunique.

## Data

The King County Assessor's Seattle transactions were cleaned by the [hpiR authors](https://rdrr.io/cran/hpiR/man/ex_sales.html). These numeric extracts derive from [ex_sales.rda](https://github.com/cran/hpiR/blob/master/data/ex_sales.rda). The software MIT license does not grant additional rights over source data.

* `seattle.csv` contains earlier quarter, earlier dollars, later quarter, later dollars. Sort the 5,348 records by parcel and date, lag within parcel, then retain strictly increasing quarters from 2010 Q1. Consecutive edges can share a sale. The CLI parity harness assigns an edge-local key to reproduce each retained edge without relinking dropped ties.
* `homes.csv` contains ordinal parcel ID, year since 2010, dollars, purchase flag, longitude, latitude and total square feet. Take the first observation per parcel-year, drop missing coordinates or area and keep the first 240 rows in parcel order. Coordinates are rounded to six decimals. The numerical cross-check uses angular coordinates as a planar test case. Project coordinates before interpreting a radius in meters.

To regenerate both, run `python3 benchmarks/extract.py` with pandas and rdata installed. The script checks the original file's SHA-256 before reading it. Tested with pandas 2.2.2 and rdata 0.11.2.
