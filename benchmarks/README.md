# Local benchmark protocol

Run `./scripts/verify.sh` from the repository root. Use stable Rust with rustfmt and Clippy, Clang, Python with NumPy, SciPy (including HiGHS) and statsmodels, and R if available. The script prefers `/tmp/sota-venv/bin/python`, then `python3`. Cargo may need network access to populate its locked dependency cache. All empirical inputs are checked in. The default run writes `target/results.json`. Passing `--record` also updates [the tracked receipt](results.json) and the README timing table. Review the host and version text after changing environments.

## What one fit includes

[Connecticut data and provenance](../data/MANIFEST.md) cover 19 grand list years. All engines use the same consecutive pairs in stable order within the 171 distinct earlier/later year combinations. Rust reads and links the panel independently. Python prepares a sorted log-return file for C and R. Setup excludes ingestion, pair formation, logs, sorting, construction of the block boundaries and any fixed design columns. No response sums, fitted coefficients or factorizations are reused between timed fits.

* BMN reduces all 80,122 log changes, builds the anchored system and solves for 18 free log levels.
* FHFA-style WRS repeats BMN, accumulates squared residuals over the original 80,122 changes, regresses squared residuals on a quadratic in scaled duration and solves the weighted system. The C reference specializes to this full-rank 19-period design.
* Rust `Grouped` and Clang use contiguous blocks and 16 accumulators, with no allocations per fit. Rust zero-pads tiles and omits padding in the squared residual pass. The ordinary one-shot Rust CLI uses direct edge updates. Both Rust paths are cross-checked on the real panel.
* NumPy uses `add.reduceat`. SciPy solves positive-definite systems on the aggregated design. Statsmodels WLS fits the corresponding frequency-weighted means with its default pseudoinverse. R uses `rowsum`, `crossprod` and `solve`. These are independent mathematical implementations. They do not call vendor software.

One warmup and nine timed batches run inside each process. Batch lengths are 2,000 fits for each native binary, 200 for SciPy, 100 for statsmodels and 50 for R. Durations use monotonic clocks in Rust, C and Python and elapsed `proc.time` in R. The BLAS thread limits are one. Time ratios divide a reference median by the Rust median. No timing threshold gates correctness.

For zero-based period t and log level b, sum `(t+1) * round(1e10*b[t])`. Integer checksums must agree exactly. Every unrounded coefficient must be within 1e-10 of Rust in absolute value. The Seattle quantile cross-check uses a separate 2e-6 objective tolerance because solutions may be nonunique. See [check.py](check.py) for rectangular, dense covariance, robust inference and AVM references.

## Seattle fixtures

The King County Assessor's Seattle transactions were cleaned by the [hpiR authors](https://rdrr.io/cran/hpiR/man/ex_sales.html). These numeric extracts derive from [ex_sales.rda](https://github.com/cran/hpiR/blob/master/data/ex_sales.rda). The software MIT license does not grant additional rights over source data.

* `seattle.csv` contains earlier quarter, earlier dollars, later quarter, later dollars. Sort the 5,348 records by parcel and date, lag within parcel, then retain strictly increasing quarters from 2010 Q1. Consecutive edges can share a sale. The CLI parity harness assigns an edge-local key to reproduce each retained edge without relinking dropped ties.
* `homes.csv` contains ordinal parcel ID, year since 2010, dollars, purchase flag, longitude, latitude and total square feet. Take the first observation per parcel-year, drop missing coordinates or area and keep the first 240 rows in parcel order. Coordinates are rounded to six decimals. The numerical cross-check uses angular coordinates as a planar test case. Project coordinates before interpreting a radius in meters.

To regenerate both, run `python3 benchmarks/extract.py` with pandas and rdata installed. The script checks the original file's SHA-256 before reading it. Tested with pandas 2.2.2 and rdata 0.11.2.
