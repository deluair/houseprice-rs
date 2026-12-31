# Codebase ledger

## Audit and changes

The starting release used two real but small Seattle extracts. It timed only a 604-pair BMN solve, omitted R and native CPU flags, rewrote the tracked JSON during routine verification and offered no robust errors. The release profile already had optimization level 3, fat LTO and one codegen unit. Input used positional comma splitting. A failed normal-equation pivot rejected every collinear feature set. The new paths below address these limits.

| Location | Responsibility and invariants |
|---|---|
| [input.rs](../crates/houseprice-core/src/input.rs) | CSV records with optional header, JSON objects and gzip streams. Validate dimensions and finite values. Count incomplete records before pairing. |
| [lib.rs](../crates/houseprice-core/src/lib.rs) | Filter events before sorting by property and period. Reject ambiguous ties. Shared lower Cholesky, reciprocal diagonals and anchored solves. |
| [repeat.rs](../crates/houseprice-core/src/repeat.rs) | BMN, linear and quadratic duration WRS, pivoted nonsymmetric IV, primal-dual quantiles. The reusable Grouped workspace packs endpoint blocks in 16-value tiles. The centered second pass skips padding. |
| [inference.rs](../crates/houseprice-core/src/inference.rs) | HC0–HC3, property CRV1–CRV3 and calendar HAC for log-linear repeat sales. The bootstrap resamples full linked histories with scoped workers and reduces in draw order. |
| [hedonic.rs](../crates/houseprice-core/src/hedonic.rs) | Local bisquare WLS, sequential hybrid GLS and nonnegative variance moments. On weak pivots replay weighted rows, scale columns, check period estimability using the SVD row space and solve in the retained subspace. |
| [diagnostics.rs](../crates/houseprice-core/src/diagnostics.rs) | Log revisions without intermediate price ratios, Welford volatility and forward purchase holdout with a frozen training-period effect. |
| [CLI](../crates/houseprice-cli/src/main.rs) | File or stdin, estimator dispatch, optional log SE column, vintage and holdout summaries. |
| [Kernel](../crates/houseprice-cli/src/kernel.rs) | Repeated in-process BMN and WRS fits with observable outputs. |
| [Data manifest](../data/MANIFEST.md) | Raw source pins, sample selection, counts, caveats and CSV checksums. |
| [Benchmarks](../benchmarks/README.md) | C and R implementations, SciPy and statsmodels references, empirical results and [machine-readable samples](../benchmarks/results.json). |

## Verification

[Local gate](../scripts/verify.sh) checks formatting, Clippy, locked release tests and builds, forbidden tracked artifacts and hosted workflow files. It compiles the native reference, runs independent numerical checks, checks data hashes and benchmarks the Connecticut panel. The recorded Apple M4 run used all five engine paths.

* [14 integration tests](../crates/houseprice-core/tests/indices.rs) cover input and missingness, event filtering, duplicate and disconnected cases, closed-form means and quantiles, currency scaling, grouped reductions, revision and volatility checks, collinearity and period identification, hybrid ordering, holdout leakage, singular leverage and bootstrap reproducibility.
* [Independent checks](../benchmarks/check.py) compare Seattle weighted and IV levels to SciPy, quantile objectives to HiGHS, hybrid whitening to dense covariance GLS, variance components to NNLS and local predictions to rectangular WLS. Connecticut HC0–HC3, CRV1 and weighted HC3 use statsmodels references. CRV2, CRV3 and calendar HAC use independent NumPy matrix calculations.
* [Measurement script](../benchmarks/run.py) checks all 19 log levels and fixed-point checksums. It compares ordinary Rust fits with the packed workspace and checks the truncated BMN vintage against a rectangular solve. Timing includes neither ingestion nor inference.

## Remaining boundaries

Address matching and full-window screening affect the Connecticut sample. Seattle's 240-sale fixture is a numerical check with 51 held-out purchases. Neither dataset identifies commercial forecast accuracy. Appraisal inclusion is exercised in a focused test. Variance-component estimation uses moments. Analytic WRS inference conditions on fitted weights. IV and quantile inference require bootstrap refits. Dense period systems and the SVD fallback can limit memory-intensive fits. The benchmark covers two log-linear kernels and does not assert performance for other methods.
