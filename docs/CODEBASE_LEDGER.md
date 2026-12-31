# Codebase ledger

| Location | Responsibility and invariants |
|---|---|
| `crates/houseprice-core/src/lib.rs` | Positive-price checks, purchase filtering, ordered parcel links, four-lane dot products and lower Cholesky with reciprocal diagonals. |
| `repeat.rs` | Immutable validated pairs, reusable BMN workspace, three-stage interval weights, pivoted arithmetic IV solve and quantile Newton steps. Period zero stays anchored. Disconnected graphs fail. |
| `hedonic.rs` | Bisquare local regressions and point predictions, state-space whitening, moment-based variance fitting over all nonnegative active sets. A single sale still contributes a level. |
| `diagnostics.rs` | Common-prefix revisions, Welford volatility and forward AVM holdout. Future prices enter scoring only. |
| `crates/houseprice-cli/src/main.rs` | Strict positional CSV input and CSV results. Rejects extra columns on repeat-sales methods and out-of-range periods. |
| `crates/houseprice-cli/src/kernel.rs` | In-process BMN timing with reusable buffers and observable results. |
| `benchmarks/` | [Extract provenance](../benchmarks/README.md), Clang reference, independent SciPy checks and [machine-readable receipt](../benchmarks/results.json). |

## Local verification receipt

`scripts/verify.sh` exited 0 on Apple M4. No hosted workflow files or tracked runner artifacts. Formatting and Clippy with warnings denied passed.

* Nine release integration tests passed. Coverage includes appraisal filtering before linking, single-duration fallback, closed-form means and quantiles, invalid and disconnected inputs, currency invariance, revisions, sample volatility, local rank failure and reuse, hybrid ordering and holdout leakage.
* Rust, Clang and SciPy agreed on all 28 BMN log coefficients within absolute tolerance 2e-13. Each fixed-point checksum was 1262873116843.
* SciPy checked BMN against rectangular least squares, all five weighted CLI paths against independent interval fits, and three quantile objectives against HiGHS within 2e-6. The benchmark purchase and all-transactions paths share purchase-only data. A separate Rust test covers appraisal inclusion.
* A 240-sale extract checked local WLS, dense covariance GLS, NNLS-estimated feasible GLS and all six backtest fields. The 51 purchases held out in 2016 gave log RMSE 0.186996 and median absolute percentage error 10.84%. This is a numerical fixture, not a representative forecast evaluation.

The benchmark measures the BMN kernel only. Timings vary by host and load. The gate checks correctness without enforcing a noisy wall-clock threshold.
