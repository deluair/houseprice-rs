# houseprice-rs

Estimate residential or commercial property price indices from parcel-linked deeds, MLS sales and appraisals. The Rust library and CLI have no third-party Rust dependencies. Period zero is always 100.

## Run

Use Rust 1.88 or newer. From the repository root, fit the hybrid model to the [Seattle extract](benchmarks/README.md) or hold out its final year.

```sh
cargo build --release --bins
target/release/houseprice fgls 7 < benchmarks/homes.csv
target/release/houseprice backtest 7 6 0.2 < benchmarks/homes.csv
```

The CLI accepts `houseprice METHOD PERIODS [arguments]` and reads headerless, unquoted CSV from stdin. Supply numeric property ID, zero-based period, positive price and event type (`P` purchase or `A` appraisal). Hedonic methods also require x, y and a consistent sequence of numeric characteristics. Omit a constant. Use equally spaced periods and project coordinates into the bandwidth's units.

| Method | Arguments after period count | Output |
|---|---|---|
| `bmn`, `cs`, `arithmetic`, `value` | none | Purchase repeat-sales index |
| `purchase`, `all` | none | FHFA-style WRS excluding or including appraisals |
| `quantile` | probability strictly between 0 and 1 | Conditional log-return quantile index |
| `spatial` | x y radius | Local constant-quality index |
| `hybrid`, `fgls` | quality walk noise variances for `hybrid`, none for `fgls` | Pooled single and repeat-sales index |
| `backtest` | first held-out period, radius | Purchase count, log bias, MAE, RMSE, mean and median absolute percentage errors as fractions |

For library use, add `houseprice-core = { git = "https://github.com/deluair/houseprice-rs" }` under Cargo dependencies.

```rust
use houseprice_core::{fhfa, volatility, Result, Sale, Sample};

fn quarterly(panel: &[Sale], periods: usize) -> Result<(Vec<f64>, f64)> {
    let fit = fhfa(panel, periods, Sample::PurchaseOnly)?;
    let sigma = volatility(&fit.index, 4.0)?;
    Ok((fit.index, sigma))
}
```

## Estimators

For consecutive sales at periods \(s<t\), let $D_i=e_t-e_s$, $y_i=\log(q_i/p_i)$ and $h_i=t-s$. Filter event types before linking. Resolve duplicate property-period records upstream.

* **Bailey–Muth–Nourse** minimizes $\|y-D\beta\|^2$ with $\beta_0=0$ and reports $100\exp(\beta)$. Each edge updates three lower-triangle entries and two right-hand-side values. Storage beyond the pairs is $O(T^2)$ and work is $O(N+T^3)$.
* **Case–Shiller and FHFA** start with BMN, regress squared residuals on a constant and duration, then refit with inverse fitted variance weights. [FHFA's technical description](https://www.fhfa.gov/document/hpi-technical-description) adds squared duration. Unidentified polynomial terms drop out. Variance is floored at the larger of $10^{-14}$ and one millionth of mean squared residual.
* **Arithmetic and value-weighted** use those linear-duration weights in the instrumental-variable equations $D^T W P u=0$, omitting the base equation and fixing $u_0=1$. Rows of $P$ contain $(-1,q/p)$ or $(-p,q)$ respectively. Report $100/u_t$. For one interval these give a weighted mean price relative and a ratio of weighted price totals.
* **McMillen-style quantiles** minimize $\sum_i \max(\tau r_i,(\tau-1)r_i)$ for $r=y-D\beta$. A primal-dual interior-point method reduces each step to a weighted period system. Different optima can attain the same loss.
* **Spatial hedonics** regress log price on period indicators and features using bisquare weights $[\max(0,1-d^2/R^2)]^2$. Reuse `Spatial` across grid points. The x-sorted search prunes observations outside the bandwidth.
* **[Quigley-style hybrid](https://www.sciencedirect.com/science/article/pii/S1051137785710017)** uses within-property covariance $Q+B\min(s,t)+E\mathbf{1}_{s=t}$. Sequential whitening avoids dense parcel covariance inverses. Supply variance components or estimate them by nonnegative least squares on pooled residual squares and adjacent cross-products, with noise floored at $10^{-12}$.
* **Diagnostics** compare rebased vintages in logs, annualize sample log-return volatility and evaluate local AVMs on a forward split. Backtests carry the last training-period effect forward and measure log predicted minus log actual price. Predictions are exponentiated fitted logs without a smearing adjustment.

## Measured performance

[Recorded samples, versions and checksums](benchmarks/results.json) on Apple M4, rustc 1.101.0, Apple Clang 21.0.0, NumPy 1.26.4 and SciPy 1.11.1. BMN assembly and solution used 604 actual Seattle repeat pairs over 28 quarters. Each median covers nine timed batches of 2,000 in-process fits after warmup. Parsing, pairing, log conversion and process startup are excluded.

| Implementation | Median µs/fit | Time relative to Rust |
|---|---:|---:|
| Rust release | 2.423 | 1.00× |
| Clang C -O3 | 2.606 | 1.08× |
| NumPy/SciPy | 18.500 | 7.63× |

All fixed-point checksums equal `1262873116843`. Per-period log coefficients agree within 2e-13. Run `scripts/verify.sh` locally with rustfmt, Clippy, Clang, Python, NumPy and SciPy to regenerate the JSON. See the [ledger](docs/CODEBASE_LEDGER.md) for coverage.

## Scope

This small residential benchmark does not establish million-row throughput or commercial-market accuracy. Validate each segment separately. The models do not reproduce vendor screening, smoothing, loan eligibility or published series. Remove non-arm's-length transfers, address renovations and harmonize currencies and characteristics upstream. The library holds input in memory, requires a connected period graph or a full-rank local design and caps dense systems at 4,096 coefficients. Normal equations can lose precision with poorly scaled or collinear features. No confidence intervals are provided.

[MIT license](LICENSE)
