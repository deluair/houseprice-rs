# houseprice-rs

Estimate residential or commercial property price indices from parcel-linked deeds, MLS sales and appraisals. Period zero is always 100.

## Run

Build from the repository root with a current stable Rust toolchain. These examples use the [committed data](data/MANIFEST.md).

```sh
cargo build --locked --release --bins
target/release/houseprice bmn 19 --se crv2 --input data/ct.csv.gz
target/release/houseprice purchase 19 --se hac:3 < data/ct.csv.gz
target/release/houseprice value 19 --se boot:99:1701 < data/ct.csv.gz
target/release/houseprice quantile 19 0.5 < data/ct.csv.gz
target/release/houseprice vintage 19 15 < data/ct.csv.gz
target/release/houseprice fgls 7 < benchmarks/homes.csv
target/release/houseprice backtest 7 6 0.2 < benchmarks/homes.csv
```

The CLI accepts `houseprice METHOD PERIODS [arguments] [--input FILE] [--se OPTION]`. Input defaults to stdin. Gzip, CSV quoting and a JSON array of objects are supported. For CSV use this column order, with or without the header.

```csv
id,period,price,kind,x,y,area
42,0,200000,P,0,1,900
42,1,220000,P,0,1,900
```

The same purchase history in JSON can be piped directly into the CLI.

```sh
echo '[{"id":42,"period":0,"price":200000,"kind":"P"},{"id":42,"period":1,"price":220000,"kind":"P"}]' | target/release/houseprice bmn 2
```

Use unsigned integer property IDs, equally spaced zero-based periods, positive prices and event types `P` (purchase) or `A` (appraisal). Hedonic methods use all supplied rows and also require x and y followed by a fixed sequence of numeric characteristics (JSON keys `x`, `y` and array `features`). Omit a constant. Project coordinates into the bandwidth's units. Repeat-sales estimators read only the first four fields. The library's `read_panel` and CLI drop incomplete records before linking and count them. Blank fields, a dot, NA, N/A, NaN and null are missing, case-insensitively. JSON requires null or a quoted missing marker. Other invalid values and ragged CSV records fail.

| Method | Arguments after period count | Output |
|---|---|---|
| `bmn`, `cs`, `arithmetic`, `value` | none | Purchase repeat-sales index |
| `purchase`, `all` | none | FHFA-style WRS excluding or including appraisals |
| `quantile` | probability strictly between 0 and 1 | Conditional log-return quantile index |
| `spatial` | x y radius | Local constant-quality index |
| `hybrid`, `fgls` | quality walk noise variances for `hybrid`, none for `fgls` | Pooled single and repeat-sales index |
| `vintage` | first excluded period of earlier BMN fit | Common-prefix revision count, log bias, MAE, RMSE and full-sample per-period volatility |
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

## Inference

`--se` adds a log-level standard error, zero at the base. For BMN, geometric Case–Shiller and FHFA-style indices choose `hc0` through `hc3`, `crv1` through `crv3`, or `hac:LAGS`. Analytic estimates use whitened residuals conditional on the fitted weights. CRV1 clusters by property with the usual degrees-of-freedom adjustment. CRV2 and CRV3 apply the inverse square root and inverse of the residual-maker block, respectively. CRV3 multiplies the variance by (G−1)/G for G properties. Singular leverage adjustments fail. Bartlett HAC sums scores by resale period before applying lag weights. Inference with few time periods or clusters can be unreliable.

`boot:DRAWS:SEED` resamples whole linked histories, refits every stage and reports the sample standard deviation of log levels. It also works for both IV indices and quantiles. The scoped workers use deterministic per-draw seeds. A disconnected draw or solver failure stops the run. The 99-draw example illustrates the interface. Check Monte Carlo stability before relying on a bootstrap estimate. Hedonic and AVM commands do not supply standard errors.

## Connecticut results

The [state sales register](https://catalog.data.gov/dataset/real-estate-sales-2001-2023-gl) yields **150,594 transactions and 80,122 repeat pairs** for 70,472 matched residential addresses after [screening](data/MANIFEST.md). GL means grand list year, starting in October. All indices are nominal with GL 2006 equal to 100. The last column gives the property-clustered BMN log standard error.

| GL year | BMN | CS geometric | FHFA purchase | Arithmetic | Value weighted | CRV2 SE |
|---|---:|---:|---:|---:|---:|---:|
| 2006 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 0 |
| 2011 | 80.39 | 80.20 | 80.63 | 81.19 | 84.25 | 0.00420 |
| 2019 | 91.64 | 91.33 | 91.84 | 94.93 | 94.64 | 0.00347 |
| 2020 | 105.31 | 104.99 | 105.82 | 109.24 | 108.63 | 0.00344 |
| 2024 | 161.38 | 160.25 | 161.24 | 168.85 | 161.77 | 0.00382 |

BMN bottomed in GL 2011 and first exceeded its base in GL 2020. Extending the GL 2006–2020 fit through GL 2024 changed the overlapping log levels by 0.01179 on average in absolute value. Annual log-return volatility was 0.06286. The fitted GL 2024 quantile indices were 122.99, 155.84 and 210.60 at τ = 0.25, 0.50 and 0.75. These summarize conditional returns and are not confidence bounds.

In the separate [1991 SIPP sample](data/MANIFEST.md), 6,298 of 9,915 households (63.52%) reported homeownership. This unweighted cross-sectional statistic plays no role in the price index.

## Same-host measurements

[Raw samples, vectors, empirical outputs and versions](benchmarks/results.json) on Apple M4, 10 cores and 16 GiB, rustc 1.101.0, Apple Clang 21.0.0, Python 3.12.13, NumPy 2.6.0, SciPy 1.18.1, statsmodels 0.15.0 and R 4.6.2. Each median covers nine warmed in-process batches over all 80,122 pairs. The FHFA kernel includes BMN, the quadratic variance fit and weighted refit. Both kernels start from sorted log returns and exclude parsing, linking, packing, log conversion and startup. [Protocol and checksum definition](benchmarks/README.md).

<!-- timings -->
| Kernel | Engine | Median ms/fit | Time ÷ Rust | Max abs log diff vs Rust | Checksum |
|---|---|---:|---:|---:|---:|
| BMN | rust | 0.00720821 | 1.00× | 0 | 85518527845 |
| BMN | clang | 0.00733550 | 1.02× | 1.11e-16 | 85518527845 |
| BMN | R | 0.74000000 | 102.66× | 6.661e-16 | 85518527845 |
| BMN | scipy | 0.03271645 | 4.54× | 2.22e-16 | 85518527845 |
| BMN | statsmodels | 0.12072375 | 16.75× | 8.327e-16 | 85518527845 |
| FHFA | rust | 0.01572698 | 1.00× | 0 | 91386766043 |
| FHFA | clang | 0.01645250 | 1.05× | 5.551e-16 | 91386766043 |
| FHFA | R | 1.64000000 | 104.28× | 1.055e-15 | 91386766043 |
| FHFA | scipy | 0.12896333 | 8.20× | 5.829e-16 | 91386766043 |
| FHFA | statsmodels | 0.32489334 | 20.66× | 7.772e-16 | 91386766043 |
<!-- end timings -->

A ratio above one means Rust finished faster. Native timings are close enough for host load to matter. Optimized SciPy was less than 10× slower on both kernels. No speed claim extends to end-to-end ingestion, inference or other estimators.

Run `./scripts/verify.sh` for local checks and a fresh `target/results.json`. Use `./scripts/verify.sh --record` to refresh the tracked receipt and timing table.

## Scope

The Connecticut matches use normalized addresses and residential type. Unit ambiguity, renovations, selection into repeat sales and full-window screening can affect estimates. The revision exercise truncates the same extract. Neither it nor the Seattle AVM fixture establishes real-time forecasting accuracy. These samples contain no commercial-market validation or appraisal benchmark. Vendor eligibility rules, smoothing and proprietary filters are outside scope.

Inputs reside in memory. Dense systems are capped at 4,096 coefficients. Repeat sales need a connected period graph. Hedonic regressions replay the rectangular design with a column-scaled SVD on weak Cholesky pivots. Redundant features can share a solution, but unidentified period coefficients fail. Scale features sensibly and avoid out-of-support predictions. The fallback needs additional memory proportional to rows times coefficients.

[MIT license](LICENSE)
