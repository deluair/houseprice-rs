use super::*;
#[derive(Debug)]
pub struct Errors {
    pub count: usize,
    pub bias: f64,
    pub mae: f64,
    pub rmse: f64,
}
fn errors(values: impl Iterator<Item = f64>) -> Result<Errors> {
    let (mut count, mut sum, mut abs, mut sq) = (0, 0., 0., 0.);
    for e in values {
        count += 1;
        sum += e;
        abs += e.abs();
        sq += e * e;
    }
    if count == 0 || !sq.is_finite() {
        return Err(INVALID);
    }
    let n = count as f64;
    Ok(Errors {
        count,
        bias: sum / n,
        mae: abs / n,
        rmse: (sq / n).sqrt(),
    })
}
/// Log revisions over the common prefix after rebasing each vintage.
pub fn revisions(old: &[f64], new: &[f64]) -> Result<Errors> {
    if old.len() > new.len() || old.iter().chain(new).any(|&x| !positive(x)) {
        return Err(INVALID);
    }
    errors(
        old.iter()
            .zip(new)
            .map(|(a, b)| (b.ln() - new[0].ln()) - (a.ln() - old[0].ln())),
    )
}
/// Annualized sample standard deviation of one-period log returns.
pub fn volatility(index: &[f64], periods_per_year: f64) -> Result<f64> {
    if index.len() < 3 || !positive(periods_per_year) || index.iter().any(|&x| !positive(x)) {
        return Err(INVALID);
    }
    let (mut mean, mut m2) = (0., 0.);
    for (i, p) in index.windows(2).enumerate() {
        let r = p[1].ln() - p[0].ln();
        let delta = r - mean;
        mean += delta / (i + 1) as f64;
        m2 += delta * (r - mean);
    }
    let v = (m2 / (index.len() - 2) as f64 * periods_per_year).sqrt();
    if v.is_finite() {
        Ok(v)
    } else {
        Err(INVALID)
    }
}
#[derive(Debug)]
pub struct Backtest {
    pub log_errors: Errors,
    pub mape: f64,
    pub median_ape: f64,
}
/// Forward split at the first held-out period. Carry the last fitted time
/// effect forward. Score only actual purchases, excluding appraisal targets.
pub fn backtest(rows: &[Home], cut: usize, radius: f64) -> Result<Backtest> {
    let train: Vec<_> = rows.iter().filter(|r| r.sale.t < cut).cloned().collect();
    let mut model = Spatial::new(&train, cut)?;
    let mut log = Vec::new();
    let mut ape = Vec::new();
    for r in rows
        .iter()
        .filter(|r| r.sale.t >= cut && r.sale.kind == Kind::Purchase)
    {
        if !positive(r.sale.price) {
            return Err(INVALID);
        }
        let p = model.predict(r.xy, radius, cut - 1, &r.features)?;
        let ratio = p / r.sale.price;
        if !positive(ratio) {
            return Err(INVALID);
        }
        log.push(ratio.ln());
        ape.push((ratio - 1.).abs());
    }
    let log_errors = errors(log.into_iter())?;
    let n = ape.len();
    ape.sort_unstable_by(f64::total_cmp);
    let median_ape = ape[(n - 1) / 2] * 0.5 + ape[n / 2] * 0.5;
    let mape = ape.iter().map(|v| v / n as f64).sum::<f64>();
    if !mape.is_finite() {
        return Err(INVALID);
    }
    Ok(Backtest {
        log_errors,
        mape,
        median_ape,
    })
}
