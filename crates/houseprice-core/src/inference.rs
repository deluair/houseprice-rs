//! Log-level standard errors. The fixed base has zero sampling variance.
use super::*;
use nalgebra::{DMatrix, DVector};

#[derive(Clone, Copy, Debug)]
pub enum Covariance {
    Hc0,
    Hc1,
    Hc2,
    Hc3,
    Crv1,
    Crv2,
    Crv3,
    /// Bartlett kernel on sums of scores by resale period.
    Hac(usize),
}
#[derive(Debug)]
pub struct Inference {
    pub index: Vec<f64>,
    pub log_se: Vec<f64>,
    pub pairs: usize,
    pub clusters: usize,
}

fn groups(
    rows: &[Sale],
    sample: Sample,
    n: usize,
) -> Result<(Vec<Pair>, Vec<std::ops::Range<usize>>)> {
    dimension(n)?;
    let linked = link(rows, sample, |id, p| (id, p))?;
    let mut ranges = Vec::new();
    let mut pairs = Vec::with_capacity(linked.len());
    for g in linked.chunk_by(|a, b| a.0 == b.0) {
        let start = pairs.len();
        pairs.extend(g.iter().map(|v| v.1));
        ranges.push(start..pairs.len());
    }
    if pairs.len() < n || ranges.len() < 2 {
        return Err("insufficient residual degrees of freedom or properties");
    }
    Ok((pairs, ranges))
}

/// None selects BMN. Geometric WRS treats the fitted variance curve as fixed.
pub fn inference(
    rows: &[Sale],
    n: usize,
    sample: Sample,
    model: Option<Model>,
    cov: Covariance,
) -> Result<Inference> {
    use Covariance::*;
    let (pairs, ranges) = groups(rows, sample, n)?;
    let (index, [c, l, s], floor) = match model {
        None => (bmn(&pairs, n)?, [1., 0., 0.], 1.),
        Some(m @ (Model::Geometric | Model::Fhfa)) => {
            let fit = weighted(&pairs, n, m)?;
            (fit.index, fit.variance, fit.floor)
        }
        _ => return Err("IV requires bootstrap inference"),
    };
    let beta: Vec<_> = index.iter().map(|x| x.ln() - 100f64.ln()).collect();
    let weight = |p: Pair| {
        let (i, _, j, _) = p.endpoints();
        let h = (j - i) as f64;
        floor / (c + h * (l + h * s)).max(floor)
    };
    let mut gram = vec![0.; n * n];
    for &p in &pairs {
        let (i, _, j, _) = p.endpoints();
        let w = weight(p);
        gram[i * n + i] += w;
        gram[j * n + j] += w;
        gram[j * n + i] -= w;
    }
    factor(&mut gram, n, 1)?;
    let mut inv = DMatrix::zeros(n, n);
    for i in 1..n {
        inv[(i, i)] = 1.;
        solve(&gram, inv.column_mut(i).as_mut_slice(), 1)?;
    }
    let m = pairs.len() as f64;
    let g = ranges.len() as f64;
    let df = m - (n - 1) as f64;
    let correction = match cov {
        Hc1 => m / df,
        Crv1 => g / (g - 1.) * (m - 1.) / df,
        Crv3 => (g - 1.) / g,
        _ => 1.,
    };
    let mut var = vec![0.; n];
    let mut calendar = if let Hac(k) = cov {
        if k >= n - 1 {
            return Err("HAC lag must be below the number of resale periods");
        }
        vec![0.; n * n]
    } else {
        Vec::new()
    };
    let mut score = vec![0.; n];
    let whiten = |p: Pair| {
        let (i, a, j, b) = p.endpoints();
        let w = weight(p).sqrt();
        (i, j, w, w * ((b / a).ln() - beta[j] + beta[i]))
    };
    for range in &ranges {
        let block = &pairs[range.clone()];
        score.fill(0.);
        // Within-property adjustment (I - H_gg)^(-1/2) or (-1).
        let adjusted = if matches!(cov, Crv2 | Crv3) && block.len() > 1 {
            let d = block.len();
            let residual = DVector::from_fn(d, |i, _| whiten(block[i]).3);
            let a = DMatrix::from_fn(d, d, |u, v| {
                let (i, j, w, _) = whiten(block[u]);
                let (k, h, z, _) = whiten(block[v]);
                f64::from(u == v) - w * z * (inv[(j, h)] - inv[(i, h)] - inv[(j, k)] + inv[(i, k)])
            });
            let eig = a.symmetric_eigen();
            let mut e = eig.eigenvectors.transpose() * residual;
            for (v, &lambda) in e.iter_mut().zip(eig.eigenvalues.iter()) {
                if lambda <= 1e-12 {
                    return Err("singular cluster leverage");
                }
                *v /= if matches!(cov, Crv2) {
                    lambda.sqrt()
                } else {
                    lambda
                };
            }
            Some(eig.eigenvectors * e)
        } else {
            None
        };
        for (u, &p) in block.iter().enumerate() {
            let (i, j, w, mut e) = whiten(p);
            if let Some(v) = &adjusted {
                e = v[u]
            } else if matches!(cov, Hc2 | Hc3 | Crv2 | Crv3) {
                let r = 1. - w * w * (inv[(i, i)] + inv[(j, j)] - 2. * inv[(i, j)]);
                if r <= 1e-12 {
                    return Err("unit leverage");
                }
                e /= if matches!(cov, Hc2 | Crv2) {
                    r.sqrt()
                } else {
                    r
                };
            }
            for t in 1..n {
                let influence = (inv[(t, j)] - inv[(t, i)]) * w * e;
                match cov {
                    Crv1 | Crv2 | Crv3 => score[t] += influence,
                    Hac(_) => calendar[j * n + t] += influence,
                    _ => var[t] += influence * influence,
                }
            }
        }
        if matches!(cov, Crv1 | Crv2 | Crv3) {
            for t in 1..n {
                var[t] += score[t] * score[t]
            }
        }
    }
    if let Hac(k) = cov {
        for t in 1..n {
            for j in 1..n {
                let v = calendar[j * n + t];
                var[t] += v * v;
                for lag in 1..=k.min(j - 1) {
                    var[t] +=
                        2. * (1. - lag as f64 / (k + 1) as f64) * v * calendar[(j - lag) * n + t];
                }
            }
        }
    }
    if var.iter().any(|v| !v.is_finite() || *v < -1e-12) {
        return Err(SINGULAR);
    }
    Ok(Inference {
        index,
        log_se: var
            .into_iter()
            .map(|v| (v.max(0.) * correction).sqrt())
            .collect(),
        pairs: pairs.len(),
        clusters: ranges.len(),
    })
}

/// Resample whole property histories with replacement and refit all stages.
/// The closure must return n positive levels with period zero anchored to 100.
/// A failed draw fails the request instead of conditioning on connectivity.
pub fn bootstrap(
    rows: &[Sale],
    n: usize,
    sample: Sample,
    draws: usize,
    seed: u64,
    fit: impl Fn(&[Pair]) -> Result<Vec<f64>> + Sync,
) -> Result<Inference> {
    let (pairs, ranges) = groups(rows, sample, n)?;
    if draws < 2 {
        return Err(INVALID);
    }
    let estimate = |p: &[Pair]| {
        let x = fit(p)?;
        if x.len() != n || x[0] != 100. || x.iter().any(|v| !positive(*v)) {
            return Err(INVALID);
        }
        Ok(x)
    };
    let index = estimate(&pairs)?;
    let workers = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(draws)
        .min(8);
    let mut replicas = Vec::new();
    replicas.try_reserve_exact(draws).map_err(|_| INVALID)?;
    replicas.resize_with(draws, Vec::new);
    std::thread::scope(|scope| {
        let mut jobs = Vec::new();
        for (batch, chunk) in replicas.chunks_mut(draws.div_ceil(workers)).enumerate() {
            let (ranges, pairs, estimate) = (&ranges, &pairs, &estimate);
            jobs.push(scope.spawn(move || -> Result<()> {
                let mut sample = Vec::with_capacity(pairs.len());
                for (offset, out) in chunk.iter_mut().enumerate() {
                    let id = batch * draws.div_ceil(workers) + offset;
                    let mut rng = mix(seed.wrapping_add(id as u64));
                    sample.clear();
                    for _ in ranges {
                        rng = rng.wrapping_add(0x9e3779b97f4a7c15);
                        let j = ((mix(rng) as u128 * ranges.len() as u128) >> 64) as usize;
                        sample.extend_from_slice(&pairs[ranges[j].clone()]);
                    }
                    *out = estimate(&sample)?;
                }
                Ok(())
            }));
        }
        for j in jobs {
            j.join().map_err(|_| "bootstrap worker failed")??;
        }
        Ok::<_, &'static str>(())
    })?;
    let mut mean = vec![0.; n];
    let mut log_se = vec![0.; n];
    for (i, x) in replicas.iter().enumerate() {
        for t in 1..n {
            let y = x[t].ln();
            let delta = y - mean[t];
            mean[t] += delta / (i + 1) as f64;
            log_se[t] += delta * (y - mean[t]);
        }
    }
    for v in &mut log_se {
        *v = (*v / (draws - 1) as f64).sqrt()
    }
    Ok(Inference {
        index,
        log_se,
        pairs: pairs.len(),
        clusters: ranges.len(),
    })
}

// SplitMix64 finalizer.
fn mix(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}
