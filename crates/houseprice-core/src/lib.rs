//! Price indices for ordered, equally spaced periods. Period zero is the base.
mod inference;
pub use inference::*;
mod input;
pub use input::*;
mod diagnostics;
mod hedonic;
mod repeat;
pub use diagnostics::*;
pub use hedonic::*;
pub use repeat::*;

pub type Result<T> = std::result::Result<T, &'static str>;
const SINGULAR: &str = "unidentified or ill-conditioned model";
const INVALID: &str = "invalid observation or parameter";
fn positive(x: f64) -> bool {
    x.is_finite() && x > 0.
}
fn dimension(n: usize) -> Result<()> {
    if !(2..=4096).contains(&n) {
        Err("expected 2..4096 periods or coefficients")
    } else {
        Ok(())
    }
}
fn levels(b: &[f64]) -> Result<Vec<f64>> {
    let v: Vec<_> = b.iter().map(|x| 100. * x.exp()).collect();
    if v.iter().all(|&x| positive(x)) {
        Ok(v)
    } else {
        Err("index overflow or underflow")
    }
}

#[inline(always)]
fn dot(x: &[f64], y: &[f64]) -> f64 {
    let (xs, xt) = x.as_chunks::<4>();
    let (ys, yt) = y.as_chunks::<4>();
    let mut acc = [0.; 4];
    for (a, b) in xs.iter().zip(ys) {
        for i in 0..4 {
            acc[i] += a[i] * b[i];
        }
    }
    let mut v = (acc[0] + acc[2]) + (acc[1] + acc[3]);
    for (a, b) in xt.iter().zip(yt) {
        v += a * b;
    }
    v
}
/// In-place lower Cholesky. The upper triangle is unused. Store reciprocal diagonals.
fn factor(a: &mut [f64], n: usize, start: usize) -> Result<()> {
    for i in start..n {
        let (prev, tail) = a.split_at_mut(i * n);
        let row = &mut tail[..=i];
        let original = row[i];
        for j in start..i {
            let other = &prev[j * n..=j * n + j];
            row[j] = (row[j] - dot(&row[start..j], &other[start..j])) * other[j];
        }
        let pivot = original - dot(&row[start..i], &row[start..i]);
        if !positive(pivot) || pivot <= original * 1e-13 {
            return Err(SINGULAR);
        }
        row[i] = pivot.sqrt().recip();
    }
    Ok(())
}
fn solve(a: &[f64], x: &mut [f64], start: usize) -> Result<()> {
    let n = x.len();
    for i in start..n {
        x[i] -= dot(&a[i * n + start..i * n + i], &x[start..i]);
        x[i] *= a[i * n + i];
    }
    for i in (start..n).rev() {
        x[i] *= a[i * n + i];
        if !x[i].is_finite() {
            return Err(SINGULAR);
        }
        let v = x[i];
        for (b, c) in x[start..i].iter_mut().zip(&a[i * n + start..i * n + i]) {
            *b -= c * v;
        }
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Purchase,
    Appraisal,
}
#[derive(Clone, Copy, Debug)]
pub struct Sale {
    pub id: u64,
    pub t: usize,
    pub price: f64,
    pub kind: Kind,
}
#[derive(Clone, Copy, Debug)]
pub enum Sample {
    PurchaseOnly,
    AllTransactions,
}
/// Filter before linking. Reject ambiguous property-period ties.
pub fn pairs(rows: &[Sale], sample: Sample) -> Result<Vec<Pair>> {
    link(rows, sample, |_, pair| pair)
}

fn link<T>(rows: &[Sale], sample: Sample, make: impl Fn(u64, Pair) -> T) -> Result<Vec<T>> {
    let mut s: Vec<_> = rows
        .iter()
        .filter(|r| matches!(sample, Sample::AllTransactions) || r.kind == Kind::Purchase)
        .collect();
    if s.iter().any(|r| !positive(r.price)) {
        return Err(INVALID);
    }
    s.sort_unstable_by_key(|r| (r.id, r.t));
    s.windows(2)
        .filter(|p| p[0].id == p[1].id)
        .map(|p| Pair::new(p[0].t, p[0].price, p[1].t, p[1].price).map(|pair| make(p[0].id, pair)))
        .collect()
}
