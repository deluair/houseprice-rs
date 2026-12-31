use super::*;
#[derive(Clone, Copy, Debug)]
pub struct Pair {
    a: usize,
    b: usize,
    p: f64,
    q: f64,
    y: f64,
}
impl Pair {
    pub fn new(a: usize, p: f64, b: usize, q: f64) -> Result<Self> {
        if a >= b || !positive(p) || !positive(q) || !positive(q / p) {
            return Err(INVALID);
        }
        Ok(Self {
            a,
            b,
            p,
            q,
            y: (q / p).ln(),
        })
    }
    pub fn endpoints(self) -> (usize, f64, usize, f64) {
        (self.a, self.p, self.b, self.q)
    }
    fn gap(self) -> f64 {
        (self.b - self.a) as f64
    }
}
/// Reusable BMN workspace for a fixed panel, including the anchored system.
pub struct Bmn<'a> {
    rows: &'a [Pair],
    a: Vec<f64>,
    x: Vec<f64>,
}
impl<'a> Bmn<'a> {
    pub fn new(rows: &'a [Pair], n: usize) -> Result<Self> {
        dimension(n)?;
        if rows.len() < n - 1 || rows.iter().any(|r| r.b >= n) {
            return Err(INVALID);
        }
        Ok(Self {
            rows,
            a: vec![0.; n * n],
            x: vec![0.; n],
        })
    }
    fn fit(&mut self, w: impl Fn(&Pair) -> f64) -> Result<&[f64]> {
        let n = self.x.len();
        let (a, x) = (&mut self.a, &mut self.x);
        a.fill(0.);
        x.fill(0.);
        for r in self.rows {
            let (i, j) = (r.a, r.b);
            let z = w(r);
            a[i * n + i] += z;
            a[j * n + j] += z;
            a[j * n + i] -= z;
            x[i] -= z * r.y;
            x[j] += z * r.y;
        }
        x[0] = 0.;
        factor(a, n, 1)?;
        solve(a, x, 1)?;
        Ok(x)
    }
    /// Rebuild and solve in place. Returns log levels with base zero.
    pub fn logs(&mut self) -> Result<&[f64]> {
        self.fit(|_| 1.)
    }
}
pub fn bmn(rows: &[Pair], n: usize) -> Result<Vec<f64>> {
    levels(Bmn::new(rows, n)?.logs()?)
}

#[derive(Clone, Copy, Debug)]
pub enum Model {
    Geometric,
    Arithmetic,
    ValueWeighted,
    Fhfa,
}
#[derive(Debug)]
pub struct Weighted {
    pub index: Vec<f64>,
    pub variance: [f64; 3],
    pub floor: f64,
}
pub fn fhfa(rows: &[Sale], n: usize, sample: Sample) -> Result<Weighted> {
    weighted(&pairs(rows, sample)?, n, Model::Fhfa)
}
/// FGLS with linear (Case–Shiller) or quadratic (FHFA) interval variance.
/// Fall back to lower degree when observed durations cannot identify the slope.
pub fn weighted(rows: &[Pair], n: usize, model: Model) -> Result<Weighted> {
    let mut work = Bmn::new(rows, n)?;
    let x = work.logs()?;
    let mut m = [0.; 9];
    let mut rhs = [0.; 3];
    for r in rows {
        let h = r.gap() / n as f64;
        let z = [1., h, h * h];
        let e = r.y - x[r.b] + x[r.a];
        for i in 0..3 {
            rhs[i] += z[i] * e * e;
            for j in 0..=i {
                m[i * 3 + j] += z[i] * z[j]
            }
        }
    }
    let (variance, floor) = duration(m, rhs, n, model)?;
    let [c, l, s] = variance;
    let weight = |r: &Pair| {
        let h = r.gap();
        floor / (c + h * (l + h * s)).max(floor)
    };
    let index = match model {
        Model::Geometric | Model::Fhfa => levels(work.fit(weight)?)?,
        _ => {
            // D' W P u = 0 except at base. P has entries -p,+q, u is reciprocal price level.
            let a = &mut work.a;
            let x = &mut work.x;
            a.fill(0.);
            x.fill(0.);
            x[0] = 1.;
            for r in rows {
                let (i, j) = (r.a, r.b);
                let w = weight(r);
                let (p, q) = if matches!(model, Model::Arithmetic) {
                    (w, w * (r.q / r.p))
                } else {
                    (w * r.p, w * r.q)
                };
                a[i * n + i] += p;
                a[i * n + j] -= q;
                a[j * n + i] -= p;
                a[j * n + j] += q;
            }
            for i in 1..n {
                x[i] = -a[i * n]
            }
            // Pivoted elimination on the nonsymmetric IV system.
            for k in 1..n {
                let mut best = k;
                for i in k + 1..n {
                    if a[i * n + k].abs() > a[best * n + k].abs() {
                        best = i
                    }
                }
                for j in k..n {
                    a.swap(best * n + j, k * n + j)
                }
                x.swap(k, best);
                let pivot = a[k * n + k];
                if !positive(pivot.abs()) {
                    return Err(SINGULAR);
                }
                for i in k + 1..n {
                    let f = a[i * n + k] / pivot;
                    for j in k + 1..n {
                        a[i * n + j] -= f * a[k * n + j]
                    }
                    x[i] -= f * x[k]
                }
            }
            for i in (1..n).rev() {
                for j in i + 1..n {
                    x[i] -= a[i * n + j] * x[j]
                }
                x[i] /= a[i * n + i];
            }
            for v in x.iter_mut() {
                *v = 100. / *v;
                if !positive(*v) {
                    return Err(SINGULAR);
                }
            }
            x.clone()
        }
    };
    Ok(Weighted {
        index,
        variance,
        floor,
    })
}

/// Primal-dual interior point fit for the check loss on log returns.
/// Split each residual into u-v and enforce tau-1 < lambda < tau.
/// Eliminating the four slack directions gives a weighted graph Laplacian.
pub fn quantile(
    rows: &[Pair],
    n: usize,
    tau: f64,
    tol: f64,
    iterations: usize,
) -> Result<Vec<f64>> {
    if !positive(tau) || tau >= 1. || !positive(tol) || 1. - tau == 1. {
        return Err(INVALID);
    }
    let mut work = Bmn::new(rows, n)?;
    let mut x = work.logs()?.to_vec();
    let mut state: Vec<_> = rows
        .iter()
        .map(|r| {
            let e = r.y - x[r.b] + x[r.a];
            (
                e.max(0.) + 0.1,
                (-e).max(0.) + 0.1,
                1. - tau,
                tau,
                0.,
                0.,
                0.,
            )
        })
        .collect();
    let a = &mut work.a;
    let dx = &mut work.x;
    for _ in 0..iterations {
        let gap = state
            .iter()
            .map(|&(u, v, lo, hi, _, _, _)| u * hi + v * lo)
            .sum::<f64>();
        if gap <= tol {
            dx.fill(0.);
            for (r, &(_, _, _, hi, _, _, _)) in rows.iter().zip(&state) {
                dx[r.a] -= tau - hi;
                dx[r.b] += tau - hi;
            }
            if dx[1..]
                .iter()
                .any(|v| !v.is_finite() || v.abs() > tol.max(1e-8))
            {
                return Err("quantile dual feasibility lost");
            }
            return levels(&x);
        }
        let mu = 0.1 * gap / (2. * rows.len() as f64);
        a.fill(0.);
        dx.fill(0.);
        for (r, &(u, v, lo, hi, _, _, _)) in rows.iter().zip(&state) {
            let (i, j) = (r.a, r.b);
            let l = tau - hi;
            let w = 1. / (u / hi + v / lo);
            let rhs = l + w * (r.y - x[j] + x[i] - mu / hi + mu / lo);
            a[i * n + i] += w;
            a[j * n + j] += w;
            a[j * n + i] -= w;
            dx[i] -= rhs;
            dx[j] += rhs;
        }
        dx[0] = 0.;
        // Stabilize Newton directions on flat faces of the check loss.
        for i in 1..n {
            a[i * n + i] *= 1. + 1e-12;
        }
        factor(a, n, 1)?;
        solve(a, dx, 1)?;
        let (mut primal, mut dual) = (1f64, 1f64);
        for (r, (u, v, low, high, du, dv, dl)) in rows.iter().zip(&mut state) {
            let (lo, hi) = (*low, *high);
            let e = r.y - x[r.b] + x[r.a] - dx[r.b] + dx[r.a];
            *dl = (e - mu / hi + mu / lo) / (*u / hi + *v / lo);
            *du = (mu + *u * *dl) / hi - *u;
            *dv = (mu - *v * *dl) / lo - *v;
            if *du < 0. {
                primal = primal.min(-0.995 * *u / *du)
            }
            if *dv < 0. {
                primal = primal.min(-0.995 * *v / *dv)
            }
            if *dl < 0. {
                dual = dual.min(-0.995 * lo / *dl)
            }
            if *dl > 0. {
                dual = dual.min(0.995 * hi / *dl)
            }
        }
        for (xi, d) in x.iter_mut().zip(dx.iter()) {
            *xi += primal * d
        }
        for (u, v, lo, hi, du, dv, dl) in &mut state {
            *u += primal * *du;
            *v += primal * *dv;
            *lo += dual * *dl;
            *hi -= dual * *dl;
        }
    }
    Err("quantile iteration limit exceeded")
}

fn duration(m: [f64; 9], rhs: [f64; 3], n: usize, model: Model) -> Result<([f64; 3], f64)> {
    let floor = (rhs[0] / m[0] * 1e-6).max(1e-14);
    let mut d = if matches!(model, Model::Fhfa) { 3 } else { 2 };
    let variance = loop {
        let mut a = m;
        let mut v = rhs;
        for i in 0..d {
            for j in 0..=i {
                a[i * d + j] = m[i * 3 + j]
            }
        }
        if factor(&mut a, d, 0).is_ok() {
            solve(&a, &mut v[..d], 0)?;
            v[d..].fill(0.);
            break [v[0], v[1] / n as f64, v[2] / (n * n) as f64];
        }
        if d == 1 {
            return Err(SINGULAR);
        }
        d -= 1;
    };
    Ok((variance, floor))
}

/// A block shares both endpoints, hence also fitted change and WRS weight.
struct Block {
    i: usize,
    j: usize,
    range: std::ops::Range<usize>,
    count: usize,
    sum: f64,
}

/// Reusable SoA workspace. Sorting and packing happen once. Each call
/// reduces every log return again, without storing an N by T design.
pub struct Grouped {
    blocks: Vec<Block>,
    y: Vec<[f64; 16]>,
    gram: Vec<f64>,
    beta: Vec<f64>,
}

#[inline(always)]
fn reduce<const SQUARE: bool>(chunks: &[[f64; 16]], count: usize, change: f64) -> f64 {
    let add = |a: f64, v: f64| {
        if SQUARE {
            let e = v - change;
            e.mul_add(e, a)
        } else {
            a + v
        }
    };
    // Zero padding is neutral only in the first pass.
    let (chunks, tail) = if SQUARE && !count.is_multiple_of(16) {
        (&chunks[..count / 16], &chunks[count / 16][..count % 16])
    } else {
        (chunks, &[][..])
    };
    let mut acc = [0.; 16];
    for chunk in chunks {
        for i in 0..16 {
            acc[i] = add(acc[i], chunk[i]);
        }
    }
    for i in 0..8 {
        acc[i] += acc[i + 8];
    }
    for i in 0..4 {
        acc[i] += acc[i + 4];
    }
    for i in 0..2 {
        acc[i] += acc[i + 2];
    }
    acc[0] += acc[1];
    tail.iter().fold(acc[0], |a, &v| add(a, v))
}

impl Grouped {
    pub fn new(rows: &[Pair], n: usize) -> Result<Self> {
        dimension(n)?;
        if rows.len() < n - 1 || rows.iter().any(|r| r.b >= n) {
            return Err(INVALID);
        }
        let mut sorted: Vec<_> = rows.iter().collect();
        sorted.sort_by_key(|r| (r.a, r.b));
        let mut blocks = Vec::new();
        let mut y = Vec::with_capacity(rows.len().div_ceil(16));
        for group in sorted.chunk_by(|a, b| a.a == b.a && a.b == b.b) {
            let start = y.len();
            for chunk in group.chunks(16) {
                let mut tile = [0.; 16];
                for (v, r) in tile.iter_mut().zip(chunk) {
                    *v = r.y
                }
                y.push(tile);
            }
            blocks.push(Block {
                i: group[0].a,
                j: group[0].b,
                range: start..y.len(),
                count: group.len(),
                sum: 0.,
            });
        }
        Ok(Self {
            blocks,
            y,
            gram: vec![0.; n * n],
            beta: vec![0.; n],
        })
    }

    fn fit(&mut self, weight: impl Fn(f64) -> f64) -> Result<()> {
        let n = self.beta.len();
        let (a, x) = (&mut self.gram, &mut self.beta);
        a.fill(0.);
        x.fill(0.);
        for block in &self.blocks {
            let (i, j) = (block.i, block.j);
            let w = weight((j - i) as f64);
            let total = w * block.count as f64;
            a[i * n + i] += total;
            a[j * n + j] += total;
            a[j * n + i] -= total;
            x[i] -= w * block.sum;
            x[j] += w * block.sum;
        }
        x[0] = 0.;
        factor(a, n, 1)?;
        solve(a, x, 1)
    }
    pub fn logs(&mut self) -> Result<&[f64]> {
        for b in &mut self.blocks {
            b.sum = reduce::<false>(&self.y[b.range.clone()], b.count, 0.);
        }
        self.fit(|_| 1.)?;
        Ok(&self.beta)
    }
    /// All three stages, including a second pass over centered residuals.
    pub fn wrs_logs(&mut self, model: Model) -> Result<&[f64]> {
        if !matches!(model, Model::Geometric | Model::Fhfa) {
            return Err(INVALID);
        }
        self.logs()?;
        let n = self.beta.len();
        let mut m = [0.; 9];
        let mut rhs = [0.; 3];
        for b in &self.blocks {
            let change = self.beta[b.j] - self.beta[b.i];
            let ss = reduce::<true>(&self.y[b.range.clone()], b.count, change);
            let h = (b.j - b.i) as f64 / n as f64;
            let z = [1., h, h * h];
            for i in 0..3 {
                rhs[i] += z[i] * ss;
                for j in 0..=i {
                    m[i * 3 + j] += z[i] * z[j] * b.count as f64
                }
            }
        }
        let ([c, l, s], floor) = duration(m, rhs, n, model)?;
        self.fit(|h| floor / (c + h * (l + h * s)).max(floor))?;
        Ok(&self.beta)
    }
}
