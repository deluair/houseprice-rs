use super::*;
/// Coordinates must share a projected metric and units with the bandwidth.
#[derive(Clone, Debug)]
pub struct Home {
    pub sale: Sale,
    pub xy: [f64; 2],
    pub features: Vec<f64>,
}
#[derive(Debug)]
pub struct Hedonic {
    pub index: Vec<f64>,
    pub intercept: f64,
    pub slopes: Vec<f64>,
}
impl Hedonic {
    pub fn predict(&self, t: usize, features: &[f64]) -> Result<f64> {
        if features.len() != self.slopes.len() {
            return Err(INVALID);
        }
        let y = self.intercept
            + self
                .slopes
                .iter()
                .zip(features)
                .map(|(a, b)| a * b)
                .sum::<f64>();
        let p = y.exp() * (self.index.get(t).ok_or(INVALID)? / 100.);
        if positive(p) {
            Ok(p)
        } else {
            Err(INVALID)
        }
    }
}
fn validate(rows: &[Home], n: usize) -> Result<usize> {
    let k = rows.first().ok_or(INVALID)?.features.len();
    dimension(n)?;
    dimension(n.checked_add(k).ok_or(INVALID)?)?;
    if rows.iter().any(|r| {
        r.sale.t >= n
            || !positive(r.sale.price)
            || r.features.len() != k
            || r.features.iter().chain(&r.xy).any(|x| !x.is_finite())
    }) {
        return Err(INVALID);
    }
    Ok(n + k)
}
struct Regression {
    a: Vec<f64>,
    b: Vec<f64>,
    z: Vec<f64>,
    design: Option<Vec<f64>>,
}
impl Regression {
    fn new(d: usize) -> Self {
        Self {
            a: vec![0.; d * d],
            b: vec![0.; d],
            z: vec![0.; d],
            design: None,
        }
    }
    fn row(&mut self, r: &Home, n: usize) {
        self.z[..n].fill(0.);
        self.z[r.sale.t] = 1.;
        self.z[n..].copy_from_slice(&r.features);
    }
    fn add(&mut self, w: f64, y: f64) {
        if let Some(rows) = &mut self.design {
            let s = w.sqrt();
            rows.extend(self.z.iter().map(|x| x * s));
            rows.push(s * y);
            return;
        }
        let d = self.b.len();
        for (i, &v) in self.z.iter().enumerate() {
            if v == 0. {
                continue;
            }
            let f = v * w;
            self.b[i] += f * y;
            for j in 0..=i {
                self.a[i * d + j] += f * self.z[j]
            }
        }
    }
    // A local row has exactly one time indicator. Touch only that
    // diagonal, its feature cross terms and the feature block.
    fn local(&mut self, r: &Home, n: usize, w: f64) {
        if self.design.is_some() {
            self.row(r, n);
            self.add(w, r.sale.price.ln());
            return;
        }
        let t = r.sale.t;
        let y = r.sale.price.ln();
        let d = self.b.len();
        self.a[t * d + t] += w;
        self.b[t] += w * y;
        for (j, &x) in r.features.iter().enumerate() {
            let i = n + j;
            let f = x * w;
            self.b[i] += f * y;
            self.a[i * d + t] += f;
            for (k, &v) in r.features[..=j].iter().enumerate() {
                self.a[i * d + n + k] += f * v;
            }
        }
    }
    // Replay the rectangular design only on weak pivots. Scaling before
    // the SVD makes rank decisions independent of feature units.
    fn solve(&mut self, n: usize, replay: impl FnOnce(&mut Self) -> Result<()>) -> Result<()> {
        let d = self.b.len();
        if factor(&mut self.a, d, 0).is_ok() {
            return solve(&self.a, &mut self.b, 0);
        }
        use nalgebra::{DMatrix, DVector};
        self.design = Some(Vec::new());
        let result = replay(self);
        let rows = self.design.take().unwrap();
        result?;
        let m = rows.len() / (d + 1);
        if m < n {
            return Err(SINGULAR);
        }
        let mut x = DMatrix::from_fn(m, d, |i, j| rows[i * (d + 1) + j]);
        let y = DVector::from_fn(m, |i, _| rows[i * (d + 1) + d]);
        let mut scales = Vec::with_capacity(d);
        for mut col in x.column_iter_mut() {
            let scale = col.norm();
            if !scale.is_finite() {
                return Err(INVALID);
            }
            let scale = if scale == 0. { 1. } else { scale };
            col /= scale;
            scales.push(scale);
        }
        let svd = nalgebra::linalg::SVD::try_new(x, true, true, f64::EPSILON * 5., 1000)
            .ok_or(SINGULAR)?;
        let tol = svd.singular_values[0] * f64::EPSILON * m.max(d) as f64 * 10.;
        let rank = svd.singular_values.iter().filter(|v| **v > tol).count();
        // Each time indicator must lie in the retained row space, even
        // for wide designs whose thin SVD omits some null directions.
        let vt = svd.v_t.as_ref().ok_or(SINGULAR)?;
        if (0..n).any(|i| vt.column(i).rows(0, rank).norm_squared() < 1. - 1e-10) {
            return Err(SINGULAR);
        }
        let coef = svd.solve(&y, tol).map_err(|_| SINGULAR)?;
        for j in 0..d {
            self.b[j] = coef[j] / scales[j];
            if !self.b[j].is_finite() {
                return Err(SINGULAR);
            }
        }
        Ok(())
    }
    fn output(&self, n: usize) -> Result<Hedonic> {
        let intercept = self.b[0];
        let mut index = self.b[..n].to_vec();
        for x in &mut index {
            *x -= intercept
        }
        Ok(Hedonic {
            index: levels(&index)?,
            intercept,
            slopes: self.b[n..].to_vec(),
        })
    }
}
/// Reuse the x-coordinate ordering and regression buffers across locations.
pub struct Spatial<'a> {
    rows: Vec<&'a Home>,
    n: usize,
    reg: Regression,
}
impl<'a> Spatial<'a> {
    pub fn new(rows: &'a [Home], n: usize) -> Result<Self> {
        let d = validate(rows, n)?;
        let mut rows: Vec<_> = rows.iter().collect();
        rows.sort_unstable_by(|a, b| a.xy[0].total_cmp(&b.xy[0]));
        Ok(Self {
            rows,
            n,
            reg: Regression::new(d),
        })
    }
    pub fn fit(&mut self, xy: [f64; 2], radius: f64) -> Result<Hedonic> {
        self.local_solve(xy, radius)?;
        self.reg.output(self.n)
    }
    /// Refit at a query point and predict without allocating a fitted curve.
    pub fn predict(
        &mut self,
        xy: [f64; 2],
        radius: f64,
        t: usize,
        features: &[f64],
    ) -> Result<f64> {
        if t >= self.n || features.len() != self.reg.b.len() - self.n {
            return Err(INVALID);
        }
        self.local_solve(xy, radius)?;
        let p = (self.reg.b[t] + dot(&self.reg.b[self.n..], features)).exp();
        if positive(p) {
            Ok(p)
        } else {
            Err(INVALID)
        }
    }
    fn local_solve(&mut self, [x, y]: [f64; 2], radius: f64) -> Result<()> {
        if !positive(radius) || !x.is_finite() || !y.is_finite() {
            return Err(INVALID);
        }
        let lo = self.rows.partition_point(|r| r.xy[0] < x - radius);
        let hi = self.rows.partition_point(|r| r.xy[0] <= x + radius);
        let reg = &mut self.reg;
        reg.a.fill(0.);
        reg.b.fill(0.);
        let accumulate = |reg: &mut Regression| {
            for r in &self.rows[lo..hi] {
                let u = (r.xy[0] - x) / radius;
                let v = (r.xy[1] - y) / radius;
                let w = 1. - u * u - v * v;
                if w > 0. {
                    reg.local(r, self.n, w * w)
                }
            }
            Ok(())
        };
        accumulate(reg)?;
        reg.solve(self.n, accumulate)
    }
}
/// Variances of permanent quality, per-period innovations and sale noise.
#[derive(Clone, Copy, Debug)]
pub struct Components {
    pub quality: f64,
    pub walk: f64,
    pub noise: f64,
}
/// GLS via sequential whitening of each property's levels and differences.
/// Cov(e_it,e_is) = quality + walk * min(t,s) + noise * 1[t=s].
pub fn hybrid(rows: &[Home], n: usize, c: Components) -> Result<Hedonic> {
    let d = validate(rows, n)?;
    if !positive(c.noise)
        || ![c.walk, c.quality]
            .iter()
            .all(|v| v.is_finite() && *v >= 0.)
    {
        return Err(INVALID);
    }
    let mut sorted: Vec<_> = rows.iter().collect();
    sorted.sort_unstable_by_key(|r| (r.sale.id, r.sale.t));
    let mut reg = Regression::new(d);
    let accumulate = |reg: &mut Regression| {
        let mut mean = vec![0.; d];
        let mut price = 0.;
        let mut var = 0.;
        let mut last = None;
        for r in &sorted {
            let Sale { id, t, .. } = r.sale;
            match last {
                Some((i, s)) if i == id => {
                    if t == s {
                        return Err(INVALID);
                    }
                    var += c.walk * (t - s) as f64;
                }
                _ => {
                    mean.fill(0.);
                    price = 0.;
                    var = c.quality + c.walk * t as f64;
                }
            }
            last = Some((id, t));
            let total = var + c.noise;
            if !positive(total) {
                return Err(INVALID);
            }
            let gain = var / total;
            reg.row(r, n);
            for (v, m) in reg.z.iter_mut().zip(&mut mean) {
                *v -= *m;
                *m += gain * *v;
            }
            let e = r.sale.price.ln() - price;
            reg.add(1. / total, e);
            price += gain * e;
            var = gain * c.noise;
        }
        Ok(())
    };
    accumulate(&mut reg)?;
    reg.solve(n, accumulate)?;
    reg.output(n)
}

/// Feasible GLS. Fit the covariance components to pooled OLS residual
/// products on the diagonal and between consecutive observations per property.
pub fn hybrid_fgls(rows: &[Home], n: usize) -> Result<(Hedonic, Components)> {
    let d = validate(rows, n)?;
    let mut reg = Regression::new(d);
    let accumulate = |reg: &mut Regression| {
        for r in rows {
            reg.row(r, n);
            reg.add(1., r.sale.price.ln())
        }
        Ok(())
    };
    accumulate(&mut reg)?;
    reg.solve(n, accumulate)?;
    let ols = reg.output(n)?;
    let mut sorted: Vec<_> = rows.iter().collect();
    sorted.sort_unstable_by_key(|r| (r.sale.id, r.sale.t));
    let mut gram = [0.; 9];
    let mut rhs = [0.; 3];
    let mut add = |z: [f64; 3], y: f64| {
        for i in 0..3 {
            rhs[i] += z[i] * y;
            for j in 0..3 {
                gram[3 * i + j] += z[i] * z[j];
            }
        }
    };
    let mut prev = None;
    for r in sorted {
        let Sale { id, t, price, .. } = r.sale;
        let e = price.ln() - ols.predict(t, &r.features)?.ln();
        add([1., t as f64, 1.], e * e);
        if let Some((i, s, v)) = prev {
            if i == id {
                if t == s {
                    return Err(INVALID);
                }
                add([1., s as f64, 0.], e * v);
            }
        }
        prev = Some((id, t, e));
    }
    factor(&mut gram.clone(), 3, 0)?;
    // Enumerate faces of the nonnegative orthant. On each face the
    // least-squares reduction is the dot product of coefficients and RHS.
    let mut best = 0.;
    let mut fitted = [0.; 3];
    for mask in 1..8 {
        let mut a = gram;
        let mut b = rhs;
        for i in 0..3 {
            if mask & (1 << i) == 0 {
                for j in 0..3 {
                    a[3 * i + j] = 0.;
                    a[3 * j + i] = 0.;
                }
                a[3 * i + i] = 1.;
                b[i] = 0.;
            }
        }
        factor(&mut a, 3, 0)?;
        solve(&a, &mut b, 0)?;
        let score = dot(&rhs, &b);
        if b.iter().all(|&x| x >= 0.) && score > best {
            best = score;
            fitted = b;
        }
    }
    let c = Components {
        quality: fitted[0],
        walk: fitted[1],
        noise: fitted[2].max(1e-12),
    };
    Ok((hybrid(rows, n, c)?, c))
}
