use houseprice_core::*;
fn close(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-7, "{a} != {b}")
}
fn panel() -> Vec<Pair> {
    include_str!("../../../benchmarks/seattle.csv")
        .lines()
        .map(|line| {
            let mut s = line.split(',');
            Pair::new(
                s.next().unwrap().parse().unwrap(),
                s.next().unwrap().parse().unwrap(),
                s.next().unwrap().parse().unwrap(),
                s.next().unwrap().parse().unwrap(),
            )
            .unwrap()
        })
        .collect()
}
fn homes() -> Vec<Home> {
    include_str!("../../../benchmarks/homes.csv")
        .lines()
        .map(|line| {
            let f: Vec<_> = line.split(',').collect();
            Home {
                sale: Sale {
                    id: f[0].parse().unwrap(),
                    t: f[1].parse().unwrap(),
                    price: f[2].parse().unwrap(),
                    kind: Kind::Purchase,
                },
                xy: [f[4].parse().unwrap(), f[5].parse().unwrap()],
                features: vec![f[6].parse().unwrap()],
            }
        })
        .collect()
}
#[test]
fn linking_filters_before_sorting() {
    let make = |t, kind| Sale {
        id: 1,
        t,
        kind,
        price: 100. + t as f64,
    };
    let mut r = [
        make(2, Kind::Purchase),
        make(0, Kind::Purchase),
        make(1, Kind::Appraisal),
    ];
    assert_eq!(
        pairs(&r, Sample::PurchaseOnly).unwrap()[0].endpoints(),
        (0, 100., 2, 102.)
    );
    assert_eq!(pairs(&r, Sample::AllTransactions).unwrap().len(), 2);
    close(fhfa(&r, 3, Sample::AllTransactions).unwrap().index[1], 101.);
    assert!(fhfa(&r, 3, Sample::PurchaseOnly).is_err());
    r[2].t = 0;
    assert!(pairs(&r, Sample::AllTransactions).is_err());
}
#[test]
fn one_interval_means() {
    let r = [
        Pair::new(0, 100., 1, 110.).unwrap(),
        Pair::new(0, 200., 1, 300.).unwrap(),
    ];
    close(bmn(&r, 2).unwrap()[1], 100. * (1.1f64 * 1.5).sqrt());
    close(weighted(&r, 2, Model::Arithmetic).unwrap().index[1], 130.);
    close(
        weighted(&r, 2, Model::ValueWeighted).unwrap().index[1],
        410. / 3.,
    );
    assert_eq!(
        weighted(&r, 2, Model::Fhfa).unwrap().variance[1..],
        [0., 0.]
    );
}
#[test]
fn rejects_invalid_and_disconnected() {
    for p in [f64::NAN, f64::INFINITY, 0., -1.] {
        assert!(Pair::new(0, p, 1, 2.).is_err());
    }
    let r = Pair::new(1, 1., 2, 2.).unwrap();
    assert!(bmn(&[r, r], 3).is_err());
    assert!(bmn(&[r], 2).is_err());
    assert!(Bmn::new(&[], usize::MAX).is_err());
    assert!(quantile(&panel(), 28, 1., 1e-8, 50).is_err());
    assert!(quantile(&panel(), 28, 0.5, 1e-8, 1).is_err());
}
#[test]
fn quantile_order_statistics() {
    let r: Vec<_> = (1..=5)
        .map(|i| Pair::new(0, 100., 1, 100. + i as f64).unwrap())
        .collect();
    for (q, v) in [(0.1, 101.), (0.5, 103.), (0.9, 105.)] {
        close(quantile(&r, 2, q, 1e-10, 100).unwrap()[1], v);
    }
}
#[test]
fn numeraire_invariance() {
    let r = panel();
    let scaled: Vec<_> = r
        .iter()
        .map(|z| {
            let (i, p, j, q) = z.endpoints();
            Pair::new(i, p * 100., j, q * 100.).unwrap()
        })
        .collect();
    for model in [
        Model::Geometric,
        Model::Fhfa,
        Model::Arithmetic,
        Model::ValueWeighted,
    ] {
        let a = weighted(&r, 28, model).unwrap();
        let b = weighted(&scaled, 28, model).unwrap();
        close(a.index[0], 100.);
        for (u, v) in a.index.iter().zip(b.index) {
            close(*u, v);
        }
    }
}
#[test]
fn revision_and_volatility() {
    let x = bmn(&panel(), 28).unwrap();
    let prev: Vec<_> = panel()
        .into_iter()
        .filter(|r| r.endpoints().2 < 24)
        .collect();
    let old = bmn(&prev, 24).unwrap();
    let changes = revisions(&old, &x).unwrap();
    assert_eq!(changes.count, 24);
    assert!(changes.mae > 0.);
    close(
        revisions(&old, &old.iter().map(|v| 2. * v).collect::<Vec<_>>())
            .unwrap()
            .rmse,
        0.,
    );
    close(
        volatility(&[100., 200., 100.], 4.).unwrap(),
        2f64.ln() * 8f64.sqrt(),
    );
    assert!(volatility(&[1., 2.], 4.).is_err());
}
#[test]
fn spatial_reuse_and_rank() {
    let mut h = homes();
    let mut grid = Spatial::new(&h, 7).unwrap();
    let x = h[0].xy;
    let a = grid.fit(x, 0.05).unwrap();
    assert!(grid.fit([0., 0.], 0.01).is_err());
    assert_eq!(grid.fit(x, 0.05).unwrap().index, a.index);
    assert!(a.predict(7, &[1.]).is_err());
    for r in &mut h {
        r.features.push(1.)
    }
    assert!(Spatial::new(&h, 7).unwrap().fit(x, 1.).is_err());
}
#[test]
fn hybrid_covariance_fit() {
    let mut h = homes();
    let (a, c) = hybrid_fgls(&h, 7).unwrap();
    assert!(c.quality >= 0. && c.noise > 0. && c.walk >= 0.);
    h.reverse();
    assert_eq!(a.index, hybrid(&h, 7, c).unwrap().index);
    h.push(h[0].clone());
    assert!(hybrid(&h, 7, c).is_err());
}
#[test]
fn no_future_price_leakage() {
    let mut h = homes();
    let a = backtest(&h, 6, 0.2).unwrap();
    for r in &mut h {
        if r.sale.t == 6 {
            r.sale.price *= 2.
        }
    }
    let b = backtest(&h, 6, 0.2).unwrap();
    close(a.log_errors.bias - b.log_errors.bias, 2f64.ln());
    assert_eq!(a.log_errors.count, 51);
    assert!(backtest(&h, 7, 0.2).is_err());
}

#[test]
fn panel_formats_and_complete_cases() {
    let csv=b"id,period,price,kind,x,y,size\r\n1,0,\"100\",P,1,2,3\r\n1,1,115,P,1,2,NA\r\n2,1,NaN,P,2,3,4";
    let p = read_panel(&csv[..], 2, false).unwrap();
    assert_eq!((p.sales.len(), p.dropped), (2, 1));
    let h = read_panel(&csv[..], 2, true).unwrap();
    assert_eq!((h.homes.len(), h.dropped), (1, 2));
    let json = br#" [
      {"price":100,"id":"1","period":0,"kind":"P","x":1,"y":2,"features":[3]},
      {"price":null,"id":2,"period":0,"kind":"A"}
    ]"#;
    let j = read_panel(&json[..], 2, true).unwrap();
    assert_eq!((j.homes.len(), j.dropped), (1, 1));
    assert_eq!(j.homes[0].features, h.homes[0].features);
    for bad in [
        "1,1,inf,P",
        "1,2,10,P",
        "id,price,period,kind",
        "1,0,10,S",
        "1,0,10,P\n1,1,10",
        "[1]",
    ] {
        assert!(read_panel(bad.as_bytes(), 2, false).is_err());
    }
}

#[test]
fn grouped_sums_and_padded_residuals() {
    let p = panel();
    let mut work = Grouped::new(&p, 28).unwrap();
    let expected = bmn(&p, 28).unwrap();
    for (&x, y) in work.logs().unwrap().iter().zip(expected) {
        close(x, (y / 100.).ln())
    }
    for m in [Model::Fhfa, Model::Geometric] {
        let expected = weighted(&p, 28, m).unwrap().index;
        for (&x, y) in work.wrs_logs(m).unwrap().iter().zip(expected) {
            close(x, (y / 100.).ln())
        }
    }
    assert!(work.wrs_logs(Model::Arithmetic).is_err());
    assert!(Grouped::new(&p, 27).is_err());
}

#[test]
fn svd_retains_identified_periods() {
    let mut h = homes();
    let x = h[0].xy;
    let local = Spatial::new(&h, 7).unwrap().fit(x, 0.1).unwrap();
    let pooled = hybrid_fgls(&h, 7).unwrap().0;
    for r in &mut h {
        r.features.push(r.features[0] * 2.)
    }
    let alt = Spatial::new(&h, 7).unwrap().fit(x, 0.1).unwrap();
    let duplicate = hybrid_fgls(&h, 7).unwrap().0;
    for i in 0..7 {
        close(alt.index[i], local.index[i]);
        close(duplicate.index[i], pooled.index[i]);
    }
    for r in &mut h {
        r.features.push(f64::from(r.sale.t == 3))
    }
    assert!(Spatial::new(&h, 7).unwrap().fit(x, 0.1).is_err());
}

#[test]
fn inference_guardrails_and_reproducible_resampling() {
    let sample = Sample::PurchaseOnly;
    let mut rows = Vec::new();
    for id in 1..=12 {
        for t in 0..3 {
            rows.push(Sale {
                id,
                t,
                price: 100. + (id as f64) * (t as f64),
                kind: Kind::Purchase,
            })
        }
    }
    let run = |seed| {
        bootstrap(&rows, 3, sample, 50, seed, |p| bmn(p, 3))
            .unwrap()
            .log_se
    };
    assert_eq!(run(123), run(123));
    assert_ne!(run(123), run(124));
    assert_eq!(run(123)[0], 0.);
    assert!(bootstrap(&rows, 3, sample, 1, 123, |p| bmn(p, 3)).is_err());
    assert!(inference(&rows, 3, sample, None, Covariance::Hac(2)).is_err());
    assert!(inference(&rows, 3, sample, Some(Model::Arithmetic), Covariance::Hc0).is_err());
    let mut bridge = rows.clone();
    bridge.retain(|s| s.t < 2 || s.id == 1);
    assert!(inference(&bridge, 3, sample, None, Covariance::Crv2).is_err());
    assert!(inference(&bridge, 3, sample, None, Covariance::Hc3).is_err());
    assert!(bootstrap(&bridge, 3, sample, 100, 42, |p| bmn(p, 3)).is_err());
}

#[test]
fn revisions_avoid_extreme_ratio_overflow() {
    let x = [1e-300, 1e300];
    assert_eq!(revisions(&x, &x).unwrap().rmse, 0.);
}
