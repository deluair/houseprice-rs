use houseprice_core::*;
use std::io::{self, BufRead};
type Fallible<T> = std::result::Result<T, Box<dyn std::error::Error>>;
fn main() -> Fallible<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let arg = |i: usize| {
        args.get(i)
            .map(String::as_str)
            .ok_or("expected METHOD PERIODS [parameters] < panel.csv")
    };
    let method = arg(0)?;
    let n = arg(1)?.parse()?;
    let num = |i| -> Fallible<f64> { Ok(arg(i)?.parse()?) };
    let count = match method {
        "bmn" | "cs" | "arithmetic" | "value" | "purchase" | "all" | "fgls" => 2,
        "quantile" => 3,
        "spatial" | "hybrid" => 5,
        "backtest" => 4,
        _ => return Err("unknown method".into()),
    };
    if args.len() != count {
        return Err("wrong parameter count".into());
    }
    let hed = matches!(method, "spatial" | "hybrid" | "backtest" | "fgls");
    let mut homes = Vec::new();
    let mut sales = Vec::new();
    for (i, line) in io::stdin().lock().lines().enumerate() {
        let line = line?;
        let parse = || -> Fallible<Home> {
            let mut parts = line.split(',').map(str::trim);
            let mut field = || parts.next().ok_or("missing field");
            let sale = Sale {
                id: field()?.parse()?,
                t: field()?.parse()?,
                price: field()?.parse()?,
                kind: match field()? {
                    "P" => Kind::Purchase,
                    "A" => Kind::Appraisal,
                    _ => return Err("expected P or A".into()),
                },
            };
            if sale.t >= n || !sale.price.is_finite() || sale.price <= 0. {
                return Err("invalid period or price".into());
            }
            let xy = if hed {
                [field()?.parse()?, field()?.parse()?]
            } else {
                [0.; 2]
            };
            if !hed && parts.clone().next().is_some() {
                return Err("unexpected columns".into());
            }
            Ok(Home {
                sale,
                xy,
                features: parts
                    .map(str::parse)
                    .collect::<std::result::Result<_, _>>()?,
            })
        };
        let r = parse().map_err(|e| format!("line {}: {e}", i + 1))?;
        if hed {
            homes.push(r)
        } else {
            sales.push(r.sale)
        }
    }
    let index = match method {
        "fgls" => hybrid_fgls(&homes, n)?.0.index,
        "spatial" => {
            Spatial::new(&homes, n)?
                .fit([num(2)?, num(3)?], num(4)?)?
                .index
        }
        "hybrid" => {
            hybrid(
                &homes,
                n,
                Components {
                    quality: num(2)?,
                    walk: num(3)?,
                    noise: num(4)?,
                },
            )?
            .index
        }
        "backtest" => {
            let b = backtest(&homes, arg(2)?.parse()?, num(3)?)?;
            let e = b.log_errors;
            println!(
                "count,log_bias,log_mae,log_rmse,mape,median_ape\n{},{},{},{},{},{}",
                e.count, e.bias, e.mae, e.rmse, b.mape, b.median_ape
            );
            return Ok(());
        }
        "purchase" | "all" => {
            fhfa(
                &sales,
                n,
                if method == "purchase" {
                    Sample::PurchaseOnly
                } else {
                    Sample::AllTransactions
                },
            )?
            .index
        }
        _ => {
            let p = pairs(&sales, Sample::PurchaseOnly)?;
            match method {
                "bmn" => bmn(&p, n)?,
                "quantile" => quantile(&p, n, num(2)?, 1e-8, 150)?,
                _ => {
                    weighted(
                        &p,
                        n,
                        match method {
                            "cs" => Model::Geometric,
                            "value" => Model::ValueWeighted,
                            _ => Model::Arithmetic,
                        },
                    )?
                    .index
                }
            }
        }
    };
    println!("period,index");
    for (i, v) in index.iter().enumerate() {
        println!("{i},{v}")
    }
    Ok(())
}
