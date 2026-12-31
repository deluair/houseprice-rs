use houseprice_core::*;
use std::io::{self, Read};
type Fallible<T> = std::result::Result<T, Box<dyn std::error::Error>>;
fn main() -> Fallible<()> {
    let mut args: Vec<_> = std::env::args().skip(1).collect();
    let mut option = |key: &str| -> Fallible<Option<String>> {
        let Some(i) = args.iter().position(|a| a == key) else {
            return Ok(None);
        };
        if i + 1 >= args.len() {
            return Err(format!("missing {key} argument").into());
        }
        args.remove(i);
        Ok(Some(args.remove(i)))
    };
    let file = option("--input")?;
    let se = option("--se")?;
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
        "quantile" | "vintage" => 3,
        "spatial" | "hybrid" => 5,
        "backtest" => 4,
        _ => return Err("unknown method".into()),
    };
    if args.len() != count {
        return Err("wrong parameter count".into());
    }
    let hed = matches!(method, "spatial" | "hybrid" | "backtest" | "fgls");
    let input: Box<dyn Read> = match file {
        Some(path) => Box::new(std::fs::File::open(path)?),
        None => Box::new(io::stdin().lock()),
    };
    let Panel {
        homes,
        sales,
        dropped,
    } = read_panel(input, n, hed)?;
    if dropped > 0 {
        eprintln!("dropped {dropped} incomplete records");
    }
    if let Some(se) = se {
        if hed || method == "vintage" {
            return Err("expected a repeat-sales estimator".into());
        }
        let sample = if method == "all" {
            Sample::AllTransactions
        } else {
            Sample::PurchaseOnly
        };
        let model = match method {
            "purchase" | "all" => Some(Model::Fhfa),
            "cs" => Some(Model::Geometric),
            "arithmetic" => Some(Model::Arithmetic),
            "value" => Some(Model::ValueWeighted),
            _ => None,
        };
        let fit = if let Some(params) = se.strip_prefix("boot:") {
            let (draws, seed) = params.split_once(':').ok_or("use boot:DRAWS:SEED")?;
            let tau = if method == "quantile" {
                Some(num(2)?)
            } else {
                None
            };
            bootstrap(&sales, n, sample, draws.parse()?, seed.parse()?, |p| {
                if let Some(t) = tau {
                    quantile(p, n, t, 1e-8, 150)
                } else if let Some(m) = model {
                    Ok(weighted(p, n, m)?.index)
                } else {
                    bmn(p, n)
                }
            })?
        } else {
            if method == "quantile" {
                return Err("use bootstrap for quantiles".into());
            }
            use Covariance::*;
            let cov = match se.as_str() {
                "hc0" => Hc0,
                "hc1" => Hc1,
                "hc2" => Hc2,
                "hc3" => Hc3,
                "crv1" => Crv1,
                "crv2" => Crv2,
                "crv3" => Crv3,
                other => Hac(other
                    .strip_prefix("hac:")
                    .ok_or("unknown covariance")?
                    .parse()?),
            };
            inference(&sales, n, sample, model, cov)?
        };
        println!("period,index,log_se");
        for (i, v) in fit.index.iter().enumerate() {
            println!("{i},{v},{}", fit.log_se[i]);
        }
        return Ok(());
    }
    let index = match method {
        "vintage" => {
            let cut: usize = arg(2)?.parse()?;
            if cut >= n {
                return Err("cut must precede full period count".into());
            }
            let p = pairs(&sales, Sample::PurchaseOnly)?;
            let early: Vec<_> = p
                .iter()
                .copied()
                .filter(|r| r.endpoints().2 < cut)
                .collect();
            let full = bmn(&p, n)?;
            let r = revisions(&bmn(&early, cut)?, &full)?;
            println!("periods,log_bias,log_mae,log_rmse,full_period_volatility");
            println!(
                "{},{},{},{},{}",
                r.count,
                r.bias,
                r.mae,
                r.rmse,
                volatility(&full, 1.)?
            );
            return Ok(());
        }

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
