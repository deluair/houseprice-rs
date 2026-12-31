use houseprice_core::*;
use std::{hint::black_box, time::Instant};

fn main() {
    let args: Vec<_> = std::env::args().collect();
    let n = args[1].parse().unwrap();
    let reps: usize = args[2].parse().unwrap();
    let panel = read_panel(std::io::stdin().lock(), n, false).unwrap();
    let rows = pairs(&panel.sales, Sample::PurchaseOnly).unwrap();
    let mut work = Grouped::new(&rows, n).unwrap();
    for wrs in [false, true] {
        for run in 0..10 {
            let now = Instant::now();
            for _ in 0..reps {
                black_box(
                    if wrs {
                        work.wrs_logs(Model::Fhfa)
                    } else {
                        work.logs()
                    }
                    .unwrap(),
                );
            }
            if run > 0 {
                println!("{}", now.elapsed().as_secs_f64() * 1000. / reps as f64)
            }
        }
        for x in if wrs {
            work.wrs_logs(Model::Fhfa)
        } else {
            work.logs()
        }
        .unwrap()
        {
            println!("{x:.17}")
        }
    }
}
