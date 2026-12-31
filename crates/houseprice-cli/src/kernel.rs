use houseprice_core::*;
use std::{hint::black_box, time::Instant};
fn main() {
    let data = std::fs::read_to_string("benchmarks/seattle.csv").unwrap();
    let rows: Vec<_> = data
        .lines()
        .map(|l| {
            let mut f = l.split(',');
            Pair::new(
                f.next().unwrap().parse().unwrap(),
                f.next().unwrap().parse().unwrap(),
                f.next().unwrap().parse().unwrap(),
                f.next().unwrap().parse().unwrap(),
            )
            .unwrap()
        })
        .collect();
    let mut work = Bmn::new(&rows, 28).unwrap();
    for run in 0..10 {
        let now = Instant::now();
        for _ in 0..2000 {
            black_box(work.logs().unwrap());
        }
        let ns = now.elapsed().as_secs_f64() * 5e5;
        if run > 0 {
            println!("{ns}")
        }
    }
    for x in work.logs().unwrap() {
        println!("{x:.17}")
    }
}
