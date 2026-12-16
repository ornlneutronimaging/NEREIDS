use super::*;
use crate::poisson::{PoissonError, PoissonModel, fit_poisson};
use serde_json::{Value, json};
use std::io::{BufRead, Write};

struct Spectrum {
    data: CountsData,
    span: f64,
    depth: f64,
}

impl Spectrum {
    fn terms(&self, p: &[f64], i: usize) -> (f64, [f64; 6]) {
        let z = 2. * i as f64 / (self.data.open.len() - 1) as f64 - 1.;
        let width = p[5].exp();
        let a = (self.span * z / width).powi(2);
        let line = self.depth / (width * (1. + a));
        let tau = 0.08 + line;
        let m = (-p[0] * tau + p[1] + p[2] * z + p[3] * z * z).exp();
        let y = m + p[4];
        let d = line * (a - 1.) / (1. + a);
        let jac = [-tau * m, m, m * z, m * z * z, 1., -p[0] * d * m];
        (6. * y, jac.map(|v| v / y))
    }
}

impl PoissonModel for Spectrum {
    fn expected(&self, p: &[f64]) -> Result<Vec<f64>, PoissonError> {
        let n = self.data.open.len();
        let mut values = vec![0.; 2 * n];
        for i in 0..n {
            let (r, _) = self.terms(p, i);
            values[i] = (self.data.open[i] + self.data.sample[i]) as f64 / (1. + r);
            values[n + i] = r * values[i];
        }
        Ok(values)
    }

    fn jacobian(&self, p: &[f64]) -> Result<Vec<Vec<f64>>, PoissonError> {
        let n = self.data.open.len();
        let mut jac = vec![vec![]; 2 * n];
        for i in 0..n {
            let (r, v) = self.terms(p, i);
            let w = (self.data.open[i] + self.data.sample[i]) as f64 * r / (1. + r).powi(2);
            jac[i] = v.map(|x| -w * x).to_vec();
            jac[n + i] = v.map(|x| w * x).to_vec();
        }
        Ok(jac)
    }
}

fn run(mut s: Spectrum, sparse: bool) -> Value {
    s.data.bin_edges_us = (0..=s.data.open.len()).map(|i| 100. + i as f64).collect();
    let bounds = if sparse {
        let free = (f64::NEG_INFINITY, f64::INFINITY);
        [free, free, (0., 0.), (0., 0.), (0., 0.), (0., 0.)]
    } else {
        [
            (0., 5.),
            (-0.5, 0.5),
            (-0.05, 0.05),
            (-0.05, 0.05),
            (0., 0.2),
            (-0.5, 0.5),
        ]
    };
    let fit = fit_poisson(
        &s,
        &s.data.observed(),
        &[1., 0., 0., 0., 0., 0.],
        &bounds,
        &FitControl::new(200),
        0,
        true,
    );
    match fit {
        Err(e) => json!({"failure":e.to_string()}),
        Ok(f) => {
            json!({"point":f.parameters,"cov":f.covariance,"sensitivity":crate::region_error::region(&s.data,&config(),&s,&f)})
        }
    }
}

#[test]
#[ignore = "slow: simulated paired regions and explicit score products"]
fn paired_regions() {
    let control = Spectrum {
        data: CountsData {
            open: vec![10; 16],
            sample: vec![42, 40, 36, 35, 23, 14, 7, 2, 1, 6, 18, 27, 34, 35, 42, 45],
            ..Default::default()
        },
        span: 5.,
        depth: 4.,
    };
    let value = run(control, true);
    assert_eq!(value["sensitivity"]["interior"], 2, "{value}");
    assert!(value["sensitivity"]["targets"][0]["robust_se"].is_number());
    if std::env::var_os("NEREIDS_REGION_TRIALS").is_some() {
        for line in std::io::stdin().lock().lines() {
            let (span, depth, sparse, sample, open): (f64, f64, bool, Vec<u64>, Vec<u64>) =
                serde_json::from_str(&line.unwrap()).unwrap();
            let result = run(
                Spectrum {
                    data: CountsData {
                        open,
                        sample,
                        ..Default::default()
                    },
                    span,
                    depth,
                },
                sparse,
            );
            println!("region-result {result}");
            std::io::stdout().flush().unwrap();
        }
    }
}
