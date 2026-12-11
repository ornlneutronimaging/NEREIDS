use super::*;

struct Regression<'a> {
    name: &'a str,
    x: Vec<f64>,
}

impl Regression<'_> {
    fn equation(&self, x: f64, p: &[f64]) -> (f64, Vec<f64>) {
        match self.name {
            "Misra1a" | "BoxBOD" => {
                let t = -p[1] * x;
                (-p[0] * t.exp_m1(), vec![-t.exp_m1(), p[0] * x * t.exp()])
            }
            "Chwirut2" => {
                let d = p[1] + p[2] * x;
                let y = (-p[0] * x).exp() / d;
                (y, vec![-x * y, -y / d, -x * y / d])
            }
            "DanWood" => {
                let a = x.powf(p[1]);
                (p[0] * a, vec![a, p[0] * a * x.ln()])
            }
            "Gauss1" => {
                let e = (-p[1] * x).exp();
                let mut y = p[0] * e;
                let mut jac = vec![e, -x * y];
                for peak in p[2..].as_chunks::<3>().0 {
                    let z = (x - peak[1]) / peak[2];
                    let shape = (-z * z).exp();
                    let height = peak[0] * shape;
                    y += height;
                    let center = 2.0 * z * height / peak[2];
                    jac.extend([shape, center, center * z]);
                }
                (y, jac)
            }
            "Lanczos3" => {
                let mut y = 0.0;
                let mut jac = Vec::new();
                for pair in p.as_chunks::<2>().0 {
                    let e = (-pair[1] * x).exp();
                    y += pair[0] * e;
                    jac.extend([e, -pair[0] * x * e]);
                }
                (y, jac)
            }
            "Thurber" => {
                let d = 1.0 + x * (p[4] + x * (p[5] + x * p[6]));
                let y = (p[0] + x * (p[1] + x * (p[2] + x * p[3]))) / d;
                let jac =
                    [1.0, x, x * x, x.powi(3), -y * x, -y * x * x, -y * x.powi(3)].map(|v| v / d);
                (y, jac.to_vec())
            }
            "MGH10" => {
                let d = x + p[2];
                let e = (p[1] / d).exp();
                let y = p[0] * e;
                (y, vec![e, y / d, -y * p[1] / d.powi(2)])
            }
            "Eckerle4" => {
                let z = (x - p[2]) / p[1];
                let a = (-0.5 * z * z).exp() / p[1];
                let y = p[0] * a;
                (y, vec![a, y * (z * z - 1.0) / p[1], y * z / p[1]])
            }
            _ => unreachable!(),
        }
    }
}

impl Model for Regression<'_> {
    fn predict(&self, p: &[f64], values: &mut [f64]) -> Result<(), ModelError> {
        for (&x, v) in self.x.iter().zip(values) {
            *v = self.equation(x, p).0;
        }
        Ok(())
    }
    fn jacobian(&self, p: &[f64], derivatives: &mut [f64]) -> Result<(), ModelError> {
        for (&x, row) in self.x.iter().zip(derivatives.chunks_exact_mut(p.len())) {
            row.copy_from_slice(&self.equation(x, p).1);
        }
        Ok(())
    }
}

fn digits(values: &[f64], certified: &[f64]) -> f64 {
    assert!(!certified.is_empty() && values.len() == certified.len());
    assert!(values.iter().all(|v| v.is_finite()));
    values
        .iter()
        .zip(certified)
        .map(|(a, b)| -((a - b) / b).abs().log10())
        .fold(f64::INFINITY, f64::min)
}

fn check(name: &str, text: &str) {
    let mut starts = [Vec::new(), Vec::new()];
    let mut expected = Vec::new();
    let mut deviations = Vec::new();
    let mut x = Vec::new();
    let mut y = Vec::new();
    let mut observations = false;
    for line in text.lines().map(str::trim) {
        if observations && !line.is_empty() {
            let pair: Vec<f64> = line
                .split_whitespace()
                .map(|s| s.parse().unwrap())
                .collect();
            y.push(Some(pair[0]));
            x.push(pair[1]);
        } else if line.split_whitespace().eq(["Data:", "y", "x"]) {
            observations = true;
        } else if line.starts_with('b')
            && let Some((_, fields)) = line.split_once('=')
        {
            let values: Vec<f64> = fields
                .split_whitespace()
                .map(|s| s.parse().unwrap())
                .collect();
            starts[0].push(values[0]);
            starts[1].push(values[1]);
            expected.push(values[2]);
            deviations.push(values[3]);
        }
    }
    let model = Regression { name, x };
    let bounds = vec![(f64::NEG_INFINITY, f64::INFINITY); expected.len()];
    for (i, start) in starts.iter().enumerate() {
        let result = least_squares(&model, &y, &vec![1.0; y.len()], start, &bounds);
        if i == 0 && name == "BoxBOD" {
            let plateau = y.iter().flatten().sum::<f64>() / y.len() as f64;
            assert!(
                model
                    .x
                    .iter()
                    .all(|&x| model.equation(x, &[plateau, start[1]]).1[1] > 0.)
            );
            assert!(matches!(
                result,
                Err(LmError::LostSensitivity { parameter: 1 })
            ));
            continue;
        }
        if i == 0 && matches!(name, "MGH10" | "Eckerle4") {
            let Err(LmError::IterationLimit(state)) = result else {
                panic!("{result:?}")
            };
            println!(
                "{name} start 1: iteration limit at chi-square {:.12e}",
                state.chi_square
            );
            continue;
        }
        let fit = result.unwrap();
        let variance = fit.state.chi_square / fit.degrees_of_freedom as f64;
        let sd: Vec<_> = fit
            .covariance
            .iter()
            .enumerate()
            .map(|(j, row)| (row[j] * variance).sqrt())
            .collect();
        let p_digits = digits(&fit.state.parameters, &expected);
        let sd_digits = digits(&sd, &deviations);
        println!(
            "{name} start {}: {p_digits:.3} {sd_digits:.3} chi-square {:.12e} iterations {} {:?}",
            i + 1,
            fit.state.chi_square,
            fit.state.iterations,
            fit.termination
        );
        assert!(p_digits >= 6.0 && sd_digits >= 4.0);
    }
}

macro_rules! dataset {
    ($test:ident, $name:literal) => {
        #[test]
        fn $test() {
            check(
                $name,
                include_str!(concat!("../../tests/data/", $name, ".dat")),
            );
        }
    };
}

dataset!(misra1a, "Misra1a");
dataset!(chwirut2, "Chwirut2");
dataset!(danwood, "DanWood");
dataset!(gauss1, "Gauss1");
dataset!(lanczos3, "Lanczos3");
dataset!(box_bod, "BoxBOD");
dataset!(thurber, "Thurber");
dataset!(mgh10, "MGH10");
dataset!(eckerle4, "Eckerle4");
