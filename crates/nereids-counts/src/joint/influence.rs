use super::{Matrix, qr::append, step::dot};
use crate::dependence::Window;
use nereids_core::records::{JointPixel, JointReport};

pub(super) struct Target {
    pub(super) term: usize,
    pub(super) weights: Vec<(usize, f64)>,
}

pub(super) struct Windows {
    pub(super) shared: Vec<Window>,
    pub(super) local: Vec<Vec<Window>>,
    pub(super) summaries: Vec<Window>,
}

struct Bin {
    count: usize,
    score: Vec<f64>,
    triangle: Matrix,
}

impl Bin {
    fn information(&self, v: &[f64]) -> f64 {
        self.triangle.iter().map(|r| dot(r, v).powi(2)).sum()
    }
}

fn add(x: &mut [f64], a: f64, y: &[f64]) {
    for (u, v) in x.iter_mut().zip(y) {
        *u += a * v;
    }
}

// Weighted rows contain local derivatives, shared derivatives and the arm residual.
pub(super) fn stream<E>(
    report: &JointReport,
    targets: &[Target],
    mut spectrum: impl FnMut(&JointPixel) -> Result<Vec<Option<Matrix>>, E>,
) -> Result<Windows, E> {
    let m = report.shared.len();
    let n = report.edges_us.len() - 1;
    let mut bins: Vec<_> = (0..n)
        .map(|_| Bin {
            count: 0,
            score: vec![0.; m],
            triangle: vec![vec![0.; m]; m],
        })
        .collect();
    let mut response = vec![vec![0.; m]; targets.len()];
    let mut members = vec![vec![]; report.pixels.len()];
    for (j, target) in targets.iter().enumerate() {
        for &(i, w) in &target.weights {
            let p = report.pixels.binary_search_by_key(&i, |p| p.index).unwrap();
            members[p].push((j, target.term, w));
            add(&mut response[j], w, &report.pixels[p].loading[target.term]);
        }
    }
    let accumulate = |p: &JointPixel, row: &[f64]| {
        let d = p.local.len();
        let mut h = row[d..d + m].to_vec();
        for (&a, r) in row.iter().zip(&p.loading) {
            add(&mut h, a, r);
        }
        report
            .shared_covariance
            .iter()
            .map(|r| dot(r, &h))
            .collect::<Vec<_>>()
    };
    for p in &report.pixels {
        let data = spectrum(p)?;
        assert_eq!(data.len(), n);
        for (b, rows) in bins.iter_mut().zip(data) {
            if let Some(rows) = rows {
                b.count += 1;
                for row in rows {
                    let h = accumulate(p, &row);
                    add(&mut b.score, *row.last().unwrap(), &h);
                    append(&mut b.triangle, h);
                }
            }
        }
    }
    let mut shared: Vec<_> = (0..m).map(|_| Window::default()).collect();
    for b in &bins {
        for (k, w) in shared.iter_mut().enumerate() {
            w.push(
                b.count,
                b.score[k],
                b.triangle.iter().map(|r| r[k] * r[k]).sum(),
            );
        }
    }
    let mut sums = vec![vec![(0., 0., 0.); n]; targets.len()];
    let mut local = vec![];
    for (p, selected) in report.pixels.iter().zip(members) {
        let mut windows: Vec<_> = (0..p.local.len()).map(|_| Window::default()).collect();
        let data = spectrum(p)?;
        assert_eq!(data.len(), n);
        let mut direct = vec![0.; p.local.len()];
        for (i, (b, rows)) in bins.iter().zip(data).enumerate() {
            let mut part = vec![(0., 0., 0.); p.local.len()];
            for row in rows.into_iter().flatten() {
                let h = accumulate(p, &row);
                let z = *row.last().unwrap();
                for (k, r) in p.covariance.iter().enumerate() {
                    direct[k] = dot(r, &row[..r.len()]);
                    update(&mut part[k], z, direct[k], dot(&h, &p.loading[k]));
                }
                for &(j, k, w) in &selected {
                    update(&mut sums[j][i], z, w * direct[k], dot(&h, &response[j]));
                }
            }
            for ((w, r), a) in windows.iter_mut().zip(&p.loading).zip(part) {
                push(w, b, r, a);
            }
        }
        local.push(windows);
    }
    let summaries = sums
        .into_iter()
        .zip(response)
        .map(|(s, r)| {
            let mut w = Window::default();
            for (b, a) in bins.iter().zip(s) {
                push(&mut w, b, &r, a);
            }
            w
        })
        .collect();
    Ok(Windows {
        shared,
        local,
        summaries,
    })
}

fn update(a: &mut (f64, f64, f64), z: f64, direct: f64, common: f64) {
    a.0 += z * direct;
    a.1 += common * common;
    a.2 += (direct + common).powi(2);
}

fn push(w: &mut Window, b: &Bin, r: &[f64], (score, own, both): (f64, f64, f64)) {
    // Replace the shared-only squares of contributing rows by their joint squares.
    let other = b.information(r) - own;
    let other = if other.is_finite() {
        other.max(0.)
    } else {
        f64::NAN
    };
    w.push(b.count, score + dot(&b.score, r), other + both);
}

pub(super) fn check(mut report: JointReport) {
    crate::dependence::check();
    report.pixels.truncate(2);
    report.edges_us = (0..=5).map(f64::from).collect();
    report.shared_covariance = vec![vec![4. / 7.]];
    for (p, r) in report.pixels.iter_mut().zip([-0.5, -0.25]) {
        p.loading = vec![vec![r]];
        p.covariance = vec![vec![0.25]];
    }
    let a = [(1., 1.), (0., -2.), (1., 3.), (0., 2.), (0., 0.)];
    let b = [(0., 3.), (1., -1.), (0., 4.), (0., 0.), (0., -2.)];
    let targets = [(0.5, 0.5), (1., -1.)].map(|(x, y)| Target {
        term: 0,
        weights: vec![(0, x), (2, y)],
    });
    let result = stream(&report, &targets, |p| {
        let pairs = if p.index == 0 { a } else { b };
        Ok::<_, ()>(
            pairs
                .iter()
                .map(|&(j, z)| (z != 0.).then(|| vec![vec![1., j, z]]))
                .collect(),
        )
    })
    .unwrap();
    let inverse = [[11., 2., -8.], [2., 8., -4.], [-8., -4., 16.]];
    let rows = [
        &result.local[0][0],
        &result.local[1][0],
        &result.shared[0],
        &result.summaries[0],
        &result.summaries[1],
    ];
    for (w, target) in rows.into_iter().zip([
        [1., 0., 0.],
        [0., 1., 0.],
        [0., 0., 1.],
        [0.5, 0.5, 0.],
        [1., -1., 0.],
    ]) {
        let u = inverse.map(|r| dot(&r, &target) / 28.);
        let mut score = [0.; 5];
        let mut info = [0.; 5];
        for i in 0..5 {
            for (j, (x, z)) in [a[i], b[i]].into_iter().enumerate() {
                if z != 0. {
                    let influence = u[j] + x * u[2];
                    score[i] += influence * z;
                    info[i] += influence.powi(2);
                }
            }
        }
        let mut variance = 0.;
        for (i, h) in score.iter().enumerate() {
            for (j, v) in score.iter().enumerate() {
                variance += h * v * (3usize.saturating_sub(i.abs_diff(j)) as f64 / 3.);
            }
        }
        assert_eq!((w.bins, w.observations, w.pairs), (5, 8, [4, 3]));
        assert!((w.error(3).unwrap().powi(2) - variance * 1.75).abs() < 1e-12);
        assert!(
            (w.effective().unwrap() - dot(&u, &target).powi(2) / dot(&info, &info)).abs() < 1e-12
        );
    }
}
