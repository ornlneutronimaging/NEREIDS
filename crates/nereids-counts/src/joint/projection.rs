use super::qr::{Factor, append, norms};
use super::score::Terms;
use super::*;
use crate::ActiveBound;

pub(super) struct Local {
    pub(super) cov: Matrix,
    pub(super) loading: Matrix,
    pub(super) active: Vec<Option<ActiveBound>>,
    pub(super) missing: Vec<bool>,
    pub(super) shift: Vec<f64>,
}

pub(super) struct Projection {
    pub(super) triangle: Matrix,
    pub(super) scales: Vec<f64>,
    noise: Vec<f64>,
    tail_rows: usize,
    pub(super) lambda: f64,
    pub(super) local: Vec<Local>,
}

impl Projection {
    pub(super) fn new(m: usize) -> Self {
        Self {
            triangle: vec![vec![0.; m + 1]; m],
            scales: vec![0.; m],
            noise: vec![0.; m],
            tail_rows: 0,
            lambda: 0.,
            local: vec![],
        }
    }

    pub(super) fn extend(
        &mut self,
        layout: &Layout,
        t: &Terms,
        active: Vec<Option<ActiveBound>>,
    ) -> Result<(), CountsError> {
        self.shifted(layout, t, active, None)
    }

    pub(super) fn shifted(
        &mut self,
        layout: &Layout,
        t: &Terms,
        active: Vec<Option<ActiveBound>>,
        offset: Option<&[f64]>,
    ) -> Result<(), CountsError> {
        let n = layout.local.len();
        let m = layout.shared.len();
        let free: Vec<_> = (0..n).filter(|&k| active[k].is_none()).collect();
        let d = free.len();
        let matrix: Matrix = t
            .rows
            .iter()
            .map(|row| {
                free.iter()
                    .map(|&k| row[layout.local[k]])
                    .chain(layout.shared.iter().map(|&j| row[j]))
                    .chain([row[row.len() - 1]
                        - offset.map_or(0., |d| super::step::dot(&row[..d.len()], d))])
                    .collect()
            })
            .collect();
        let scales = norms(&matrix, d);
        let shared = norms(&matrix, d + m);
        let rows = t.row_count();
        let f = Factor::new(matrix, scales, rows)?;
        let error = f.projection_error();
        if !error.is_finite() {
            return Err(CountsError::NumericalRange);
        }
        for (k, &v) in shared[d..].iter().enumerate() {
            self.scales[k] = self.scales[k].hypot(v);
            self.noise[k] = self.noise[k].hypot(v * error);
        }
        let mut block = Local {
            cov: vec![vec![0.; n]; n],
            loading: vec![vec![0.; m]; n],
            active,
            missing: vec![false; n],
            shift: vec![0.; n],
        };
        let x = f.solution(d + m);
        let cov = f.covariance();
        for (k, &a) in free.iter().enumerate() {
            block.shift[a] = x[k];
            for (l, &b) in free.iter().enumerate() {
                block.cov[a][b] = cov[k][l];
            }
        }
        for (j, _) in layout.shared.iter().enumerate() {
            let loading = f.solution(d + j);
            for (&a, v) in free.iter().zip(loading) {
                block.loading[a][j] = -v;
            }
        }
        for k in f.rank..d {
            block.missing[free[f.order[k]]] = true;
            for (j, v) in f.dependency(k).into_iter().enumerate() {
                if v.abs() > error {
                    block.missing[free[j]] = true;
                }
            }
        }
        for row in &f.rows[..f.rank] {
            self.lambda = self.lambda.hypot(row[d + m]);
        }
        self.tail_rows += f.rows.len() - f.rank;
        for row in &f.rows[f.rank..] {
            append(&mut self.triangle, row[d..].to_vec());
        }
        self.local.push(block);
        Ok(())
    }

    pub(super) fn uncertainty(&self) -> Vec<f64> {
        let m = self.scales.len();
        let operations = 8. * m as f64 * (self.tail_rows + m) as f64;
        let u = operations * f64::EPSILON;
        // Sequential rotations act on the projected columns only.
        let drift = if u < 1. { u / (1. - u) } else { f64::INFINITY };
        norms(&self.triangle, m)
            .into_iter()
            .zip(&self.noise)
            .map(|(v, error)| 8. * error + drift * v)
            .collect()
    }

    pub(super) fn shared(&self, layout: &Layout, live: &[usize]) -> Result<Factor, CountsError> {
        let scales = live.iter().map(|&k| self.scales[k]).collect();
        let rows = self
            .triangle
            .iter()
            .map(|r| {
                live.iter()
                    .map(|&k| r[k])
                    .chain(r.last().copied())
                    .collect()
            })
            .collect();
        let f = Factor::new(rows, scales, self.triangle.len())?;
        let error: Vec<_> = live.iter().map(|&k| self.noise[k]).collect();
        let rank = f.supported_rank(&error);
        if rank < live.len() {
            let ids: Vec<_> = f.order[rank..]
                .iter()
                .map(|&k| layout.shared[live[k]])
                .collect();
            return Err(CountsError::UnidentifiableParameters(format!(
                "Dependent shared columns {ids:?}"
            )));
        }
        Ok(f)
    }
}

pub(crate) fn check_projection(mut data: CountsData, mut cfg: CountsConfig, cal: Calibration) {
    super::rank_tests::check();
    use crate::model::CountsModel;
    use Role::*;
    cfg.uniform_flux = true;
    let p = Parameter {
        initial: 1.3,
        lower: 0.5,
        upper: 1.5,
    };
    cfg.normalization[0] = p;
    for (n, copies, peak) in [(2000, 2, false), (201, 1, true), (2001, 1, true)] {
        data.open = vec![if peak { 1 } else { 100 }; n];
        data.sample = vec![if peak { 2 } else { 213 }; n];
        if peak {
            data.open[0] = 1_000_000;
            data.sample[0] = 2_130_000;
        }
        data.bin_edges_us = (0..=n).map(|k| 100. + k as f64).collect();
        let m = CountsModel::new(&data, &cal, &cfg).unwrap();
        let mut roles = [Fixed; 10];
        roles[0] = Pixel;
        roles[2] = Shared;
        let l = Layout::new(&m.parameters, 1, &roles).unwrap();
        let t = Terms::counts(&m, &m.fit_start()).unwrap();
        let mut a = Projection::new(1);
        for _ in 0..copies {
            a.extend(&l, &t, vec![None]).unwrap();
        }
        assert!(a.shared(&l, &[0]).is_err());
    }
    let l = Layout::new(&[p; 6], 1, &[Pixel, Pixel, Shared, Shared, Shared, Shared]).unwrap();
    let mut t = Terms::zero(6);
    t.rows = vec![vec![0.; 7]; 6];
    for (i, row) in t.rows.iter_mut().enumerate() {
        row[i] = 1.;
    }
    let rho = 1. - 1e-11_f64;
    t.rows[0][1] = rho;
    t.rows[1][1] = ((1. - rho) * (1. + rho)).sqrt();
    let mut a = Projection::new(4);
    for _ in 0..4096 {
        a.extend(&l, &t, vec![None; 2]).unwrap();
    }
    let f = a.shared(&l, &[0, 1, 2, 3]).unwrap();
    for (j, row) in f.covariance().iter().enumerate() {
        assert!((row[j] * 4096. - 1.).abs() < 1e-12);
    }
    t.rows[1][1] = 0.;
    let mut a = Projection::new(4);
    a.extend(&l, &t, vec![None; 2]).unwrap();
    assert_eq!(a.local[0].missing, [true, true]);
    assert!(a.shared(&l, &[0, 1, 2, 3]).is_ok());
    for r in &mut t.rows {
        r[2] = r[0] + r[1];
    }
    let mut a = Projection::new(4);
    for _ in 0..64 {
        a.extend(&l, &t, vec![None; 2]).unwrap();
    }
    assert!(a.shared(&l, &[0, 1, 2, 3]).is_err());
    t.rows[2][2] = 1e-3;
    let mut a = Projection::new(4);
    a.extend(&l, &t, vec![None; 2]).unwrap();
    let f = a.shared(&l, &[0, 1, 2, 3]).unwrap();
    assert!((f.covariance()[0][0] / 1e6 - 1.).abs() < 1e-10);
    assert_eq!(a.local[0].active, [None, None]);
}
