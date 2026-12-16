use super::*;

pub(super) struct Factor {
    pub(super) rows: Matrix,
    pub(super) order: Vec<usize>,
    pub(super) rank: usize,
    scales: Vec<f64>,
    observations: usize,
}

pub(super) fn norms(rows: &Matrix, n: usize) -> Vec<f64> {
    let mut scales = vec![0_f64; n];
    for row in rows {
        for (s, x) in scales.iter_mut().zip(row) {
            *s = s.hypot(*x);
        }
    }
    scales
}

impl Factor {
    pub(super) fn new(
        mut rows: Matrix,
        scales: Vec<f64>,
        observations: usize,
    ) -> Result<Self, CountsError> {
        let n = scales.len();
        let mut order: Vec<_> = (0..n).collect();
        for row in &mut rows {
            for (v, &s) in row.iter_mut().zip(&scales) {
                if s > 0. {
                    *v /= s;
                }
            }
        }
        // The original columns have unit norm before projection.
        let tol = observations as f64 * f64::EPSILON;
        let mut rank = 0;
        for k in 0..n.min(rows.len()) {
            let tail = &mut rows[k..];
            let norm = |j: usize| tail.iter().fold(0_f64, |s, r| s.hypot(r[j]));
            let (pivot, length) = (k..n)
                .map(|j| (j, norm(j)))
                .max_by(|a, b| a.1.total_cmp(&b.1))
                .unwrap();
            if length <= tol {
                break;
            }
            order.swap(k, pivot);
            for r in &mut rows {
                r.swap(k, pivot);
            }
            let tail = &mut rows[k..];
            let diag = -length.copysign(tail[0][k]);
            let mut v: Vec<_> = tail.iter().map(|r| r[k]).collect();
            v[0] -= diag;
            let coeff = 1. / (-diag * v[0]);
            for j in k + 1..tail[0].len() {
                let w = coeff * tail.iter().zip(&v).map(|(r, x)| r[j] * x).sum::<f64>();
                for (r, x) in tail.iter_mut().zip(&v) {
                    r[j] -= w * x;
                }
            }
            tail[0][k] = diag;
            for r in &mut tail[1..] {
                r[k] = 0.;
            }
            rank += 1;
        }
        if rows.iter().flatten().chain(&scales).any(|x| !x.is_finite()) {
            return Err(CountsError::NumericalRange);
        }
        Ok(Self {
            rows,
            order,
            rank,
            scales,
            observations,
        })
    }

    fn scaled_back(&self, rhs: impl Fn(usize) -> f64) -> Vec<f64> {
        let mut x = vec![0.; self.order.len()];
        for i in (0..self.rank).rev() {
            let r = &self.rows[i];
            let projection = (i + 1..self.rank)
                .map(|j| r[j] * x[self.order[j]])
                .sum::<f64>();
            x[self.order[i]] = (rhs(i) - projection) / r[i];
        }
        x
    }

    fn back(&self, rhs: impl Fn(usize) -> f64) -> Vec<f64> {
        let mut x = self.scaled_back(rhs);
        for &j in &self.order[..self.rank] {
            x[j] /= self.scales[j];
        }
        x
    }

    pub(super) fn projection_error(&self) -> f64 {
        let mut inv = vec![0.; self.order.len()];
        let mut norm = 0_f64;
        for j in 0..self.rank {
            norm = norm.max(self.rows[j][j..self.rank].iter().map(|v| v.abs()).sum());
            for (sum, v) in inv.iter_mut().zip(self.scaled_back(|i| f64::from(i == j))) {
                *sum += v.abs();
            }
        }
        let condition = norm * inv.into_iter().fold(0., f64::max);
        self.observations as f64 * f64::EPSILON * condition.max(1.)
    }

    pub(super) fn dependency(&self, k: usize) -> Vec<f64> {
        self.scaled_back(|i| self.rows[i][k])
    }

    pub(super) fn supported_rank(&self, error: &[f64]) -> usize {
        for (i, &k) in self.order[..self.rank].iter().enumerate() {
            if self.rows[i][i].abs() <= error[k] / self.scales[k] {
                return i;
            }
        }
        self.rank
    }

    pub(super) fn solution(&self, col: usize) -> Vec<f64> {
        self.back(|i| self.rows[i][col])
    }

    pub(super) fn covariance(&self) -> Matrix {
        let n = self.order.len();
        let mut cov = vec![vec![0.; n]; n];
        for j in 0..self.rank {
            let v = self.back(|i| f64::from(i == j));
            for (r, &a) in cov.iter_mut().zip(&v) {
                for (b, x) in r.iter_mut().zip(&v) {
                    *b += a * x;
                }
            }
        }
        cov
    }
}

pub(super) fn append(triangle: &mut Matrix, mut row: Vec<f64>) {
    for (k, top) in triangle.iter_mut().enumerate() {
        if row[k] == 0. {
            continue;
        }
        let radius = top[k].hypot(row[k]);
        let (c, s) = (top[k] / radius, row[k] / radius);
        top[k] = radius;
        for (a, b) in top[k + 1..].iter_mut().zip(&mut row[k + 1..]) {
            (*a, *b) = (c * *a + s * *b, c * *b - s * *a);
        }
    }
}

pub(crate) fn check_qr() {
    let rows = vec![vec![3., 0., 6.], vec![4., 2., 6.], vec![0., 1., -1.]];
    let scale = norms(&rows, 2);
    let mut triangle = vec![vec![0.; 3]; 2];
    for r in &rows {
        append(&mut triangle, r.clone());
    }
    for matrix in [rows, triangle] {
        let f = Factor::new(matrix, scale.clone(), 3).unwrap();
        assert_eq!(f.rank, 2);
        let x = f.solution(2);
        assert!((x[0] - 2.).abs() < 1e-14 && (x[1] + 1.).abs() < 1e-14);
        let c = f.covariance();
        for (v, w) in c.iter().flatten().zip([5., -8., -8., 25.]) {
            assert!((61. * v - w).abs() < 1e-13);
        }
    }
    let a = vec![vec![1e-100, 2., 1.], vec![1e-100, 2., 1.]];
    assert_eq!(Factor::new(a.clone(), norms(&a, 2), 2).unwrap().rank, 1);
    let rem = vec![vec![1e-13, 1.]];
    assert_eq!(Factor::new(rem, vec![1.], 4000).unwrap().rank, 0);
}
