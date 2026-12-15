use super::{Bound, GridDiagnostics};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum JointRole {
    Pixel,
    Shared,
    Fixed,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum JointStop {
    Stationary,
    Roundoff,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct JointPixel {
    pub index: usize,
    pub local: Vec<f64>,
    pub bound: Vec<Bound>,
    pub covariance: Vec<Vec<f64>>,
    pub loading: Vec<Vec<f64>>,
    pub excluded_bins: Vec<usize>,
    pub observations: usize,
    pub deviance: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct JointReport {
    pub names: Vec<String>,
    pub roles: Vec<JointRole>,
    pub fixed: Vec<f64>,
    pub shared: Vec<f64>,
    pub shared_bounds: Vec<Bound>,
    pub shared_covariance: Vec<Vec<f64>>,
    pub pixels: Vec<JointPixel>,
    pub pixel_count: usize,
    pub shared_pixel_count: usize,
    pub bounds_changed: Option<bool>,
    pub excluded: std::collections::BTreeMap<usize, String>,
    pub flight_path_m: f64,
    pub time_zero_us: f64,
    pub nodes_per_bin: usize,
    pub pre_origin_limit: f64,
    pub exposure_ratio: f64,
    pub edges_us: Vec<f64>,
    pub excluded_bins: Vec<usize>,
    pub incident_flux: Option<Vec<(f64, f64)>>,
    pub inferred_flux: bool,
    pub reference_ev: f64,
    pub grid: GridDiagnostics,
    pub termination: JointStop,
    pub iterations: usize,
    pub score_norm: f64,
    pub local_score: f64,
    pub shared_score: f64,
    pub deviance: f64,
    pub degrees_of_freedom: usize,
}

impl JointReport {
    pub fn local_error(&self, index: usize, term: usize) -> Option<(f64, bool)> {
        let i = self.pixels.binary_search_by_key(&index, |p| p.index).ok()?;
        let pixel = &self.pixels[i];
        if pixel.bound.get(term)? != &Bound::Free {
            return None;
        }
        let mut v = *pixel.covariance.get(term)?.get(term)?;
        let row = pixel.loading.get(term)?;
        for (j, &a) in row.iter().enumerate() {
            for (k, &b) in row.iter().enumerate() {
                v += a * b * *self.shared_covariance.get(j)?.get(k)?;
            }
        }
        (v.is_finite() && v > 0.).then(|| (v.sqrt(), self.conditional()))
    }
    pub fn conditional(&self) -> bool {
        self.shared_bounds
            .iter()
            .chain(self.pixels.iter().flat_map(|p| &p.bound))
            .any(|b| matches!(b, Bound::Lower | Bound::Upper))
    }
    pub fn parameters(&self, index: usize) -> Option<Vec<f64>> {
        let p = self.pixels.binary_search_by_key(&index, |p| p.index).ok()?;
        let mut local = self.pixels[p].local.iter();
        let mut shared = self.shared.iter();
        let mut fixed = self.fixed.iter();
        self.roles
            .iter()
            .map(|role| match role {
                JointRole::Pixel => local.next().copied(),
                JointRole::Shared => shared.next().copied(),
                JointRole::Fixed => fixed.next().copied(),
            })
            .collect()
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum JointArchive {
    V1(#[serde(deserialize_with = "checked")] JointReport),
}

fn checked<'de, D: serde::Deserializer<'de>>(d: D) -> Result<JointReport, D::Error> {
    let j = JointReport::deserialize(d)?;
    j.validate().map_err(serde::de::Error::custom)?;
    Ok(j)
}

impl JointReport {
    pub fn validate(&self) -> Result<(), &'static str> {
        let count = |role| self.roles.iter().filter(|&&r| r == role).count();
        let n = count(JointRole::Pixel);
        let m = count(JointRole::Shared);
        let matrix = |rows: &[Vec<f64>], r, c| {
            rows.len() == r
                && rows
                    .iter()
                    .all(|row| row.len() == c && row.iter().all(|v| v.is_finite()))
        };
        let mask = |indices: &[usize]| {
            indices.windows(2).all(|v| v[0] < v[1])
                && indices.iter().all(|&i| i < self.edges_us.len() - 1)
        };
        let scalar = [
            self.deviance,
            self.exposure_ratio,
            self.reference_ev,
            self.pre_origin_limit,
            self.flight_path_m,
            self.time_zero_us,
            self.score_norm,
            self.local_score,
            self.shared_score,
        ];
        if scalar
            .iter()
            .chain(&self.edges_us)
            .chain(&self.fixed)
            .chain(&self.shared)
            .chain(self.grid.max_shift.iter())
            .chain(self.grid.max_pre_origin_fraction.iter())
            .any(|v| !v.is_finite())
            || self.incident_flux.as_ref().is_some_and(|rates| {
                rates.is_empty()
                    || rates
                        .iter()
                        .any(|(t, v)| !t.is_finite() || !v.is_finite() || *v < 0.)
                    || rates.windows(2).any(|p| p[0].0 >= p[1].0)
            })
            || (self.inferred_flux && self.incident_flux.is_none())
            || self.nodes_per_bin == 0
            || self.flight_path_m <= 0.
            || self.edges_us.len() < 2
            || self.grid.level > 3
            || self.exposure_ratio <= 0.
            || self.reference_ev <= 0.
            || self.names.len() != self.roles.len()
            || self.fixed.len() != count(JointRole::Fixed)
            || self.shared.len() != m
            || self.shared_bounds.len() != m
            || !matrix(&self.shared_covariance, m, m)
            || self.pixels.is_empty()
            || self.shared_pixel_count != if m == 0 { 0 } else { self.pixels.len() }
            || self
                .excluded
                .values()
                .any(|reason| reason.trim().is_empty())
            || self.bounds_changed.is_some() != (self.termination == JointStop::Stationary)
            || (self.termination == JointStop::Roundoff && self.grid.max_shift.is_some())
            || self.pixels.windows(2).any(|p| p[0].index >= p[1].index)
            || self.excluded.keys().any(|&i| i >= self.pixel_count)
            || !mask(&self.excluded_bins)
        {
            return Err("Invalid joint map dimensions or roles.");
        }
        let mut degrees = 0usize;
        let mut sum = 0.;
        for p in &self.pixels {
            if p.index >= self.pixel_count
                || self.excluded.contains_key(&p.index)
                || p.local.len() != n
                || p.local.iter().any(|v| !v.is_finite())
                || self
                    .excluded_bins
                    .iter()
                    .any(|i| p.excluded_bins.binary_search(i).is_err())
                || p.bound.len() != n
                || !matrix(&p.covariance, n, n)
                || !matrix(&p.loading, n, m)
                || !mask(&p.excluded_bins)
                || p.observations < n
                || p.observations > self.edges_us.len() - 1 - p.excluded_bins.len()
                || p.deviance < 0.
                || !p.deviance.is_finite()
            {
                return Err("Invalid pixel, mask or joint covariance dimensions.");
            }
            sum += p.deviance;
            degrees = degrees
                .checked_add(p.observations - n)
                .ok_or("Too many observations.")?;
        }
        if degrees.checked_sub(m) != Some(self.degrees_of_freedom)
            || !sum.is_finite()
            || (sum - self.deviance).abs() > 1e-10 * sum.max(1.)
        {
            return Err("Inconsistent joint degrees of freedom or deviance.");
        }
        Ok(())
    }
}
