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
    pub fn local_error(&self, index: usize, term: usize) -> Option<f64> {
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
        (v.is_finite() && v > 0.).then(|| v.sqrt())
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
