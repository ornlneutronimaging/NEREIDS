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
pub enum JointValue {
    Estimate(f64),
    NoSampleCounts,
    NoOpenCounts,
    Unidentified,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct JointPixel {
    pub index: usize,
    pub data_do_not_determine: Vec<String>,
    pub local: Vec<JointValue>,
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
    pub data_do_not_determine: Vec<String>,
    pub no_counts: Vec<usize>,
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
    pub damped_pixels: usize,
    pub max_damping: f64,
    pub deviance: f64,
    pub degrees_of_freedom: i64,
}

impl JointReport {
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
                JointRole::Pixel => match local.next()? {
                    JointValue::Estimate(x) => Some(*x),
                    _ => None,
                },
                JointRole::Shared => shared.next().copied(),
                JointRole::Fixed => fixed.next().copied(),
            })
            .collect()
    }
}

pub struct JointIndices {
    pub no_sample_counts: (usize, Vec<usize>),
    pub no_open_counts: (usize, Vec<usize>),
    pub on_bound: (usize, Vec<usize>),
    pub no_counts: (usize, Vec<usize>),
}

impl JointReport {
    pub fn indices(&self) -> JointIndices {
        let select = |f: fn(&JointPixel) -> bool| {
            let list: Vec<_> = self
                .pixels
                .iter()
                .filter(|p| f(p))
                .map(|p| p.index)
                .collect();
            (list.len(), list)
        };
        JointIndices {
            no_sample_counts: select(|p| {
                p.local
                    .iter()
                    .any(|v| matches!(v, JointValue::NoSampleCounts))
            }),
            no_open_counts: select(|p| {
                p.local
                    .iter()
                    .any(|v| matches!(v, JointValue::NoOpenCounts))
            }),
            on_bound: select(|p| {
                p.bound
                    .iter()
                    .any(|b| matches!(b, Bound::Upper | Bound::Lower))
            }),
            no_counts: (self.no_counts.len(), self.no_counts.clone()),
        }
    }
    pub fn shared_error(&self, k: usize) -> Option<(f64, bool)> {
        if *self.shared_bounds.get(k)? != Bound::Free {
            return None;
        }
        let v = *self.shared_covariance.get(k)?.get(k)?;
        (v > 0. && v.is_finite()).then(|| (v.sqrt(), self.conditional()))
    }
    pub fn local_error(&self, index: usize, k: usize) -> Option<(f64, bool)> {
        self.spatial_estimate(k, &[(index, 1.)])?.1
    }
    /// Return a local linear combination and its error conditional on any active bounds.
    ///
    /// Supply distinct pixel indices and finite weights. An absent or unidentified
    /// pixel invalidates the combination. A bound estimate has no error.
    pub fn spatial_estimate(
        &self,
        k: usize,
        weights: &[(usize, f64)],
    ) -> Option<(f64, Option<(f64, bool)>)> {
        let mut seen = std::collections::BTreeSet::new();
        let mut response = vec![0.; self.shared.len()];
        let mut estimate = 0.;
        let mut variance = 0.;
        let mut bound = false;
        if weights.is_empty() {
            return None;
        }
        for &(i, w) in weights {
            if !seen.insert(i) || !w.is_finite() {
                return None;
            }
            let p = &self.pixels[self.pixels.binary_search_by_key(&i, |p| p.index).ok()?];
            let JointValue::Estimate(x) = p.local.get(k)? else {
                return None;
            };
            estimate += w * x;
            if w != 0. && *p.bound.get(k)? != Bound::Free {
                bound = true;
            }
            variance += w * w * p.covariance.get(k)?.get(k)?;
            for (j, v) in response.iter_mut().enumerate() {
                *v += w * p.loading.get(k)?.get(j)?;
            }
        }
        for (i, &a) in response.iter().enumerate() {
            for (j, &b) in response.iter().enumerate() {
                variance += a * b * self.shared_covariance.get(i)?.get(j)?;
            }
        }
        if !estimate.is_finite() {
            return None;
        }
        let error = (!bound && variance > 0. && variance.is_finite())
            .then(|| (variance.sqrt(), self.conditional()));
        Some((estimate, error))
    }
}
