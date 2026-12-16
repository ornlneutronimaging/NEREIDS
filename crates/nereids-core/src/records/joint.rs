use super::{Bound, GridDiagnostics};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum JointRole {
    Pixel,
    Shared,
    Fixed,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum JointAcceptance {
    Score,
    Likelihood,
    Snap,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum JointStop {
    Stationary,
    Roundoff,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub enum JointOptimum {
    /// Square root of twice the independent predicted gain.
    Verified(f64),
    #[default]
    #[serde(rename = "optimum not verified")]
    Unverified,
}

impl JointOptimum {
    pub const LIMIT: f64 = 1e-3;
}

/// Local curvature cannot exclude a separate higher peak.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub enum JointMaximum {
    Local,
    #[default]
    Unverified,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum JointValue {
    Estimate(f64),
    NoSampleCounts,
    NoOpenCounts,
    Unidentified,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum JointErrorCheck {
    Withheld(Vec<String>),
    Unavailable(String),
    Profile {
        lower: Option<String>,
        upper: Option<String>,
    },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct JointRank {
    /// Reciprocal column uncertainty in parameter units, absent outside the representable range.
    pub minimum_false_error: Vec<Option<f64>>,
    /// A finite sum below one certifies the retained directions within the column budgets.
    pub certificate_ratio: Option<f64>,
}

impl JointRank {
    fn valid(&self, n: usize, weak: &[String]) -> bool {
        self.minimum_false_error.len() == n
            && self
                .minimum_false_error
                .iter()
                .flatten()
                .all(|v| v.is_finite() && *v > 0.)
            && self
                .certificate_ratio
                .is_none_or(|v| v.is_finite() && v >= 0.)
            && (self.certificate_ratio.is_some_and(|v| v < 1.)
                || weak.iter().collect::<std::collections::BTreeSet<_>>().len() == n)
    }
}

fn uncertain(rank: &Option<JointRank>) -> bool {
    rank.as_ref()
        .is_some_and(|r| r.certificate_ratio.is_none_or(|v| v >= 1.))
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct JointPixel {
    #[serde(default)]
    pub rank_evidence: Option<JointRank>,
    /// An absent term has no error assessment.
    #[serde(default)]
    pub error_checks: std::collections::BTreeMap<String, JointErrorCheck>,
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

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct MeanCache {
    pub required_bytes: u64,
    pub limit_bytes: u64,
    pub cached: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct JointInputs {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_cache: Option<MeanCache>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub configured_iterations: Option<usize>,
    pub settings: Vec<(f64, Option<f64>, Option<f64>)>,
    pub reference: Option<f64>,
    pub evaluations: Vec<Vec<(String, f64, String)>>,
    pub response: String,
    pub moderator: Option<String>,
    pub grid_tolerance: f64,
    pub max_iterations: usize,
    pub pixels: Vec<(String, usize)>,
}

#[derive(Clone, Debug, Serialize)]
pub struct JointReport {
    #[serde(default)]
    pub shared_error_checks: std::collections::BTreeMap<String, JointErrorCheck>,
    #[serde(default)]
    pub rank_evidence: Option<JointRank>,
    #[serde(default)]
    pub inputs: Option<JointInputs>,
    #[serde(default)]
    pub maximum: JointMaximum,
    #[serde(default)]
    pub optimum: JointOptimum,
    pub names: Vec<String>,
    pub data_do_not_determine: Vec<String>,
    pub no_counts: Vec<usize>,
    pub roles: Vec<JointRole>,
    pub fixed: Vec<f64>,
    pub shared: Vec<f64>,
    #[serde(default)]
    pub active_zero_means: std::collections::BTreeSet<usize>,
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
    #[serde(default)]
    pub accepted_steps: Option<Vec<JointAcceptance>>,
    pub score_norm: f64,
    pub damped_pixels: usize,
    pub max_damping: f64,
    pub deviance: f64,
    pub degrees_of_freedom: i64,
}

fn at_zero(check: Option<&JointErrorCheck>) -> bool {
    matches!(check, Some(JointErrorCheck::Unavailable(s)) if s == JointReport::ZERO_MEAN)
}

impl JointReport {
    pub const ZERO_MEAN: &'static str = "an expected count is at zero";

    pub fn conditional(&self) -> bool {
        !self.active_zero_means.is_empty()
            || self
                .shared_bounds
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
        if uncertain(&self.rank_evidence) || *self.shared_bounds.get(k)? != Bound::Free {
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
        let name = self
            .names
            .iter()
            .zip(&self.roles)
            .filter(|(_, r)| **r == JointRole::Pixel)
            .nth(k)?
            .0;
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
            if w != 0.
                && (*p.bound.get(k)? != Bound::Free
                    || uncertain(&p.rank_evidence)
                    || matches!(
                        p.error_checks.get(name),
                        Some(JointErrorCheck::Withheld(_) | JointErrorCheck::Unavailable(_))
                    ))
            {
                bound = true;
            }
            variance += w * w * p.covariance.get(k)?.get(k)?;
            for (j, v) in response.iter_mut().enumerate() {
                *v += w * p.loading.get(k)?.get(j)?;
            }
        }
        bound |= uncertain(&self.rank_evidence) && response.iter().any(|&v| v != 0.);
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

#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum JointArchive {
    V1(JointReport),
}

impl<'de> Deserialize<'de> for JointReport {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(remote = "JointReport")]
        struct Wire {
            #[serde(default)]
            shared_error_checks: std::collections::BTreeMap<String, JointErrorCheck>,
            #[serde(default)]
            rank_evidence: Option<JointRank>,
            #[serde(default)]
            inputs: Option<JointInputs>,
            #[serde(default)]
            maximum: JointMaximum,
            #[serde(default)]
            optimum: JointOptimum,
            names: Vec<String>,
            data_do_not_determine: Vec<String>,
            no_counts: Vec<usize>,
            roles: Vec<JointRole>,
            fixed: Vec<f64>,
            shared: Vec<f64>,
            #[serde(default)]
            active_zero_means: std::collections::BTreeSet<usize>,
            shared_bounds: Vec<Bound>,
            shared_covariance: Vec<Vec<f64>>,
            pixels: Vec<JointPixel>,
            pixel_count: usize,
            shared_pixel_count: usize,
            bounds_changed: Option<bool>,
            excluded: std::collections::BTreeMap<usize, String>,
            flight_path_m: f64,
            time_zero_us: f64,
            nodes_per_bin: usize,
            pre_origin_limit: f64,
            exposure_ratio: f64,
            edges_us: Vec<f64>,
            excluded_bins: Vec<usize>,
            incident_flux: Option<Vec<(f64, f64)>>,
            inferred_flux: bool,
            reference_ev: f64,
            grid: GridDiagnostics,
            termination: JointStop,
            iterations: usize,
            #[serde(default)]
            accepted_steps: Option<Vec<JointAcceptance>>,
            score_norm: f64,
            damped_pixels: usize,
            max_damping: f64,
            deviance: f64,
            degrees_of_freedom: i64,
        }
        let j = Wire::deserialize(d)?;
        j.validate().map_err(serde::de::Error::custom)?;
        Ok(j)
    }
}

fn covariance(a: &[Vec<f64>], inactive: impl Fn(usize) -> bool) -> bool {
    let tol = f64::EPSILON * (a.len() + 1) as f64;
    let mut b = a.to_vec();
    for i in 0..a.len() {
        if a[i][i] < 0. {
            return false;
        }
        for j in 0..a.len() {
            let x = a[i][j];
            let y = a[j][i];
            let scale = a[i][i].sqrt() * a[j][j].sqrt();
            if ((inactive(i) || inactive(j)) && x != 0.)
                || (x - y).abs() > tol * scale
                || x.abs() > scale * (1. + tol)
            {
                return false;
            }
            b[i][j] = if scale == 0. {
                0.
            } else {
                x.midpoint(y) / scale
            };
        }
    }
    for k in 0..a.len() {
        let pivot = (k..a.len())
            .max_by(|&i, &j| b[i][i].total_cmp(&b[j][j]))
            .unwrap();
        b.swap(k, pivot);
        for row in &mut b {
            row.swap(k, pivot);
        }
        let p = b[k][k];
        if p <= tol {
            return b[k..]
                .iter()
                .all(|row| row[k..].iter().all(|x| x.abs() <= tol));
        }
        for i in k + 1..a.len() {
            for j in k + 1..a.len() {
                b[i][j] -= b[i][k] * b[k][j] / p;
            }
        }
    }
    true
}

impl JointReport {
    pub fn validate(&self) -> Result<(), &'static str> {
        let shared: Vec<_> = self
            .names
            .iter()
            .zip(&self.roles)
            .filter_map(|(n, &r)| (r == JointRole::Shared).then_some(n))
            .collect();
        if self.shared_error_checks.iter().any(|(n, c)| {
            self.active_zero_means.is_empty() || !shared.contains(&n) || !at_zero(Some(c))
        }) {
            return Err("Invalid shared zero-mean error assessment.");
        }
        let held = |k: usize| {
            self.shared_bounds[k] != Bound::Free || at_zero(self.shared_error_checks.get(shared[k]))
        };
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
            self.max_damping,
        ];
        let known = |names: &[String], role| {
            names.iter().all(|name| {
                self.names
                    .iter()
                    .zip(&self.roles)
                    .any(|(n, &r)| r == role && n == name)
            })
        };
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
            || self.no_counts.windows(2).any(|v| v[0] >= v[1])
            || self.no_counts.iter().any(|&k| k >= self.pixel_count)
            || self.names.iter().any(|n| n.trim().is_empty())
            || self.edges_us.windows(2).any(|w| w[0] >= w[1])
            || self.grid.max_shift.is_some_and(|x| x < 0.)
            || self.excluded.len().checked_add(self.pixels.len()) != Some(self.pixel_count)
            || self
                .active_zero_means
                .iter()
                .any(|&i| i >= self.pixel_count || self.excluded.contains_key(&i))
            || (self.maximum == JointMaximum::Local
                && (self.termination != JointStop::Stationary
                    || !self.active_zero_means.is_empty()))
            || matches!(self.optimum, JointOptimum::Verified(gain) if self.termination!=JointStop::Stationary || !(0.0..JointOptimum::LIMIT).contains(&gain))
            || self.score_norm < 0.
            || self
                .accepted_steps
                .as_ref()
                .is_some_and(|a| a.len() != self.iterations)
            || self.max_damping < 0.
            || self.damped_pixels > self.pixels.len()
            || (self.max_damping == 0.) != (self.damped_pixels == 0)
            || (self.termination == JointStop::Stationary) != (self.score_norm <= 1e-6)
            || !known(&self.data_do_not_determine, JointRole::Shared)
            || self
                .rank_evidence
                .as_ref()
                .is_some_and(|e| !e.valid(m, &self.data_do_not_determine))
            || self.nodes_per_bin == 0
            || self.flight_path_m <= 0.
            || self.edges_us.len() < 2
            || self.grid.level > 3
            || self.exposure_ratio <= 0.
            || self.reference_ev <= 0.
            || self.names.len() != self.roles.len()
            || self.fixed.len() != count(JointRole::Fixed)
            || n + m == 0
            || self.shared_bounds.contains(&Bound::Fixed)
            || self
                .names
                .iter()
                .collect::<std::collections::BTreeSet<_>>()
                .len()
                != self.names.len()
            || self
                .names
                .iter()
                .zip(&self.roles)
                .any(|(n, &r)| n.starts_with("density group ") && r == JointRole::Shared)
            || self.shared.len() != m
            || self.shared_bounds.len() != m
            || !matrix(&self.shared_covariance, m, m)
            || !covariance(&self.shared_covariance, held)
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
        if let Some(v) = &self.inputs {
            if let Some(cache) = &v.mean_cache {
                let bytes = self.pixels.iter().try_fold(0u64, |sum, p| {
                    let bins = self
                        .edges_us
                        .len()
                        .checked_sub(1)?
                        .checked_sub(p.excluded_bins.len())?;
                    sum.checked_add((bins as u64).checked_mul(32)?)
                });
                if bytes != Some(cache.required_bytes)
                    || cache.cached != (cache.required_bytes <= cache.limit_bytes)
                {
                    return Err("Inconsistent mean cache record.");
                }
            }
            if v.settings.len() != self.roles.len()
                || v.pixels.len() != self.pixels.len()
                || !v.grid_tolerance.is_finite()
                || v.grid_tolerance <= 0.
                || self.iterations > v.max_iterations
                || v.evaluations.is_empty()
                || !(9..=11).contains(&self.roles.len().saturating_sub(v.evaluations.len()))
                || self.names[v.evaluations.len()] != "temperature"
                || self.grid.max_shift.is_some_and(|s| s > v.grid_tolerance)
                || self.roles[..v.evaluations.len()].contains(&JointRole::Shared)
                || v.evaluations.iter().any(|g| {
                    g.is_empty()
                        || g.iter().any(|(n, w, h)| {
                            n.is_empty()
                                || !w.is_finite()
                                || h.len() != 32
                                || !h.bytes().all(|b| b.is_ascii_hexdigit())
                        })
                })
                || v.response.is_empty()
                || v.pixels
                    .iter()
                    .any(|(h, n)| h.is_empty() || *n >= self.edges_us.len())
                || v.reference.is_some_and(|r| r != self.reference_ev)
            {
                return Err("Invalid joint map input record.");
            }
            for (p, (_, n)) in self.pixels.iter().zip(&v.pixels) {
                if *n > (self.edges_us.len() - 1).saturating_sub(p.excluded_bins.len()) {
                    return Err("Too many fallback bins for the recorded mask.");
                }
            }
            let mut fixed = self.fixed.iter();
            let mut shared = self.shared.iter().zip(&self.shared_bounds);
            let mut k = 0;
            for (&role, &(x, lower, upper)) in self.roles.iter().zip(&v.settings) {
                let lo = lower.unwrap_or(f64::NEG_INFINITY);
                let hi = upper.unwrap_or(f64::INFINITY);
                let outside = |y: f64, b: Bound| {
                    y < lo
                        || y > hi
                        || (b == Bound::Lower && y != lo)
                        || (b == Bound::Upper && y != hi)
                };
                if lower.is_some_and(|x| !x.is_finite())
                    || upper.is_some_and(|x| !x.is_finite())
                    || !x.is_finite()
                    || x < lo
                    || x > hi
                    || (lo == hi) != (role == JointRole::Fixed)
                    || match role {
                        JointRole::Fixed => fixed.next() != Some(&x),
                        JointRole::Shared => {
                            let (&y, &b) = shared.next().unwrap();
                            outside(y, b)
                        }
                        JointRole::Pixel => {
                            let col = k;
                            k += 1;
                            self.pixels.iter().any(|p|matches!((p.local.get(col),p.bound.get(col)),(Some(JointValue::Estimate(y)),Some(b)) if outside(*y,*b)))
                        }
                    }
                {
                    return Err("Joint estimates disagree with the recorded limits.");
                }
            }
        }
        let terms = |role| {
            self.names
                .iter()
                .zip(&self.roles)
                .filter_map(move |(n, &r)| (r == role).then_some(n))
        };
        let local: Vec<_> = terms(JointRole::Pixel).collect();
        let active = terms(JointRole::Shared)
            .zip(&self.shared_bounds)
            .filter_map(|(n, &b)| (b != Bound::Free).then_some(n))
            .chain(self.pixels.iter().flat_map(|p| {
                local
                    .iter()
                    .copied()
                    .zip(&p.bound)
                    .filter_map(|(n, &b)| (b != Bound::Free).then_some(n))
            }))
            .collect::<std::collections::BTreeSet<_>>();
        let mut degrees = 0i64;
        let mut sum = 0.;
        for p in &self.pixels {
            let inactive = |k: usize| {
                p.bound[k] != Bound::Free
                    || !matches!(p.local[k], JointValue::Estimate(_))
                    || at_zero(p.error_checks.get(local[k]))
            };
            let zero = p.error_checks.values().any(|c| at_zero(Some(c)));
            if (zero && !self.active_zero_means.contains(&p.index))
                || (!zero
                    && self.shared_error_checks.is_empty()
                    && self.active_zero_means.contains(&p.index))
                || p.index >= self.pixel_count
                || self.excluded.contains_key(&p.index)
                || p.local.len() != n
                || !known(&p.data_do_not_determine, JointRole::Pixel)
                || p.rank_evidence.is_some() != self.rank_evidence.is_some()
                || p.rank_evidence
                    .as_ref()
                    .is_some_and(|e| !e.valid(n, &p.data_do_not_determine))
                || p.local.iter().zip(&p.bound).any(|(v, b)| match v {
                    JointValue::Estimate(x) => !x.is_finite() || *b == Bound::Fixed,
                    _ => *b != Bound::Free,
                })
                || self
                    .excluded_bins
                    .iter()
                    .any(|i| p.excluded_bins.binary_search(i).is_err())
                || p.bound.len() != n
                || !matrix(&p.covariance, n, n)
                || !matrix(&p.loading, n, m)
                || !covariance(&p.covariance, inactive)
                || p.loading.iter().enumerate().any(|(i, row)| {
                    row.iter()
                        .enumerate()
                        .any(|(j, &v)| v != 0. && (inactive(i) || held(j)))
                })
                || !mask(&p.excluded_bins)
                || p.observations > self.edges_us.len() - 1 - p.excluded_bins.len()
                || p.deviance < 0.
                || !p.deviance.is_finite()
            {
                return Err("Invalid pixel, mask or joint covariance dimensions.");
            }
            for (name, assessment) in &p.error_checks {
                let Some(k) = local.iter().position(|n| *n == name) else {
                    return Err("Unknown pixel error term.");
                };
                let blank = |v: &String| v.trim().is_empty();
                if !matches!(p.local[k], JointValue::Estimate(_))
                    || match assessment {
                        JointErrorCheck::Unavailable(reason) => blank(reason),
                        JointErrorCheck::Withheld(names) => {
                            inactive(k)
                                || names.is_empty()
                                || names.iter().any(|n| !active.contains(n))
                        }
                        JointErrorCheck::Profile { lower, upper } => {
                            inactive(k)
                                || lower.as_ref().is_some_and(blank)
                                || upper.as_ref().is_some_and(blank)
                        }
                    }
                {
                    return Err("Invalid joint pixel error assessment.");
                }
            }
            sum += p.deviance;
            degrees = degrees
                .checked_add(p.observations as i64 - n as i64)
                .ok_or("Too many observations.")?;
        }
        if degrees.checked_sub(m as i64) != Some(self.degrees_of_freedom)
            || !sum.is_finite()
            || (sum - self.deviance).abs() > 1e-10 * sum.max(1.)
        {
            return Err("Inconsistent joint degrees of freedom or deviance.");
        }
        Ok(())
    }
}
