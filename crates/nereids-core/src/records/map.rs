use super::*;
use std::collections::BTreeMap;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EstimateMap {
    pub value: Array2<f64>,
    pub standard_error: Array2<f64>,
    pub bound: Array2<u8>,
    pub determined: Array2<u8>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MapReport {
    #[serde(default)]
    pub pixel_checks: BTreeMap<usize, PixelChecks>,
    #[serde(default)]
    pub default_bound_parameters: Vec<String>,
    #[serde(default)]
    pub held_bound_parameters: Vec<String>,
    #[serde(default)]
    pub held_default_bound_parameters: Vec<String>,
    #[serde(default)]
    pub region_warning: Option<String>,
    #[serde(default)]
    pub weight_warning: Option<String>,
    pub complete: bool,
    #[serde(default)]
    pub threads_used: Option<usize>,
    pub provenance: Arc<Provenance>,
    pub names: Vec<String>,
    #[serde(default)]
    pub parameter_names: Vec<String>,
    pub estimates: BTreeMap<String, EstimateMap>,
    pub status: Array2<u8>,
    pub statistic: Array2<f64>,
    pub degrees_of_freedom: Array2<usize>,
    pub iterations: Array2<usize>,
    pub refinement_level: Array2<u8>,
    pub termination: Array2<u8>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub stop_messages: BTreeMap<usize, String>,
    pub max_shift: Array2<f64>,
    #[serde(default)]
    pub max_pre_origin_fraction: Option<Array2<f64>>,
    pub reference_ev: Array2<f64>,
    pub dropped_bins: Array2<usize>,
    #[serde(default)]
    pub failure_messages: BTreeMap<usize, String>,
    pub status_counts: BTreeMap<String, usize>,
    pub uniform_fallback_bins: Array2<usize>,
    #[serde(default)]
    pub solver_failures: BTreeMap<usize, SolverFailure>,
    pub domain_excluded: Vec<bool>,
    pub unweighted: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum SolverFailure {
    Input(String),
    InputContext(ModelContext),
    Model(ModelContext, String),
    Stopped(FitStop),
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ModelContext {
    pub pre_origin_stop: Option<super::FitPath>,
    pub pre_origin_limit: Option<f64>,
    pub fraction: Option<f64>,
    pub bin_end_us: Option<f64>,
    pub cutoff_us: Option<f64>,
    pub needed: Option<usize>,
    pub limit: Option<usize>,
    pub bin: Option<usize>,
    pub time_us: Option<f64>,
    pub energy_ev: Option<f64>,
    pub parameter: Option<String>,
    pub arm: Option<String>,
    pub quantity: Option<String>,
    pub value: Option<f64>,
    pub included: Option<usize>,
    pub free: Option<usize>,
    pub level: Option<usize>,
    pub max_grid_shift: Option<f64>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct FitStop {
    pub max_pre_origin_fraction: Option<f64>,
    pub pre_origin_limit: Option<f64>,
    pub omission_repeats: Option<usize>,
    #[serde(default)]
    pub omission_limit_reached: bool,
    pub cause: Option<String>,
    pub parameters: Vec<f64>,
    pub parameter_names: Vec<String>,
    pub active_bounds: Vec<Bound>,
    pub moving: Vec<String>,
    pub insensitive: Vec<String>,
    pub cancelled: bool,
    pub no_progress: bool,
    pub refinement_level: usize,
    pub statistic: Option<Statistic>,
    pub iterations: usize,
}

/// Mutually exclusive outcomes and overlapping bound and uncertainty counts.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct PixelCounts {
    pub converged: usize,
    pub failed: usize,
    pub masked: usize,
    pub unfinished: usize,
    pub roundoff: usize,
    pub on_bound: usize,
    pub not_estimable: usize,
}

/// Count pixel outcomes or return the first unrecognized code.
pub fn counts_by_status(status: &Array2<u8>) -> Result<BTreeMap<String, usize>, PixelFailure> {
    let mut totals = [0; 9];
    for &code in status {
        pixel_status::decode(code)?;
        totals[code as usize] += 1;
    }
    let mut counts = BTreeMap::new();
    for (code, n) in (0u8..).zip(totals) {
        if n != 0 || matches!(code, pixel_status::MASKED | pixel_status::UNVISITED) {
            counts.insert(pixel_status::decode(code)?.0.into(), n);
        }
    }
    Ok(counts)
}

pub mod pixel_status {
    pub const MASKED: u8 = 0;
    pub const FITTED: u8 = 1;
    pub const INPUT: u8 = 2;
    pub const GEOMETRY: u8 = 3;
    pub const MODEL: u8 = 4;
    pub const IO: u8 = 5;
    pub const CONVERGENCE: u8 = 6;
    pub const CANCELLED: u8 = 7;
    pub const UNVISITED: u8 = 8;

    use super::PixelFailure as Failure;
    pub fn decode(code: u8) -> Result<(&'static str, Option<Failure>), Failure> {
        Ok(match code {
            MASKED => ("masked", None),
            FITTED => ("fitted", None),
            INPUT => ("input", Some(Failure::Input)),
            GEOMETRY => ("geometry", Some(Failure::Geometry)),
            MODEL => ("model", Some(Failure::Model)),
            IO => ("io", Some(Failure::Io)),
            CONVERGENCE => ("convergence", Some(Failure::Convergence)),
            CANCELLED => ("cancelled", Some(Failure::Cancelled)),
            UNVISITED => ("unvisited", None),
            _ => return Err(Failure::InvalidStatus(code)),
        })
    }
}

impl MapReport {
    /// Return saved checks or None for an unevaluated or absent pixel.
    pub fn checks(&self, row: usize, column: usize) -> Option<&PixelChecks> {
        self.status.get((row, column))?;
        self.pixel_checks.get(&(row * self.status.ncols() + column))
    }

    pub fn planes_match(&self) -> bool {
        let shape = self.status.dim();
        self.estimates.len() == self.names.len()
            && self.names.iter().all(|n| self.estimates.contains_key(n))
            && [
                self.statistic.dim(),
                self.degrees_of_freedom.dim(),
                self.iterations.dim(),
                self.termination.dim(),
                self.dropped_bins.dim(),
                self.uniform_fallback_bins.dim(),
                self.reference_ev.dim(),
                self.max_shift.dim(),
                self.refinement_level.dim(),
            ]
            .into_iter()
            .all(|d| d == shape)
            && self.estimates.values().all(|e| {
                [
                    e.value.dim(),
                    e.standard_error.dim(),
                    e.bound.dim(),
                    e.determined.dim(),
                ]
                .into_iter()
                .all(|d| d == shape)
            })
            && self
                .max_pre_origin_fraction
                .as_ref()
                .is_none_or(|v| v.dim() == shape)
    }
    pub fn pixel(&self, row: usize, column: usize) -> Option<Result<Vec<Estimate>, PixelFailure>> {
        let p = (row, column);
        let status = *self.status.get(p)?;
        match pixel_status::decode(status) {
            Err(error) | Ok((_, Some(error))) => return Some(Err(error)),
            Ok(_) if status != pixel_status::FITTED => return None,
            _ => {}
        }
        if !self.planes_match() {
            return Some(Err(PixelFailure::Input));
        }
        Some(Ok(self
            .names
            .iter()
            .map(|n| {
                let m = &self.estimates[n];
                Estimate {
                    name: n.clone(),
                    value: m.value[p],
                    standard_error: m.standard_error[p]
                        .is_finite()
                        .then_some(m.standard_error[p]),
                    bound: match m.bound[p] {
                        0 => Bound::Free,
                        1 => Bound::Lower,
                        2 => Bound::Upper,
                        _ => Bound::Fixed,
                    },
                }
            })
            .collect()))
    }

    pub fn reduced_statistics(&self) -> Array2<f64> {
        Array2::from_shape_fn(self.status.dim(), |p| {
            self.pixel_statistic(p)
                .reduced(self.degrees_of_freedom[p])
                .unwrap_or(f64::NAN)
        })
    }

    pub fn pixel_statistic(&self, p: (usize, usize)) -> Statistic {
        match self.provenance.settings.path {
            FitPath::Counts => Statistic::Deviance(self.statistic[p]),
            FitPath::Transmission => Statistic::ChiSquare(self.statistic[p]),
        }
    }
}
