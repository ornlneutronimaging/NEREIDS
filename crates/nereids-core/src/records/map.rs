mod plane;
use super::*;
use std::collections::BTreeMap;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EstimateMap {
    #[serde(with = "plane")]
    pub value: Array2<f64>,
    #[serde(with = "plane")]
    pub standard_error: Array2<f64>,
    pub bound: Array2<u8>,
    pub determined: Array2<u8>,
}

#[derive(Clone, Debug, Serialize)]
pub struct MapReport {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub joint: Option<JointArchive>,
    #[serde(default)]
    pub region_warning: Option<String>,
    pub complete: bool,
    #[serde(default)]
    pub threads_used: Option<usize>,
    pub provenance: Arc<Provenance>,
    pub names: Vec<String>,
    #[serde(default)]
    pub parameter_names: Vec<String>,
    pub estimates: BTreeMap<String, EstimateMap>,
    pub status: Array2<u8>,
    #[serde(with = "plane")]
    pub statistic: Array2<f64>,
    pub degrees_of_freedom: Array2<usize>,
    pub iterations: Array2<usize>,
    pub refinement_level: Array2<u8>,
    pub termination: Array2<u8>,
    #[serde(with = "plane")]
    pub max_shift: Array2<f64>,
    #[serde(default)]
    #[serde(with = "plane::optional")]
    pub max_pre_origin_fraction: Option<Array2<f64>>,
    #[serde(with = "plane")]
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
}

impl MapReport {
    pub fn pixel(&self, row: usize, column: usize) -> Option<Result<Vec<Estimate>, PixelFailure>> {
        let p = (row, column);
        let status = *self.status.get(p)?;
        let failure = match status {
            pixel_status::MASKED | pixel_status::UNVISITED => return None,
            pixel_status::FITTED => None,
            pixel_status::INPUT => Some(PixelFailure::Input),
            pixel_status::GEOMETRY => Some(PixelFailure::Geometry),
            pixel_status::MODEL => Some(PixelFailure::Model),
            pixel_status::IO => Some(PixelFailure::Io),
            pixel_status::CONVERGENCE => Some(PixelFailure::Convergence),
            _ => Some(PixelFailure::Cancelled),
        };
        if let Some(error) = failure {
            return Some(Err(error));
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

impl<'de> Deserialize<'de> for MapReport {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(remote = "MapReport")]
        struct Wire {
            #[serde(default, skip_serializing_if = "Option::is_none")]
            joint: Option<JointArchive>,
            #[serde(default)]
            region_warning: Option<String>,
            complete: bool,
            #[serde(default)]
            threads_used: Option<usize>,
            provenance: Arc<Provenance>,
            names: Vec<String>,
            #[serde(default)]
            parameter_names: Vec<String>,
            estimates: BTreeMap<String, EstimateMap>,
            status: Array2<u8>,
            #[serde(with = "plane")]
            statistic: Array2<f64>,
            degrees_of_freedom: Array2<usize>,
            iterations: Array2<usize>,
            refinement_level: Array2<u8>,
            termination: Array2<u8>,
            #[serde(with = "plane")]
            max_shift: Array2<f64>,
            #[serde(default)]
            #[serde(with = "plane::optional")]
            max_pre_origin_fraction: Option<Array2<f64>>,
            #[serde(with = "plane")]
            reference_ev: Array2<f64>,
            dropped_bins: Array2<usize>,
            #[serde(default)]
            failure_messages: BTreeMap<usize, String>,
            status_counts: BTreeMap<String, usize>,
            uniform_fallback_bins: Array2<usize>,
            #[serde(default)]
            solver_failures: BTreeMap<usize, SolverFailure>,
            domain_excluded: Vec<bool>,
            unweighted: bool,
        }
        let m = Wire::deserialize(d)?;
        m.validate_joint().map_err(serde::de::Error::custom)?;
        Ok(m)
    }
}

impl JointReport {
    fn plane_names(&self) -> Vec<String> {
        self.names
            .iter()
            .zip(&self.roles)
            .filter_map(|(n, r)| (*r == JointRole::Pixel).then_some(n.clone()))
            .collect()
    }

    fn cell(&self, i: usize, k: usize, name: &str) -> (f64, f64, u8, u8) {
        let Ok(index) = self.pixels.binary_search_by_key(&i, |p| p.index) else {
            return (f64::NAN, f64::NAN, 0, 0);
        };
        let row = &self.pixels[index];
        let JointValue::Estimate(x) = row.local[k] else {
            return (f64::NAN, f64::NAN, 0, 0);
        };
        let bound = match row.bound[k] {
            Bound::Lower => 1,
            Bound::Upper => 2,
            _ => 0,
        };
        (
            x,
            self.local_error(i, k).map_or(f64::NAN, |e| e.0),
            bound,
            u8::from(row.data_do_not_determine.iter().all(|n| n != name)),
        )
    }

    fn planes(&self, shape: (usize, usize)) -> BTreeMap<String, EstimateMap> {
        let mut output = BTreeMap::new();
        for (k, name) in self.plane_names().into_iter().enumerate() {
            let mut plane = EstimateMap {
                value: Array2::from_elem(shape, f64::NAN),
                standard_error: Array2::from_elem(shape, f64::NAN),
                bound: Array2::zeros(shape),
                determined: Array2::zeros(shape),
            };
            for p in &self.pixels {
                let at = (p.index / shape.1, p.index % shape.1);
                (
                    plane.value[at],
                    plane.standard_error[at],
                    plane.bound[at],
                    plane.determined[at],
                ) = self.cell(p.index, k, &name);
            }
            output.insert(name, plane);
        }
        output
    }
}

impl MapReport {
    pub fn set_joint(&mut self, j: JointReport) -> Result<(), &'static str> {
        self.check_status(&j)?;
        self.names = j.plane_names();
        self.estimates = j.planes(self.status.dim());
        self.statistic = Array2::from_elem(self.status.dim(), f64::NAN);
        self.dropped_bins = Array2::zeros(self.status.dim());
        self.degrees_of_freedom = Array2::zeros(self.status.dim());
        self.uniform_fallback_bins = Array2::zeros(self.status.dim());
        self.max_pre_origin_fraction = None;
        self.unweighted = false;
        self.termination = Array2::zeros(self.status.dim());
        self.iterations = Array2::zeros(self.status.dim());
        self.refinement_level = Array2::zeros(self.status.dim());
        self.reference_ev = Array2::from_elem(self.status.dim(), f64::NAN);
        self.max_shift = Array2::from_elem(self.status.dim(), f64::NAN);
        for (i, p) in j.pixels.iter().enumerate() {
            let at = (p.index / self.status.ncols(), p.index % self.status.ncols());
            self.statistic[at] = p.deviance;
            if let Some(v) = &j.inputs {
                self.uniform_fallback_bins[at] = v.pixels[i].1;
            }
            self.degrees_of_freedom[at] = p.observations.saturating_sub(p.local.len());
            self.termination[at] = if j.termination == JointStop::Stationary {
                3
            } else {
                4
            };
            self.iterations[at] = j.iterations;
            self.refinement_level[at] = j.grid.level as u8;
            self.reference_ev[at] = j.reference_ev;
            self.max_shift[at] = j.grid.max_shift.unwrap_or(f64::NAN);
        }
        self.parameter_names = j.names.clone();
        self.joint = Some(JointArchive::V1(j));
        Ok(())
    }

    fn check_status(&self, j: &JointReport) -> Result<(), &'static str> {
        j.validate()?;
        if j.names
            .iter()
            .zip(&j.roles)
            .any(|(n, &r)| n == "temperature" && r == JointRole::Pixel)
        {
            return Err("A joint map requires fixed or shared temperature.");
        }
        if self.provenance.settings.path != FitPath::Counts
            || !self.complete
            || self.status.len() != j.pixel_count
            || self.status.iter().enumerate().any(|(i, &v)| {
                (v == pixel_status::FITTED) == j.excluded.contains_key(&i)
                    || v >= pixel_status::UNVISITED
            })
        {
            return Err("Pixel identities disagree with the joint map.");
        }
        Ok(())
    }

    pub fn validate_joint(&self) -> Result<(), &'static str> {
        let Some(JointArchive::V1(j)) = &self.joint else {
            return Ok(());
        };
        self.check_status(j)?;
        let shape = self.status.dim();
        if self.unweighted
            || self.max_pre_origin_fraction.is_some()
            || [
                self.statistic.dim(),
                self.degrees_of_freedom.dim(),
                self.uniform_fallback_bins.dim(),
                self.dropped_bins.dim(),
                self.termination.dim(),
                self.iterations.dim(),
                self.reference_ev.dim(),
                self.refinement_level.dim(),
                self.max_shift.dim(),
            ]
            .iter()
            .any(|&d| d != shape)
        {
            return Err("Invalid joint grid diagnostics.");
        }
        for (at, &status) in self.status.indexed_iter() {
            if self.dropped_bins[at] != 0
                || (status != pixel_status::FITTED && self.uniform_fallback_bins[at] != 0)
                || (status != pixel_status::FITTED
                    && (!self.statistic[at].is_nan()
                        || !self.reference_ev[at].is_nan()
                        || !self.max_shift[at].is_nan()
                        || self.degrees_of_freedom[at] != 0
                        || self.termination[at] != 0
                        || self.iterations[at] != 0
                        || self.refinement_level[at] != 0))
            {
                return Err("Unexpected diagnostics outside the joint fit.");
            }
        }
        if self.names != j.plane_names()
            || self.parameter_names != j.names
            || self.estimates.len() != self.names.len()
        {
            return Err("The estimate names disagree with the joint map.");
        }
        let same = |x: f64, y: f64| {
            (x.is_nan() && y.is_nan())
                || (x.is_finite()
                    && y.is_finite()
                    && (x - y).abs() <= f64::EPSILON * 4. * x.abs().max(y.abs()))
        };
        let code = if j.termination == JointStop::Stationary {
            3
        } else {
            4
        };
        for (i, p) in j.pixels.iter().enumerate() {
            let at = (p.index / self.status.ncols(), p.index % self.status.ncols());
            if self.statistic.get(at) != Some(&p.deviance)
                || self.uniform_fallback_bins[at] != j.inputs.as_ref().map_or(0, |v| v.pixels[i].1)
                || self.degrees_of_freedom[at] != p.observations.saturating_sub(p.local.len())
                || self.termination.get(at) != Some(&code)
                || self.iterations.get(at) != Some(&j.iterations)
                || self.refinement_level.get(at) != Some(&(j.grid.level as u8))
                || self.reference_ev.get(at) != Some(&j.reference_ev)
                || !self
                    .max_shift
                    .get(at)
                    .is_some_and(|&v| same(v, j.grid.max_shift.unwrap_or(f64::NAN)))
            {
                return Err("Pixel statistics disagree with the joint map.");
            }
        }
        for (k, name) in self.names.iter().enumerate() {
            let p = self.estimates.get(name).ok_or("Missing joint map plane.")?;
            if [
                p.value.dim(),
                p.standard_error.dim(),
                p.bound.dim(),
                p.determined.dim(),
            ]
            .iter()
            .any(|&shape| shape != self.status.dim())
            {
                return Err("Incorrect joint map dimensions.");
            }
            for (i, (at, &x)) in p.value.indexed_iter().enumerate() {
                let (v, e, b, d) = j.cell(i, k, name);
                if !same(x, v)
                    || !same(p.standard_error[at], e)
                    || b != p.bound[at]
                    || d != p.determined[at]
                {
                    return Err("Estimate planes disagree with the joint map.");
                }
            }
        }
        Ok(())
    }
}
