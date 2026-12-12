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
    pub complete: bool,
    pub provenance: Arc<Provenance>,
    pub names: Vec<String>,
    pub estimates: BTreeMap<String, EstimateMap>,
    pub status: Array2<u8>,
    pub statistic: Array2<f64>,
    pub degrees_of_freedom: Array2<usize>,
    pub iterations: Array2<usize>,
    pub refinement_level: Array2<u8>,
    pub termination: Array2<u8>,
    pub max_shift: Array2<f64>,
    #[serde(default)]
    pub max_pre_origin_fraction: Option<Array2<f64>>,
    pub reference_ev: Array2<f64>,
    pub dropped_bins: Array2<usize>,
    #[serde(default)]
    pub failure_messages: BTreeMap<usize, String>,
    pub status_counts: BTreeMap<String, usize>,
    pub shared_beam: Option<Vec<f64>>,
    pub domain_excluded: Vec<bool>,
    pub unweighted: bool,
}

impl MapReport {
    pub fn pixel(&self, row: usize, column: usize) -> Option<Result<Vec<Estimate>, PixelFailure>> {
        let p = (row, column);
        let status = *self.status.get(p)?;
        let failure = match status {
            0 | 8 => return None,
            1 => None,
            2 => Some(PixelFailure::Input),
            3 => Some(PixelFailure::Geometry),
            4 => Some(PixelFailure::Model),
            5 => Some(PixelFailure::Io),
            6 => Some(PixelFailure::Convergence),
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
