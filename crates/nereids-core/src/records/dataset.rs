use super::*;
use ndarray::Array3;
#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum Uncertainty {
    Supplied(Arc<Array3<f64>>),
    Unweighted,
}

impl Uncertainty {
    pub fn supplied(&self) -> Option<&Array3<f64>> {
        match self {
            Self::Supplied(s) => Some(s),
            Self::Unweighted => None,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum Measurement {
    Counts {
        sample: Arc<Array3<f64>>,
        open_beam: Arc<Array3<f64>>,
        exposure: Exposure,
    },
    Transmission {
        values: Arc<Array3<f64>>,
        uncertainty: Uncertainty,
    },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Dataset {
    pub axis: Axis,
    pub geometry: Geometry,
    #[serde(default)]
    pub incident_flux: Option<Vec<(f64, f64)>>,
    #[serde(default)]
    pub detected_count: usize,
    #[serde(default)]
    pub endf_library: Option<String>,
    pub measurement: Measurement,
    /// True excludes this detector pixel from every selection.
    pub pixel_mask: Option<Array2<bool>>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SpectrumData {
    #[serde(default)]
    pub region_warning: Option<String>,
    pub selection: Selection,
    pub axis: Axis,
    pub values: Vec<f64>,
    pub uncertainty: Vec<f64>,
    pub missing: Vec<bool>,
    pub counts: Option<[Vec<f64>; 2]>,
    pub pixels: usize,
}

pub const PIXEL_MEAN_WARNING: &str = "Region spectrum is a mean of pixel transmissions. Without counts, low-count bias cannot be checked.";

impl Dataset {
    pub fn shape(&self) -> (usize, usize, usize) {
        match &self.measurement {
            Measurement::Transmission { values, .. } => values.dim(),
            Measurement::Counts { sample, .. } => sample.dim(),
        }
    }
}

impl SpectrumData {
    pub fn plot_values(&self) -> Vec<f64> {
        self.values
            .iter()
            .zip(&self.missing)
            .map(|(&v, &missing)| if missing { f64::NAN } else { v })
            .collect()
    }
}
