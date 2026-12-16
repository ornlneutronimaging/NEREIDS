use serde::{Deserialize, Serialize};

/// Dependence sensitivity in covariance order on the fitted face.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CountSensitivity {
    pub version: u32,
    #[serde(default)]
    pub software: String,
    #[serde(default)]
    pub method: String,
    #[serde(default)]
    pub excluded: Vec<usize>,
    #[serde(default)]
    pub cautions: Vec<String>,
    pub bins: usize,
    pub observations: usize,
    pub interior: usize,
    pub factor: Option<f64>,
    pub weights: [f64; 3],
    pub pairs: [usize; 2],
    /// Minimum and maximum lag-two separation of included bin centres in microseconds.
    #[serde(default)]
    pub lag_two_us: Option<[f64; 2]>,
    pub conditional: bool,
    pub provisional: bool,
    pub short_spectrum: bool,
    pub targets: Vec<TargetSensitivity>,
}

/// Two-lag sensitivity of a scalar target to dependence between counts.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TargetSensitivity {
    pub robust_se: Option<f64>,
    pub reason: Option<String>,
    pub effective_bins: Option<f64>,
    pub imbalance: Option<f64>,
    pub lag_products: Option<[f64; 2]>,
}
