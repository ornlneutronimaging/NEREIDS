use ndarray::Array2;

pub(crate) fn dimensions(shape: &[usize]) -> String {
    if shape.is_empty() {
        "scalar".into()
    } else {
        shape
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(" × ")
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct GridDiagnostics {
    pub(crate) bin_averaged: bool,
    pub(crate) level: usize,
    pub(crate) max_shift: Option<f64>,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct SpectrumDisplay {
    pub(crate) grid: Option<GridDiagnostics>,
    pub(crate) densities: Vec<f64>,
    pub(crate) uncertainties: Option<Vec<f64>>,
    pub(crate) reduced_chi_squared: f64,
    pub(crate) converged: bool,
    pub(crate) iterations: usize,
    pub(crate) termination: Option<&'static str>,
    pub(crate) temperature_k: Option<f64>,
    pub(crate) temperature_k_unc: Option<f64>,
    pub(crate) anorm: f64,
    pub(crate) background: [f64; 3],
    pub(crate) back_d: Option<f64>,
    pub(crate) back_f: Option<f64>,
    pub(crate) t0_us: Option<f64>,
    pub(crate) l_scale: Option<f64>,
    pub(crate) energy_scale_flight_path_m: Option<f64>,
    pub(crate) baseline: Option<[f64; 3]>,
    pub(crate) baseline_e_ref_ev: Option<f64>,
    pub(crate) warnings: Vec<String>,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct MapDisplay {
    pub(crate) grid: Array2<Option<GridDiagnostics>>,
    pub(crate) density_maps: Vec<Array2<f64>>,
    pub(crate) uncertainty_maps: Vec<Array2<f64>>,
    pub(crate) chi_squared_map: Array2<f64>,
    pub(crate) converged_map: Array2<bool>,
    pub(crate) termination_map: Array2<Option<(&'static str, usize)>>,
    pub(crate) temperature_map: Option<Array2<f64>>,
    pub(crate) temperature_uncertainty_map: Option<Array2<f64>>,
    pub(crate) isotope_labels: Vec<String>,
    pub(crate) anorm_map: Option<Array2<f64>>,
    pub(crate) background_maps: Option<[Array2<f64>; 3]>,
    pub(crate) back_d_map: Option<Array2<f64>>,
    pub(crate) back_f_map: Option<Array2<f64>>,
    pub(crate) t0_us_map: Option<Array2<f64>>,
    pub(crate) l_scale_map: Option<Array2<f64>>,
    pub(crate) energy_scale_flight_path_m: Option<f64>,
    pub(crate) baseline_global: Option<[f64; 3]>,
    pub(crate) baseline_e_ref_ev: Option<f64>,
    pub(crate) baseline_maps: Option<[Array2<f64>; 3]>,
    pub(crate) warnings: Vec<String>,
    pub(crate) n_converged: usize,
    pub(crate) n_total: usize,
    pub(crate) n_failed: usize,
}
