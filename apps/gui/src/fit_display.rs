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
    pub(crate) report: Option<std::sync::Arc<nereids_analysis::FitReport>>,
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

    pub(crate) energy_scale_flight_path_m: Option<f64>,
    pub(crate) baseline: Option<[f64; 3]>,
    pub(crate) baseline_e_ref_ev: Option<f64>,
    pub(crate) warnings: Vec<String>,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct MapDisplay {
    pub(crate) report: Option<std::sync::Arc<nereids_analysis::MapReport>>,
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

    pub(crate) energy_scale_flight_path_m: Option<f64>,
    pub(crate) baseline_global: Option<[f64; 3]>,
    pub(crate) baseline_e_ref_ev: Option<f64>,
    pub(crate) baseline_maps: Option<[Array2<f64>; 3]>,
    pub(crate) warnings: Vec<String>,
    pub(crate) n_converged: usize,
    pub(crate) n_total: usize,
    pub(crate) n_failed: usize,
}

impl SpectrumDisplay {
    pub(crate) fn from_report(f: std::sync::Arc<nereids_analysis::FitReport>) -> Self {
        let estimate = |name: &str| f.estimates.iter().find(|e| e.name == name);
        let value = |name: &str| estimate(name).map(|e| e.value);
        let groups = &f.provenance.settings.spectrum.groups;
        let baseline = std::array::from_fn(|i| {
            value(&format!("normalization coefficient {}", i + 1)).unwrap_or(0.)
        });
        let physical = f.provenance.geometry.flight_path_m.is_some();
        Self {
            densities: groups
                .iter()
                .map(|g| value(&g.density_name()).unwrap_or(f64::NAN))
                .collect(),
            uncertainties: Some(
                groups
                    .iter()
                    .map(|g| {
                        estimate(&g.density_name())
                            .and_then(|e| e.standard_error)
                            .unwrap_or(f64::NAN)
                    })
                    .collect(),
            ),
            reduced_chi_squared: f
                .statistic
                .reduced(f.degrees_of_freedom)
                .unwrap_or(f64::NAN),
            converged: true,
            iterations: f.iterations,
            termination: Some(match f.termination.as_str() {
                "Statistical convergence" => "Statistical convergence",
                "Step-size convergence" => "Step-size convergence",
                _ => "Stationary Poisson score",
            }),
            grid: Some(GridDiagnostics {
                bin_averaged: f.grid.bin_averaged,
                level: f.grid.level,
                max_shift: f.grid.max_shift,
            }),
            temperature_k: value("temperature"),
            temperature_k_unc: estimate("temperature").and_then(|e| e.standard_error),
            anorm: baseline[0],
            background: std::array::from_fn(|i| {
                value(&format!("background coefficient {}", i + 1)).unwrap_or(0.)
            }),

            energy_scale_flight_path_m: value("flight path").filter(|_| physical),
            baseline: Some(baseline),
            baseline_e_ref_ev: Some(f.reference_energy_ev),
            warnings: vec![],
            report: Some(f),
        }
    }
}

impl MapDisplay {
    pub(crate) fn from_report(
        map: std::sync::Arc<nereids_analysis::MapReport>,
    ) -> (Self, Option<crate::counts::PixelFits>) {
        let shape = map.pixels.dim();
        let empty = || Array2::from_elem(shape, f64::NAN);
        let parameter = |name: &str, error: bool| {
            map.estimates.get(name).map(|m| {
                (if error { &m.standard_error } else { &m.value }).mapv(|v| v.unwrap_or(f64::NAN))
            })
        };
        let labels = map
            .provenance
            .settings
            .spectrum
            .groups
            .iter()
            .map(|g| g.name.clone())
            .collect::<Vec<_>>();
        let fitted = map
            .pixels
            .map(|p| p.as_ref().and_then(|r| r.as_ref().ok()).cloned());
        let first = fitted.iter().flatten().next();
        let n_converged = map.status_counts.get("fitted").copied().unwrap_or(0);
        let n_total = map.pixels.len() - map.status_counts.get("masked").copied().unwrap_or(0);
        let counts =
            (map.provenance.settings.path == nereids_analysis::FitPath::Counts).then(|| {
                map.pixels.map(|p| {
                    p.as_ref().map(|r| {
                        r.as_ref()
                            .map(|f| f.counts.as_ref().unwrap().clone())
                            .map_err(Clone::clone)
                    })
                })
            });
        let view = Self {
            density_maps: map
                .provenance
                .settings
                .spectrum
                .groups
                .iter()
                .map(|n| parameter(&n.density_name(), false).unwrap_or_else(empty))
                .collect(),
            uncertainty_maps: map
                .provenance
                .settings
                .spectrum
                .groups
                .iter()
                .map(|n| parameter(&n.density_name(), true).unwrap_or_else(empty))
                .collect(),
            chi_squared_map: fitted.map(|p| {
                p.as_ref()
                    .and_then(|f| f.statistic.reduced(f.degrees_of_freedom))
                    .unwrap_or(f64::NAN)
            }),
            converged_map: fitted.map(Option::is_some),
            grid: fitted.map(|p| {
                p.as_ref().map(|f| GridDiagnostics {
                    bin_averaged: f.grid.bin_averaged,
                    level: f.grid.level,
                    max_shift: f.grid.max_shift,
                })
            }),
            temperature_map: parameter("temperature", false),
            temperature_uncertainty_map: parameter("temperature", true),
            baseline_maps: Some(std::array::from_fn(|i| {
                parameter(&format!("normalization coefficient {}", i + 1), false)
                    .unwrap_or_else(empty)
            })),
            baseline_e_ref_ev: first.map(|f| f.reference_energy_ev),
            anorm_map: parameter("normalization coefficient 1", false),
            background_maps: Some(std::array::from_fn(|i| {
                parameter(&format!("background coefficient {}", i + 1), false).unwrap_or_else(empty)
            })),
            n_total,
            n_converged,
            n_failed: n_total - n_converged,
            isotope_labels: labels,
            report: Some(map.clone()),
            ..Default::default()
        };
        (view, counts)
    }
}
