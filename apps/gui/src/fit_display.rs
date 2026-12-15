use ndarray::Array2;
use nereids_analysis::EstimateRole as E;

pub(crate) fn legacy_counts(
    density: Option<&Array2<f64>>,
    mask: Option<Array2<bool>>,
    count: Option<usize>,
    failed: Option<usize>,
    total: Option<usize>,
) -> (Array2<bool>, Option<usize>, Option<usize>) {
    let mask = mask.filter(|m| density.is_some_and(|d| d.dim() == m.dim()));
    let count = mask
        .as_ref()
        .map(|m| m.iter().filter(|&&v| v).count())
        .or(count);
    let known = count
        .unwrap_or_default()
        .saturating_add(failed.unwrap_or_default());
    (
        mask.unwrap_or_default(),
        count,
        total.filter(|&n| n > 0 && n >= known),
    )
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct GridDiagnostics {
    pub(crate) bin_averaged: bool,
    pub(crate) level: usize,
    pub(crate) max_shift: Option<f64>,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct SpectrumDisplay {
    pub(crate) metric: nereids_io::project::settings::SavedMetric,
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
    pub(crate) rois: Vec<crate::state::RoiSelection>,
    pub(crate) metric: nereids_io::project::settings::SavedMetric,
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
    pub(crate) pixel_counts: Option<nereids_analysis::PixelCounts>,
    pub(crate) n_converged: Option<usize>,
    pub(crate) n_total: Option<usize>,
    pub(crate) n_failed: Option<usize>,
}

impl SpectrumDisplay {
    pub(crate) fn from_report(f: std::sync::Arc<nereids_analysis::FitReport>) -> Self {
        let estimate = |role| f.estimate(role);
        let value = |role| estimate(role).map(|e| e.value);
        let groups = &f.provenance.settings.spectrum.groups;
        let baseline = std::array::from_fn(|i| value(E::Normalization(i)).unwrap_or(f64::NAN));
        let physical = f.provenance.geometry.flight_path_m.is_some();
        Self {
            densities: groups
                .iter()
                .map(|g| value(E::Density(g)).unwrap_or(f64::NAN))
                .collect(),
            uncertainties: Some(
                groups
                    .iter()
                    .map(|g| {
                        estimate(E::Density(g))
                            .and_then(|e| e.standard_error)
                            .unwrap_or(f64::NAN)
                    })
                    .collect(),
            ),
            reduced_chi_squared: f
                .statistic
                .reduced(f.degrees_of_freedom)
                .unwrap_or(f64::NAN),
            converged: !f.termination.is_empty()
                && !matches!(
                    f.termination.as_str(),
                    nereids_analysis::ROUNDOFF | nereids_analysis::SEARCH_STOP
                ),
            iterations: f.iterations,
            termination: match f.termination.as_str() {
                "Statistical convergence" => Some("Statistical convergence"),
                "Step-size convergence" => Some("Step-size convergence"),
                nereids_analysis::SEARCH_STOP => Some(nereids_analysis::SEARCH_STOP),
                nereids_analysis::ROUNDOFF => Some(nereids_analysis::ROUNDOFF),
                "Stationary Poisson score" => Some(crate::quantity::COUNTS_CONVERGED),
                _ => None,
            },
            grid: Some(GridDiagnostics {
                bin_averaged: f.grid.bin_averaged,
                level: f.grid.level,
                max_shift: f.grid.max_shift,
            }),
            temperature_k: value(E::Temperature),
            temperature_k_unc: estimate(E::Temperature).and_then(|e| e.standard_error),
            anorm: baseline[0],
            background: std::array::from_fn(|i| value(E::Background(i)).unwrap_or(f64::NAN)),

            energy_scale_flight_path_m: value(E::FlightPath).filter(|_| physical),
            baseline: Some(baseline),
            baseline_e_ref_ev: Some(f.reference_energy_ev),
            warnings: f
                .provenance
                .scattering_limit
                .iter()
                .map(|v| v.warning.clone())
                .chain(f.provenance.light_time_note.iter().cloned())
                .collect(),
            metric: Default::default(),
            report: Some(f),
        }
    }
}

impl MapDisplay {
    pub(crate) fn outcomes(&self) -> String {
        let Some(c) = self.pixel_counts else {
            let total = self.n_total.map_or(String::new(), |n| format!(" / {n}"));
            let failed = self
                .n_failed
                .map_or(String::new(), |n| format!(" · failed: {n}"));
            return format!(
                "Converged: {}{total}{failed}. Other pixel outcomes unavailable.",
                self.n_converged
                    .map_or_else(|| "unknown".into(), |n| n.to_string())
            );
        };
        format!(
            "Converged: {} · stopped at round-off: {} · failed: {} · masked: {} · cancelled or unvisited: {}\nAmong fitted pixels: {} on a bound · {} with a parameter not estimable. These counts can overlap.",
            c.converged, c.roundoff, c.failed, c.masked, c.unfinished, c.on_bound, c.not_estimable
        )
    }

    pub(crate) fn has_fit(&self, p: (usize, usize)) -> bool {
        match &self.report {
            Some(map) => map.status.get(p) == Some(&nereids_analysis::FITTED),
            None => self.converged_map.get(p) == Some(&true),
        }
    }

    pub(crate) fn partial(&self) -> bool {
        self.report.as_ref().is_some_and(|r| !r.complete)
    }

    pub(crate) fn density_count(&self) -> usize {
        self.report.as_ref().map_or_else(
            || self.density_maps.len(),
            |m| m.provenance.settings.spectrum.groups.len(),
        )
    }

    pub(crate) fn density_plane(&self, index: usize, error: bool) -> Option<&Array2<f64>> {
        if let Some(map) = &self.report {
            let group = map.provenance.settings.spectrum.groups.get(index)?;
            let estimate = map.estimate(E::Density(group))?;
            return Some(if error {
                &estimate.standard_error
            } else {
                &estimate.value
            });
        }
        (if error {
            &self.uncertainty_maps
        } else {
            &self.density_maps
        })
        .get(index)
    }

    pub(crate) fn temperature_plane(&self) -> Option<&Array2<f64>> {
        match &self.report {
            Some(map) => map.estimate(E::Temperature).map(|e| &e.value),
            None => self.temperature_map.as_ref(),
        }
    }

    pub(crate) fn from_report(
        map: std::sync::Arc<nereids_analysis::MapReport>,
    ) -> (Self, Option<crate::counts::PixelFits>) {
        use nereids_analysis::pixel_status as code;
        let shape = map.status.dim();
        let labels = map
            .provenance
            .settings
            .spectrum
            .groups
            .iter()
            .map(|g| g.name.clone())
            .collect::<Vec<_>>();
        let converged_map = Array2::from_shape_fn(shape, |p| {
            map.status[p] == code::FITTED && map.termination[p] != nereids_analysis::ROUNDOFF_CODE
        });
        let c = nereids_analysis::pixel_counts(&map);
        let roundoff = c.roundoff;
        let counts = (map.provenance.settings.path == nereids_analysis::FitPath::Counts)
            .then(|| map.clone());
        let view = Self {
            chi_squared_map: map.reduced_statistics(),
            converged_map,
            warnings: (roundoff > 0)
                .then(|| format!("{roundoff} pixels retained estimates before convergence"))
                .into_iter()
                .chain(
                    map.provenance
                        .scattering_limit
                        .iter()
                        .map(|v| v.warning.clone()),
                )
                .chain(map.provenance.light_time_note.iter().cloned())
                .collect(),
            grid: Array2::from_shape_fn(shape, |p| {
                (map.status[p] == nereids_analysis::FITTED).then(|| GridDiagnostics {
                    bin_averaged: map.provenance.axis.kind
                        == nereids_io::spectrum::SpectrumValueKind::BinEdges,
                    level: usize::from(map.refinement_level[p]),
                    max_shift: map.max_shift[p].is_finite().then_some(map.max_shift[p]),
                })
            }),
            n_total: Some(map.status.len() - c.masked),
            n_converged: Some(c.converged),
            pixel_counts: Some(c),
            n_failed: Some(c.failed),
            isotope_labels: labels,
            metric: nereids_io::project::settings::SavedMetric::from_solver(
                if counts.is_some() {
                    "raw_counts"
                } else {
                    "normalized_transmission"
                },
                map.unweighted,
            ),
            report: Some(map.clone()),
            ..Default::default()
        };
        (view, counts)
    }
}
