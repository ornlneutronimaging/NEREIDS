use crate::fit::TransmissionError;
use crate::model::TransmissionModel;
use crate::{Instrument, Layout, Normalization, Parameter::Fixed};
use nereids_core::units::EnergyScale;
use nereids_endf::resonance::ResonanceData;
use nereids_physics::resolution::Resolution;

pub struct TraceWindow<'a> {
    /// Matrix isotopes with their areal densities in atoms per barn.
    pub matrix: &'a [(&'a ResonanceData, f64)],
    pub energies: &'a [f64],
    pub temperature_k: f64,
    pub resolution: Option<&'a Resolution>,
    /// Incident counts per bin.
    pub i0: f64,
    pub snr_threshold: f64,
}

pub struct TraceConfig<'a> {
    pub window: &'a TraceWindow<'a>,
    pub trace: &'a ResonanceData,
    /// Parts per million by atom, relative to total matrix areal density.
    pub trace_ppm: f64,
}

#[derive(Debug)]
pub struct TraceMetrics {
    pub energies: Vec<f64>,
    /// Absolute transmission contrast in energy order.
    pub delta_t_spectrum: Vec<f64>,
    pub peak_delta_t_per_ppm: f64,
    /// Energy of the largest absolute contrast, in eV.
    pub peak_energy_ev: f64,
    pub peak_snr: f64,
    pub detectable: bool,
    pub opaque_fraction: f64,
}

pub type TraceReport = Result<TraceMetrics, TransmissionError>;

struct Baseline<'a> {
    times: Vec<f64>,
    groups: Vec<Vec<(&'a ResonanceData, f64)>>,
    layout: Layout,
    matrix: Vec<f64>,
    trace_density: f64,
    opaque_fraction: f64,
}

const OPAQUE: f64 = 1e-15;

impl<'a> Baseline<'a> {
    fn new(w: &TraceWindow<'a>, ppm: f64) -> Result<Self, TransmissionError> {
        let total: f64 = w.matrix.iter().map(|p| p.1).sum();
        let trace_density = ppm * 1e-6 * total;
        if !trace_density.is_finite()
            || !ppm.is_finite()
            || ppm < 0.
            || !w.i0.is_finite()
            || w.i0 <= 0.
            || !w.snr_threshold.is_finite()
            || w.snr_threshold < 0.
            || !total.is_finite()
            || total <= 0.
            || w.matrix.iter().any(|p| p.1 < 0.)
            || w.energies.is_empty()
            || w.energies.iter().any(|e| !e.is_finite() || *e <= 0.)
            || w.energies.windows(2).any(|p| p[0] >= p[1])
        {
            return Err(TransmissionError::InvalidInput);
        }
        let path = w.resolution.map_or(1., Resolution::flight_path_m);
        let scale = EnergyScale::nominal(path);
        let times: Vec<_> = w.energies.iter().map(|&e| scale.tof_us(e)).collect();
        let groups: Vec<_> = w.matrix.iter().map(|&(r, _)| vec![(r, 1.)]).collect();
        let layout = Layout {
            densities: w.matrix.iter().map(|&(_, n)| Fixed(n)).collect(),
            temperature_k: Fixed(w.temperature_k),
            normalization: Normalization {
                reference_ev: 1.,
                coefficients: [Fixed(1.), Fixed(0.), Fixed(0.)],
            },
            background: [Fixed(0.); 5],
            time_zero_us: Fixed(0.),
            path_m: Fixed(path),
            instrument: w
                .resolution
                .map_or(Instrument::Gaussian([Fixed(0.); 3]), |r| {
                    Instrument::Fixed(r.clone())
                }),
        };
        let matrix = TransmissionModel::new(&times, &groups, layout.clone())
            .and_then(|m| m.predict(&[]))
            .map_err(TransmissionError::Model)?;
        let opaque_fraction =
            matrix.iter().filter(|&&t| t < OPAQUE).count() as f64 / matrix.len() as f64;
        Ok(Self {
            times,
            groups,
            layout,
            matrix,
            trace_density,
            opaque_fraction,
        })
    }

    fn report(&self, w: &TraceWindow<'_>, trace: &ResonanceData, ppm: f64) -> TraceReport {
        let mut groups = self.groups.clone();
        groups.push(vec![(trace, 1.)]);
        let mut layout = self.layout.clone();
        layout.densities.push(Fixed(self.trace_density));
        let combined = TransmissionModel::new(&self.times, &groups, layout)
            .and_then(|m| m.predict(&[]))
            .map_err(TransmissionError::Model)?;
        let delta_t_spectrum: Vec<_> = self
            .matrix
            .iter()
            .zip(combined)
            .map(|(m, t)| (m - t).abs())
            .collect();
        let (peak, &contrast) = delta_t_spectrum
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .unwrap();
        let peak_snr = delta_t_spectrum
            .iter()
            .zip(&self.matrix)
            .map(|(d, m)| d * (w.i0.sqrt() / m.max(OPAQUE).sqrt()))
            .fold(0., f64::max);
        Ok(TraceMetrics {
            energies: w.energies.to_vec(),
            peak_energy_ev: w.energies[peak],
            peak_delta_t_per_ppm: if ppm > 0. { contrast / ppm } else { 0. },
            delta_t_spectrum,
            peak_snr,
            detectable: peak_snr > w.snr_threshold,
            opaque_fraction: self.opaque_fraction,
        })
    }
}

pub fn trace_detectability(config: &TraceConfig<'_>) -> TraceReport {
    Baseline::new(config.window, config.trace_ppm)?.report(
        config.window,
        config.trace,
        config.trace_ppm,
    )
}

pub fn trace_detectability_survey(
    window: &TraceWindow<'_>,
    candidates: &[&ResonanceData],
    trace_ppm: f64,
) -> Result<Vec<(String, TraceMetrics)>, TransmissionError> {
    if candidates.is_empty() {
        return Err(TransmissionError::InvalidInput);
    }
    let baseline = Baseline::new(window, trace_ppm)?;
    let mut rows = Vec::with_capacity(candidates.len());
    for &trace in candidates {
        let isotope = trace.isotope;
        let symbol = isotope
            .element_symbol()
            .map(str::to_owned)
            .unwrap_or_else(|| format!("Z{}", isotope.z()));
        rows.push((
            format!("{symbol}-{}", isotope.a()),
            baseline.report(window, trace, trace_ppm)?,
        ));
    }
    rows.sort_by(|a, b| b.1.peak_snr.total_cmp(&a.1.peak_snr));
    Ok(rows)
}
