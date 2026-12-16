use super::*;

pub fn detectability<K>(
    matrix: &[(ResonanceData, f64)],
    traces: impl IntoIterator<Item = (K, ResonanceData, f64)>,
    energies: &[f64],
    temperature_k: f64,
    response: &InstrumentResponse,
    i0: f64,
    snr_threshold: f64,
) -> (Vec<(K, DetectabilityReport)>, Vec<(K, AnalysisError)>) {
    use nereids_transmission::detectability::{TraceConfig, TraceWindow, trace_detectability};
    let members = matrix.iter().map(|(rd, n)| (rd, *n)).collect::<Vec<_>>();
    let response = response.for_prediction();
    let window = TraceWindow {
        matrix: &members,
        energies,
        temperature_k,
        resolution: response.resolution(),
        i0,
        snr_threshold,
    };
    let mut results = Vec::new();
    let mut errors = Vec::new();
    for (name, trace, trace_ppm) in traces {
        let invalid = if !trace_ppm.is_finite() || trace_ppm < 0. {
            Some("Trace concentration must be finite and nonnegative.")
        } else if !i0.is_finite() || i0 <= 0. {
            Some("Incident counts must be finite and positive.")
        } else if !snr_threshold.is_finite() || snr_threshold < 0. {
            Some("The signal-to-noise threshold must be finite and nonnegative.")
        } else {
            None
        };
        if let Some(message) = invalid {
            errors.push((name, AnalysisError::Input(message.into())));
            continue;
        }
        let provenance = || response.at_temperature(temperature_k, energies, matrix, Some(&trace));
        let result = trace_detectability(&TraceConfig {
            window: &window,
            trace: &trace,
            trace_ppm,
        })
        .map_err(analysis_error)
        .and_then(|m| Ok((m, provenance()?)));
        match result {
            Ok((m, provenance)) => results.push((
                name,
                DetectabilityReport {
                    provenance,
                    energies: m.energies,
                    delta_t_spectrum: m.delta_t_spectrum,
                    peak_delta_t_per_ppm: m.peak_delta_t_per_ppm,
                    peak_energy_ev: m.peak_energy_ev,
                    peak_snr: m.peak_snr,
                    detectable: m.detectable,
                    opaque_fraction: m.opaque_fraction,
                    threshold: snr_threshold / i0.sqrt(),
                    opaque: m.opaque_fraction > 0.5,
                },
            )),
            Err(e) => errors.push((name, e)),
        }
    }
    results.sort_by(|(_, a), (_, b)| b.peak_snr.total_cmp(&a.peak_snr));
    (results, errors)
}
