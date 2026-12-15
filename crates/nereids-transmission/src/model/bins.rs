use super::{EnergyScale, ModelError, Resolution};
use nereids_physics::doppler::EvaluationEnd;

use nereids_core::records::ScatteringLimit;
use nereids_physics::resolution::DetectorQuadrature;

pub(super) struct BinResponse {
    pub(super) grid: DetectorQuadrature,
    origin: f64,
    pub(super) source_energies: Vec<f64>,
    pub(super) energies: Vec<f64>,
    flux: Vec<f64>,
    mass: Vec<f64>,
}

impl BinResponse {
    pub(super) fn new(
        edges: &[f64],
        flux: Option<&[(f64, f64)]>,
        scale: EnergyScale,
        resolution: &Resolution,
        features: &[(f64, f64)],
        source_breaks: &[f64],
        level: usize,
        pre_origin_limit: f64,
        probes: &[Resolution],
        end: Option<EvaluationEnd>,
    ) -> Result<Self, ModelError> {
        let flight: Vec<_> = edges.iter().map(|t| t - scale.t0_us).collect();
        let mut knots: Vec<_> = flux
            .unwrap_or_default()
            .iter()
            .map(|&(t, _)| t - scale.t0_us)
            .collect();
        let nominal = EnergyScale::nominal(scale.flight_path_m);
        knots.extend(source_breaks.iter().map(|&e| nominal.tof_us(e)));
        let q = resolution.sample_quadrature(
            &flight,
            &knots,
            features,
            level,
            4,
            pre_origin_limit,
            Some(probes),
            end,
        )?;
        Self::from_grid(q, flux, scale)
    }

    pub(super) fn probe(
        &self,
        edges: &[f64],
        flux: Option<&[(f64, f64)]>,
        scale: EnergyScale,
        resolution: &Resolution,
        end: Option<EvaluationEnd>,
    ) -> Result<Self, ModelError> {
        let flight: Vec<_> = edges.iter().map(|&t| t - scale.t0_us).collect();
        let q = self
            .grid
            .translated_sample(resolution, &flight, self.origin - scale.t0_us, end)?;
        Self::from_grid(q, flux, scale)
    }

    fn from_grid(
        q: DetectorQuadrature,
        flux: Option<&[(f64, f64)]>,
        scale: EnergyScale,
    ) -> Result<Self, ModelError> {
        let nominal = EnergyScale::nominal(scale.flight_path_m);
        let source_energies = q
            .source_nodes()
            .iter()
            .map(|&t| nominal.energy_ev(t))
            .collect();
        let energies = q
            .grid
            .nodes()
            .iter()
            .map(|&t| nominal.energy_ev(t))
            .collect();
        let flux: Vec<_> = q
            .grid
            .nodes()
            .iter()
            .map(|&t| flux.map_or(1., |f| interpolate(f, t + scale.t0_us)))
            .collect();
        let mass = q.integrate(&flux)?;
        if mass.iter().any(|&x| !x.is_finite() || x <= 0.) {
            return Err(ModelError::InvalidConfiguration(
                "detector bin has zero or nonfinite incident flux",
            ));
        }
        Ok(Self {
            source_energies,
            energies,
            flux,
            mass,
            grid: q,
            origin: scale.t0_us,
        })
    }

    pub(super) fn average(&self, spectrum: &[f64]) -> Vec<f64> {
        let weighted: Vec<_> = spectrum
            .iter()
            .zip(&self.flux)
            .map(|(v, f)| v * f)
            .collect();
        let values = self
            .grid
            .integrate(&weighted)
            .expect("one value per incident node");
        values
            .iter()
            .zip(&self.mass)
            .rev()
            .map(|(v, m)| v / m)
            .collect()
    }
}

fn interpolate(points: &[(f64, f64)], time: f64) -> f64 {
    let i = points.partition_point(|&(t, _)| t < time);
    if i == 0 {
        return points[0].1;
    }
    if i == points.len() {
        return points[i - 1].1;
    }
    let (a, v) = points[i - 1];
    let (b, w) = points[i];
    v + (time - a) / (b - a) * (w - v)
}

impl super::Geometry {
    pub(super) fn truncated(&self) -> bool {
        matches!(&self.sampling, super::Sampling::Bins(b) if b.grid.max_pre_origin_fraction > 0.)
    }
}

impl super::TransmissionModel<'_> {
    pub(super) fn trial_geometry(
        &self,
        v: &super::Values<'_>,
        base: Option<&super::Geometry>,
    ) -> Result<super::Geometry, ModelError> {
        if self.edges.is_none() || base.is_some() {
            return self.geometry(v, base, &[]);
        }
        if let Some(anchor) = self.fixed_geometry.as_ref() {
            return self.geometry(v, Some(anchor), &[]);
        }
        let mut initial = super::Values::new(&self.start, self.plans.len());
        let direct = self.geometry(v, None, &[])?;
        if !direct.truncated() || initial.temperature == v.temperature && initial.scale == v.scale {
            return Ok(direct);
        }
        initial.widths = v.widths;
        match self.geometry(&initial, None, &[]) {
            Ok(anchor) => {
                drop(direct);
                self.geometry(v, Some(&anchor), &[])
            }
            // A wider pulse can require the longer flight time of the trial itself.
            Err(error) if error.infeasible_pulse() => Ok(direct),
            Err(error) => Err(error),
        }
    }

    pub(super) fn end(&self, t: f64) -> Result<Option<EvaluationEnd>, ModelError> {
        Ok(EvaluationEnd::common(
            self.plans.iter().flatten().map(|(p, _)| p.as_ref()),
            t,
        )?)
    }

    pub(crate) fn support(
        &self,
        p: &[f64],
        mask: Option<&[bool]>,
    ) -> Result<(f64, f64), ModelError> {
        let full = self.expand(p)?;
        let v = super::Values::new(&full, self.plans.len());
        let resolution = self
            .layout
            .instrument
            .build(v.widths, v.scale.flight_path_m)?;
        let mut minimum = f64::INFINITY;
        let Some(edges) = &self.edges else {
            let mut maximum = 0_f64;
            for (i, &t) in self.times_us.iter().enumerate() {
                if !mask.is_some_and(|m| m[self.row(i)]) {
                    let e = ScatteringLimit::energy_at(v.scale, t);
                    minimum = minimum.min(e);
                    maximum = maximum.max(e);
                }
            }
            if minimum.is_finite() {
                minimum = resolution.energy_bounds(minimum, maximum)?.0;
            }
            return Ok((0., minimum));
        };
        let flight: Vec<_> = edges.iter().map(|t| t - v.scale.t0_us).collect();
        let mut largest = 0.0_f64;
        let mut i = 0;
        let included = |i: usize| !mask.is_some_and(|m| m[self.row(m.len() - 1 - i)]);
        while i < flight.len() - 1 {
            if !included(i) {
                i += 1;
                continue;
            }
            let start = i;
            while i < flight.len() - 1 && included(i) {
                i += 1;
            }
            let w = resolution.sample_window(
                &flight[start..=i],
                self.pre_origin_limit,
                self.end(v.temperature)?,
            )?;
            largest = largest.max(w.max_pre_origin_fraction);
            let detector = if w.bounds.1 == flight[i] {
                edges[i]
            } else {
                w.bounds.1 + v.scale.t0_us
            };
            minimum = minimum.min(ScatteringLimit::energy_at(v.scale, detector));
        }
        Ok((largest, minimum))
    }
}

pub(super) fn validate_flux(
    edges: Option<&[f64]>,
    flux: Option<&[(f64, f64)]>,
    extend_flux_nearest: bool,
) -> Result<(), ModelError> {
    if !extend_flux_nearest
        && let (Some(e), Some(f)) = (edges, flux)
        && !f.is_empty()
        && (f[0].0 > e[0].min(e[e.len() - 1]) || f[f.len() - 1].0 < e[0].max(e[e.len() - 1]))
    {
        return Err(ModelError::InvalidConfiguration(
            "Supply incident flux across the bins or set extend_flux_nearest.",
        ));
    }
    if let Some(f) = flux
        && (edges.is_none()
            || f.is_empty()
            || f.iter()
                .any(|&(t, v)| !t.is_finite() || !v.is_finite() || v < 0.)
            || f.windows(2).any(|w| w[0].0 >= w[1].0))
    {
        return Err(ModelError::InvalidConfiguration(
            "incident flux requires bins and an increasing finite time axis with nonnegative rates",
        ));
    }
    Ok(())
}
