use super::*;

impl TransmissionModel<'_> {
    pub(super) fn difference(
        &self,
        p: &[f64],
        j: usize,
        base: &Geometry,
    ) -> Result<Vec<f64>, ModelError> {
        let c = &self.columns[j];
        let x = p[j];
        // A path perturbation of L Δt/t shifts a spectral feature by one detector bin.
        let scale = if c.role == Role::FlightPath && self.times_us.len() > 1 {
            let full = self.expand(p)?;
            let t0 = Values::new(&full, self.plans.len()).scale.t0_us;
            self.times_us
                .windows(2)
                .map(|w| x * (w[0] - w[1]) / (w[0] - t0))
                .fold(x, f64::min)
        } else {
            x.abs().max(1.0)
        };
        let mut nominal = f64::EPSILON.cbrt() * scale;
        for _ in 0..f64::MANTISSA_DIGITS {
            match self.difference_at(p, j, base, nominal) {
                Err(e) if e.invalid_shape() => nominal *= 0.5,
                result => return result,
            }
        }
        Err(ModelError::DifferenceStep(c.name.clone()))
    }

    fn difference_at(
        &self,
        p: &[f64],
        j: usize,
        base: &Geometry,
        nominal: f64,
    ) -> Result<Vec<f64>, ModelError> {
        let c = &self.columns[j];
        let x = p[j];
        let lower = x - c.lower;
        let upper = c.upper - x;
        let central = lower >= nominal && upper >= nominal;
        let (left, right) = if central {
            ((x - nominal).max(c.lower), (x + nominal).min(c.upper))
        } else {
            let far = if upper >= lower {
                (x + 2. * nominal).min(c.upper)
            } else {
                (x - 2. * nominal).max(c.lower)
            };
            (x.midpoint(far), far)
        };
        if left == x || right == x || left == right {
            return Err(ModelError::DifferenceStep(c.name.clone()));
        }
        let moderator = matches!(self.layout.instrument, Instrument::Moderator(_));
        // The identity point grid has linear interpolation corners. A symmetric pulse has zero slope at zero.
        let gaussian_point = self.edges.is_none()
            && matches!(self.layout.instrument, Instrument::Gaussian(_))
            && matches!(c.role, Role::Resolution(0 | 1));
        if x == 0.
            && !c.variance
            && (gaussian_point || moderator && matches!(c.role, Role::Resolution(4 | 5)))
        {
            return Ok(vec![0.; self.times_us.len()]);
        }
        let shared;
        let geometry = if moderator && matches!(c.role, Role::Resolution(_)) && self.edges.is_some()
        {
            let mut probes = Vec::new();
            for value in [left, right] {
                let mut trial = p.to_vec();
                trial[j] = value;
                let full = self.expand(&trial)?;
                let v = Values::new(&full, self.plans.len());
                match self
                    .layout
                    .instrument
                    .build(v.widths, v.scale.flight_path_m)
                {
                    Ok(r) => probes.push(r),
                    Err(e) if e.infeasible_pulse() => continue,
                    Err(e) => return Err(e),
                }
            }
            let full = self.expand(p)?;
            match self.geometry(&Values::new(&full, self.plans.len()), None, &probes) {
                Ok(g) => {
                    shared = g;
                    &shared
                }
                Err(ModelError::Resolution(ResolutionError::ResponseSize { .. })) => base,
                Err(e) => return Err(e),
            }
        } else {
            base
        };
        let probe = |value| {
            let mut trial = p.to_vec();
            trial[j] = value;
            // Away from the cutoff the clock stencil translates the current detector cells.
            let rebuild = (gaussian_point && x == 0. && c.variance)
                || c.role == Role::Temperature
                || matches!(c.role, Role::TimeZero | Role::FlightPath)
                    && (base.truncated() || self.edges.is_none() && !self.source_breaks.is_empty());
            self.evaluate(&trial, false, (!rebuild).then_some(geometry))
        };
        let mut samples = Vec::new();
        let mut domain = None;
        for value in [left, right] {
            match probe(value) {
                Ok(y) => samples.push((value, y)),
                Err(e) if e.infeasible_pulse() => domain = Some(e),
                Err(e) => return Err(e),
            }
        }
        if samples.is_empty() {
            return Err(domain.unwrap());
        }
        if samples.len() == 2 && central {
            let (b, yb) = samples.pop().unwrap();
            let (a, ya) = samples.pop().unwrap();
            return Ok(yb.iter().zip(ya).map(|(y, z)| (y - z) / (b - a)).collect());
        }
        let base = probe(x)?;
        let (first, y) = samples.remove(0);
        let h = first - x;
        let mut slope: Vec<_> = y.iter().zip(&base).map(|(y, z)| (y - z) / h).collect();
        if let Some((second, y)) = samples.pop() {
            let k = second - x;
            for ((m, y), z) in slope.iter_mut().zip(y).zip(base) {
                *m += (*m - (y - z) / k) * h / (k - h);
            }
        }
        Ok(slope)
    }
}
