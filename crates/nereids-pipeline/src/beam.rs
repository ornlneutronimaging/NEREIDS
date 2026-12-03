//! The beam before the sample: neutrons per µs of flight time.

use crate::error::PipelineError;

/// Time on the edges' clock, in µs, that every beam's knots are placed from.
pub(crate) const BEAM_ORIGIN_US: f64 = 0.0;

/// `ln φ(u)`, the logarithm of the beam per µs at `u`, the time on the time
/// edges' clock at which a neutron arrives without the pulse's delay, as a
/// uniform cubic B-spline in `x = ln u` over
/// [`knot_span_us`](Self::knot_span_us).  Faster than that span, `ln φ`
/// continues from the spline's value and slope at the first knot with the
/// spline's mean curvature over the span, so a beam whose curvature changes
/// across the span is continued with its mean; slower, the last interval's
/// cubic continues.  The curve is the beam only over the times a fit
/// integrates.  A beam with a held curvature ([`Self::held_curvature`])
/// continues from its value and slope at the first knot with that curvature.
#[derive(Debug, Clone, PartialEq)]
pub struct BeamSpline {
    u_low: f64,
    u_high: f64,
    x_low: f64,
    x_high: f64,
    coefficients: Vec<f64>,
    floor: f64,
    curvature: Option<f64>,
}

impl BeamSpline {
    pub(crate) fn constant(u_low: f64, u_high: f64, per_us: f64) -> Self {
        Self {
            u_low,
            u_high,
            x_low: u_low.ln(),
            x_high: u_high.ln(),
            coefficients: vec![per_us.ln(); 4],
            floor: f64::NEG_INFINITY,
            curvature: None,
        }
    }

    /// The spline with its present mean curvature held before the first knot.
    ///
    /// Later coefficients move the curve there only through its value and
    /// slope at the first knot.  A curvature already held is kept.
    pub(crate) fn with_held_curvature(&self) -> Self {
        let c = &self.coefficients;
        let n = self.intervals();
        let h = (self.x_high - self.x_low) / n as f64;
        let own = (c[n + 2] - c[n] - (c[2] - c[0])) / (2.0 * n as f64 * h * h);
        Self {
            curvature: Some(self.curvature.unwrap_or(own)),
            ..self.clone()
        }
    }

    /// The curvature of `ln φ` in `ln u` held before the first knot.
    ///
    /// A fit takes it as known: its covariance holds no term for it.
    #[must_use]
    pub fn held_curvature(&self) -> Option<f64> {
        self.curvature
    }

    /// The spline whose fitted coefficients stay at or above `floor`.
    pub(crate) fn above(self, floor: f64) -> Self {
        Self { floor, ..self }
    }

    /// The lowest value a fit allows a coefficient.
    pub(crate) fn floor(&self) -> f64 {
        self.floor
    }

    pub(crate) fn with_coefficients(&self, coefficients: &[f64]) -> Self {
        Self {
            coefficients: coefficients.to_vec(),
            ..self.clone()
        }
    }

    pub(crate) fn refined(&self) -> Self {
        let c = &self.coefficients;
        let coefficients = (0..2 * c.len() - 3)
            .map(|p| {
                let i = p / 2;
                if p % 2 == 0 {
                    0.5 * (c[i] + c[i + 1])
                } else {
                    (c[i] + 6.0 * c[i + 1] + c[i + 2]) / 8.0
                }
            })
            .collect();
        Self {
            coefficients,
            ..self.clone()
        }
    }

    /// Build the spline with `coefficients` of `ln φ` over `knot_span_us`.
    ///
    /// A fitted beam's [`Self::knot_span_us`], [`Self::coefficients`] and
    /// [`Self::held_curvature`] give a beam equal to it at every time.
    /// `held_curvature` is held before the first knot; `None` continues the
    /// spline with its mean curvature.
    ///
    /// # Errors
    /// [`PipelineError::InvalidParameter`] unless the span, in µs, is finite
    /// with `0 < low < high`, its ends differ in `ln u`, there are four or
    /// more finite coefficients, and a held curvature is finite.
    pub fn new(
        knot_span_us: (f64, f64),
        coefficients: Vec<f64>,
        held_curvature: Option<f64>,
    ) -> Result<Self, PipelineError> {
        let (low, high) = knot_span_us;
        let (x_low, x_high) = (low.ln(), high.ln());
        if !(low > 0.0 && x_low < x_high && high.is_finite())
            || coefficients.len() < 4
            || !coefficients.iter().all(|c| c.is_finite())
        {
            return Err(PipelineError::InvalidParameter(format!(
                "a beam needs knots over 0 < low < high µs and four or more finite coefficients, \
                 got {knot_span_us:?} and {} coefficients",
                coefficients.len()
            )));
        }
        if held_curvature.is_some_and(|curvature| !curvature.is_finite()) {
            return Err(PipelineError::InvalidParameter(format!(
                "a beam's held curvature must be finite, got {held_curvature:?}"
            )));
        }
        Ok(Self {
            u_low: low,
            u_high: high,
            x_low,
            x_high,
            coefficients,
            floor: f64::NEG_INFINITY,
            curvature: held_curvature,
        })
    }

    /// Number of spline intervals; there are three more coefficients.
    #[must_use]
    pub fn intervals(&self) -> usize {
        self.coefficients.len() - 3
    }

    /// The spline's coefficients.
    #[must_use]
    pub fn coefficients(&self) -> &[f64] {
        &self.coefficients
    }

    /// The times on the edges' clock, in µs, the knots span.
    #[must_use]
    pub fn knot_span_us(&self) -> (f64, f64) {
        (self.u_low, self.u_high)
    }

    /// `(index, weight)` pairs of the part of `ln φ(u)` linear in the coefficients.
    ///
    /// `ln φ(u) = Σ weight · coefficients[index]` plus [`Self::log_offset`],
    /// for `u_us > 0`; an index may appear more than once.
    #[must_use]
    pub fn basis(&self, u_us: f64) -> [(usize, f64); 5] {
        let n = self.intervals();
        let h = (self.x_high - self.x_low) / n as f64;
        let s = (u_us.ln() - self.x_low) / h;
        if s < 0.0 && self.curvature.is_some() {
            return [
                (0, 1.0 / 6.0 - s / 2.0),
                (1, 2.0 / 3.0),
                (2, 1.0 / 6.0 + s / 2.0),
                (0, 0.0),
                (0, 0.0),
            ];
        }
        if s < 0.0 {
            let mean_curvature = s * s / (4.0 * n as f64);
            return [
                (0, 1.0 / 6.0 - s / 2.0 + mean_curvature),
                (1, 2.0 / 3.0),
                (2, 1.0 / 6.0 + s / 2.0 - mean_curvature),
                (n, -mean_curvature),
                (n + 2, mean_curvature),
            ];
        }
        let first = (s.floor() as usize).min(n - 1);
        let t = s - first as f64;
        [
            (first, (1.0 - t).powi(3) / 6.0),
            (first + 1, (3.0 * t.powi(3) - 6.0 * t * t + 4.0) / 6.0),
            (
                first + 2,
                (-3.0 * t.powi(3) + 3.0 * t * t + 3.0 * t + 1.0) / 6.0,
            ),
            (first + 3, t.powi(3) / 6.0),
            (first, 0.0),
        ]
    }

    /// The part of `ln φ(u)` no coefficient carries, for `u_us > 0`: a held
    /// curvature's bend before the first knot, else 0.
    #[must_use]
    pub fn log_offset(&self, u_us: f64) -> f64 {
        let dx = u_us.ln() - self.x_low;
        match self.curvature {
            Some(curvature) if dx < 0.0 => 0.5 * curvature * dx * dx,
            _ => 0.0,
        }
    }

    /// The derivative of [`Self::log_offset`] at `u_us > 0`, in 1/µs.
    #[must_use]
    pub fn log_offset_slope(&self, u_us: f64) -> f64 {
        let dx = u_us.ln() - self.x_low;
        match self.curvature {
            Some(curvature) if dx < 0.0 => curvature * dx / u_us,
            _ => 0.0,
        }
    }

    /// `(index, weight)` pairs of the derivative of [`Self::basis`], in 1/µs.
    ///
    /// `d ln φ/du = Σ weight · coefficients[index]` plus
    /// [`Self::log_offset_slope`], for `u_us > 0`.
    #[must_use]
    pub fn basis_slope(&self, u_us: f64) -> [(usize, f64); 5] {
        let n = self.intervals();
        let h = (self.x_high - self.x_low) / n as f64;
        let ds_du = 1.0 / (h * u_us);
        let s = (u_us.ln() - self.x_low) / h;
        if s < 0.0 && self.curvature.is_some() {
            return [
                (0, -0.5 * ds_du),
                (2, 0.5 * ds_du),
                (0, 0.0),
                (0, 0.0),
                (0, 0.0),
            ];
        }
        if s < 0.0 {
            let curvature_slope = s / (2.0 * n as f64);
            return [
                (0, (-0.5 + curvature_slope) * ds_du),
                (1, 0.0),
                (2, (0.5 - curvature_slope) * ds_du),
                (n, -curvature_slope * ds_du),
                (n + 2, curvature_slope * ds_du),
            ];
        }
        let first = (s.floor() as usize).min(n - 1);
        let t = s - first as f64;
        [
            (first, -(1.0 - t).powi(2) / 2.0 * ds_du),
            (first + 1, (3.0 * t * t - 4.0 * t) / 2.0 * ds_du),
            (first + 2, (-3.0 * t * t + 2.0 * t + 1.0) / 2.0 * ds_du),
            (first + 3, t * t / 2.0 * ds_du),
            (first, 0.0),
        ]
    }

    /// The beam per µs at time `u_us > 0` on the edges' clock.
    #[must_use]
    pub fn per_us(&self, u_us: f64) -> f64 {
        let carried: f64 = (self.basis(u_us).iter())
            .map(|&(i, w)| w * self.coefficients[i])
            .sum();
        (carried + self.log_offset(u_us)).exp()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wavy() -> BeamSpline {
        let spline = BeamSpline::constant(280.0, 470.0, 1.0).refined().refined();
        let c: Vec<f64> = (0..spline.coefficients().len())
            .map(|i| (i as f64 * 0.7).sin())
            .collect();
        spline.with_coefficients(&c)
    }

    fn ln_beam(spline: &BeamSpline, u: f64) -> f64 {
        spline.per_us(u).ln()
    }

    #[test]
    fn a_held_curvature_keeps_the_curve_and_the_last_coefficients_do_not_move_it_before_the_knots()
    {
        let spline = wavy();
        let held = spline.with_held_curvature();
        for u in [150.0, 250.0, 279.0, 300.0, 469.0, 500.0] {
            let (a, b) = (ln_beam(&spline, u), ln_beam(&held, u));
            assert!((a - b).abs() < 1e-12, "at {u} µs: {a} became {b}");
        }
        let mut c = held.coefficients().to_vec();
        let last = c.len() - 1;
        (c[last - 2], c[last]) = (c[last - 2] + 3.0, c[last] - 30.0);
        let moved = held.with_coefficients(&c);
        assert_eq!(moved.held_curvature(), held.held_curvature());
        for u in [150.0, 250.0, 279.0] {
            let (a, b) = (ln_beam(&held, u), ln_beam(&moved, u));
            assert!((a - b).abs() < 1e-12, "at {u} µs: {a} became {b}");
            let free = ln_beam(&spline.with_coefficients(&c), u) - ln_beam(&spline, u);
            assert!(free.abs() > 1e-3, "at {u} µs: {free}");
        }
        // The slope at the first knot still turns the curve before it.
        c[0] -= 0.4;
        let turned = held.with_coefficients(&c);
        assert!((ln_beam(&turned, 250.0) - ln_beam(&moved, 250.0)).abs() > 0.1);
        let refined = held.refined();
        assert_eq!(refined.held_curvature(), held.held_curvature());
        assert!((ln_beam(&refined, 200.0) - ln_beam(&held, 200.0)).abs() < 1e-12);
    }

    #[test]
    fn a_beam_rebuilt_from_its_knot_span_coefficients_and_held_curvature_is_the_same_beam() {
        // ln then exp need not return this span's low end.
        let span: (f64, f64) = (4.012292946936003, 4.012392946936003);
        for curvature in [None, Some(-0.7)] {
            let beam = BeamSpline::new(span, vec![0.0, 1.0, 2.0, 3.0], curvature).expect("a beam");
            let rebuilt = BeamSpline::new(
                beam.knot_span_us(),
                beam.coefficients().to_vec(),
                beam.held_curvature(),
            )
            .expect("a beam");
            assert_eq!(beam.knot_span_us(), span);
            assert_eq!(rebuilt, beam);
        }
    }

    #[test]
    fn the_basis_slope_is_the_derivative_of_ln_beam() {
        for spline in [wavy(), wavy().with_held_curvature()] {
            slope_is_the_derivative(&spline);
        }
    }

    fn slope_is_the_derivative(spline: &BeamSpline) {
        for u in [250.0, 279.0, 300.0, 333.3, 400.0, 469.0, 500.0] {
            let h = 1e-4;
            let central = (ln_beam(spline, u + h) - ln_beam(spline, u - h)) / (2.0 * h);
            let carried: f64 = spline
                .basis_slope(u)
                .iter()
                .map(|&(i, w)| w * spline.coefficients()[i])
                .sum();
            let slope = carried + spline.log_offset_slope(u);
            assert!(
                (slope - central).abs() <= 1e-8 * central.abs().max(1e-3),
                "{u}: {slope} vs {central}"
            );
        }
    }

    #[test]
    fn the_coefficients_of_a_cubic_in_ln_u_reproduce_it() {
        let (u_low, u_high) = (280.0, 470.0);
        let [a, b, c, d] = [3.0, -0.7, 1.9, -2.3];
        let coefficients = [-1.0, 0.0, 1.0, 2.0]
            .map(|k: f64| a + b * k + c * (k * k - 1.0 / 3.0) + d * (k.powi(3) - k));
        let beam = BeamSpline::constant(u_low, u_high, 1.0).with_coefficients(&coefficients);
        for step in 0..=40 {
            let u = u_low * (u_high / u_low).powf(f64::from(step) / 40.0);
            let t = (u / u_low).ln() / (u_high / u_low).ln();
            let expected = a + b * t + c * t * t + d * t.powi(3);
            assert!((ln_beam(&beam, u) - expected).abs() < 1e-12, "{u}");
        }
    }

    #[test]
    fn refining_keeps_the_curve_inside_and_below_the_knots() {
        let spline = wavy();
        let refined = spline.refined();
        assert_eq!(refined.intervals(), 2 * spline.intervals());
        for k in 0..400 {
            let u = 150.0 * (600.0_f64 / 150.0).powf(f64::from(k) / 399.0);
            let (a, b) = (ln_beam(&spline, u), ln_beam(&refined, u));
            assert!((a - b).abs() < 1e-12, "at {u} µs: {a} became {b}");
        }
    }

    fn slope_at_first_node(f: &dyn Fn(f64) -> f64, nodes: [f64; 4]) -> f64 {
        let mut d = nodes.map(f);
        for k in 1..4 {
            for i in (k..4).rev() {
                d[i] = (d[i] - d[i - 1]) / (nodes[i] - nodes[i - k]);
            }
        }
        d[1] + (nodes[0] - nodes[1]) * (d[2] + d[3] * (nodes[0] - nodes[2]))
    }

    #[test]
    fn below_the_knots_the_curve_continues_with_the_mean_curvature() {
        let (x_low, x_high) = (280.0_f64.ln(), 470.0_f64.ln());
        let mut spline = BeamSpline::constant(280.0, 470.0, 1.0);
        for _ in 0..3 {
            let c: Vec<f64> = (0..spline.coefficients().len())
                .map(|i| (i as f64 * 0.7).sin())
                .collect();
            let wavy = spline.with_coefficients(&c);
            let f = |x: f64| ln_beam(&wavy, x.exp());
            let h = (x_high - x_low) / wavy.intervals() as f64;
            let within = |end: f64, toward: f64| {
                [0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0].map(|k| end + toward * k * h)
            };
            let slope_low = slope_at_first_node(&f, within(x_low, 1.0));
            let slope_high = slope_at_first_node(&f, within(x_high, -1.0));
            let curvature = (slope_high - slope_low) / (x_high - x_low);
            for dx in [-0.05, -0.2, -0.4] {
                let expected = f(x_low) + slope_low * dx + curvature * dx * dx / 2.0;
                assert!(
                    (f(x_low + dx) - expected).abs() < 1e-9 * (1.0 + expected.abs()),
                    "{} intervals, {dx}: {} vs {expected}",
                    wavy.intervals(),
                    f(x_low + dx)
                );
            }
            spline = spline.refined();
        }
    }
}
