use super::folded_pulse::FoldedPulse;
use super::{Kernel, ResolutionError, TabulatedResolution};

// h / √(2 mₙ e) in Å √eV, CODATA 2018.
const LAMBDA_ANGSTROM_FACTOR: f64 = 0.286_014_353_413_041_5;

const DEFAULT_N_ENERGIES: usize = 64;

const DEFAULT_N_TAU: usize = 600;

const MIN_N_TAU: usize = 8;

const GAUSS_REACH_SIGMAS: f64 = 8.0;

const FAST_REACH_E_FOLDS: f64 = 48.0;

const SLOW_REACH_E_FOLDS: f64 = 38.0;

const MAX_TAU_SAMPLES: usize = 19456;

#[inline]
fn storage_series(u: f64) -> f64 {
    let mut term = 1.0 / 6.0;
    let mut sum = term;
    for n in 1.. {
        let k = f64::from(n);
        term *= -u * (k + 2.0) / (k * (k + 3.0));
        let next = sum + term;
        if next == sum {
            break;
        }
        sum = next;
    }
    sum
}

#[must_use]
pub(super) fn ic_pulse(alpha: f64, beta: f64, r: f64, tau: f64) -> f64 {
    if !tau.is_finite() || tau < 0.0 {
        return 0.0;
    }
    let at = alpha * tau;
    let prompt_shape = if at > 745.0 {
        0.0
    } else {
        0.5 * at * at * (-at).exp()
    };
    let fast = alpha * prompt_shape;
    if r <= 0.0 {
        return fast;
    }
    let u = (alpha - beta) * tau;
    let slow_shape = if u.abs() <= 1.0 {
        if at > 745.0 {
            0.0
        } else {
            at.powi(3) * (-beta * tau).exp() * storage_series(u)
        }
    } else {
        let ratio = alpha / (alpha - beta);
        let atten = (-at).exp();
        let linear = if at > 745.0 { 0.0 } else { at * atten };
        ratio * (ratio * (ratio * ((-beta * tau).exp() - atten) - linear) - prompt_shape)
    };
    let slow = beta * slow_shape;
    (1.0 - r) * fast + r * slow
}

pub(super) struct Pulse {
    pub(super) alpha: f64,
    pub(super) beta: f64,
    pub(super) r: f64,
}

impl Pulse {
    pub(super) fn horizon(&self) -> f64 {
        FAST_REACH_E_FOLDS / self.alpha
            + if self.r > 0.0 {
                SLOW_REACH_E_FOLDS / self.beta
            } else {
                0.0
            }
    }

    fn tail_quantile(&self, tolerance: f64) -> f64 {
        let mut low = 0.0;
        let mut high = FAST_REACH_E_FOLDS / self.alpha;
        while high.is_finite() && self.survival(high) > tolerance {
            low = high;
            high *= 2.0;
        }
        for _ in 0..52 {
            let mid = low + 0.5 * (high - low);
            if self.survival(mid) > tolerance {
                low = mid;
            } else {
                high = mid;
            }
        }
        high
    }

    pub(super) fn mean_survival(
        &self,
        start: f64,
        width: f64,
        rule: &super::FlightTimeGrid,
        horizon: f64,
        survival: impl Fn(f64) -> f64,
    ) -> f64 {
        let mut offset = 0.;
        let end = width.min((horizon - start).max(0.));
        let mut panel = 1. / self.alpha;
        let mut total = 0.;
        while offset < end {
            let h = panel.min(end - offset);
            total += h * rule
                .nodes()
                .iter()
                .zip(rule.weights())
                .map(|(&x, &w)| w * survival(h.mul_add(x, start + offset)))
                .sum::<f64>();
            offset += h;
            panel *= 2.;
        }
        total / width
    }

    pub(super) fn survival(&self, t: f64) -> f64 {
        if t <= 0.0 {
            return 1.0;
        }
        if t >= 2.0 * self.horizon() {
            return 0.0;
        }
        let at = self.alpha * t;
        let prompt = if at > 745.0 {
            0.0
        } else {
            (-at).exp() * (1.0 + at + 0.5 * at * at)
        };
        let storage = if self.r > 0.0 {
            self.r * ic_pulse(self.alpha, self.beta, 1.0, t) / self.beta
        } else {
            0.0
        };
        (prompt + storage).clamp(0.0, 1.0)
    }

    pub(super) fn probability(&self, lo: f64, hi: f64) -> f64 {
        (self.survival(lo) - self.survival(hi)).max(0.0)
    }
}

#[derive(Debug, Clone, PartialEq)]
/// Energy dependence of a moderator rate or storage fraction.
pub enum EnergyLaw {
    Const(f64),
    /// a0 √E + a1, with E in eV.
    SqrtE {
        a0: f64,
        a1: f64,
    },
    /// Reciprocal of a0 + a1 λ, with wavelength in ångström.
    InverseLambda {
        a0: f64,
        a1: f64,
    },
    /// Exponential attenuation with a decay energy in meV.
    ExpMilliEv {
        kappa: f64,
    },
}

impl EnergyLaw {
    #[must_use]
    pub fn eval(&self, energy_ev: f64) -> f64 {
        let e = energy_ev.max(0.0);
        match *self {
            EnergyLaw::Const(c) => c,
            EnergyLaw::SqrtE { a0, a1 } => a0 * e.sqrt() + a1,
            EnergyLaw::InverseLambda { a0, a1 } => {
                let lambda = if e > 0.0 {
                    LAMBDA_ANGSTROM_FACTOR / e.sqrt()
                } else {
                    f64::INFINITY
                };
                1.0 / (a0 + a1 * lambda)
            }
            EnergyLaw::ExpMilliEv { kappa } => (-(e * 1000.0) / kappa).exp(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct IkedaCarpenterParams {
    /// Prompt rate in inverse microseconds.
    pub alpha: EnergyLaw,
    /// Storage rate in inverse microseconds.
    pub beta: f64,
    /// Storage fraction between zero and one.
    pub r: EnergyLaw,
    /// Gaussian proton-burst standard deviation in microseconds.
    pub burst_sigma_us: Option<f64>,
    /// Triangular channel full width at half maximum in microseconds.
    pub channel_fwhm_us: Option<f64>,
}

impl IkedaCarpenterParams {
    #[must_use]
    pub fn constant(alpha: f64, beta: f64, r: f64) -> Self {
        Self {
            alpha: EnergyLaw::Const(alpha),
            beta,
            r: EnergyLaw::Const(r),
            burst_sigma_us: None,
            channel_fwhm_us: None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct SynthesisGrid {
    pub e_min_ev: f64,
    pub e_max_ev: f64,
    pub n_energies: usize,
    /// Number of samples across the prompt pulse, at least eight.
    pub n_tau: usize,
}

impl SynthesisGrid {
    #[must_use]
    pub fn new(e_min_ev: f64, e_max_ev: f64) -> Self {
        Self {
            e_min_ev,
            e_max_ev,
            n_energies: DEFAULT_N_ENERGIES,
            n_tau: DEFAULT_N_TAU,
        }
    }
}

#[derive(Debug, Clone)]
pub struct IkedaCarpenter {
    pub coverage: super::KernelCoverage,
    pub automatic: bool,
    params: IkedaCarpenterParams,
    grid: SynthesisGrid,
    pub(super) flight_path_m: f64,
    refs: std::sync::Arc<[f64]>,
    delay_bounds: std::sync::Arc<[(f64, f64)]>,
}

impl IkedaCarpenter {
    /// Construct a moderator with positive finite rates and a storage fraction in [0, 1].
    ///
    /// Outside the synthesis grid, endpoint rates require explicit nearest coverage. Burst and channel widths are symmetric folds of the emission delay.
    pub fn new(
        params: IkedaCarpenterParams,
        flight_path_m: f64,
        grid: &SynthesisGrid,
    ) -> Result<Self, ResolutionError> {
        if !flight_path_m.is_finite() || flight_path_m <= 0.0 {
            return Err(ResolutionError::InvalidFlightPath);
        }
        if grid.n_energies < 2 {
            return Err(ResolutionError::InvalidFormat(format!(
                "n_energies must be >= 2, got {}",
                grid.n_energies
            )));
        }
        if grid.n_tau < MIN_N_TAU {
            return Err(ResolutionError::InvalidFormat(format!(
                "n_tau must be >= {MIN_N_TAU}, got {}",
                grid.n_tau
            )));
        }
        if !grid.e_min_ev.is_finite()
            || !grid.e_max_ev.is_finite()
            || grid.e_min_ev <= 0.0
            || grid.e_max_ev <= grid.e_min_ev
        {
            return Err(ResolutionError::InvalidFormat(format!(
                "Require finite 0 < e_min < e_max, got [{}, {}]",
                grid.e_min_ev, grid.e_max_ev
            )));
        }
        if !params.beta.is_finite() || params.beta <= 0.0 {
            return Err(ResolutionError::InvalidRate);
        }

        let ln_lo = grid.e_min_ev.ln();
        let ln_hi = grid.e_max_ev.ln();
        let denom = (grid.n_energies - 1) as f64;
        let mut ref_energies: Vec<f64> = (0..grid.n_energies)
            .map(|i| (ln_lo + (i as f64 / denom) * (ln_hi - ln_lo)).exp())
            .collect();

        ref_energies[0] = grid.e_min_ev;
        ref_energies[grid.n_energies - 1] = grid.e_max_ev;
        super::validate_reference_times(&ref_energies, flight_path_m)?;
        if ref_energies.iter().any(|&e| {
            let a = params.alpha.eval(e);
            !a.is_finite() || a <= 0.0
        }) {
            return Err(ResolutionError::InvalidRate);
        }
        if let Some(&bad) = ref_energies.iter().find(|&&e| {
            let r = params.r.eval(e);
            !r.is_finite() || !(0.0..=1.0).contains(&r)
        }) {
            return Err(ResolutionError::InvalidFormat(format!(
                "Ikeda–Carpenter R(E) must be in [0, 1], but R({bad}) = {} is not",
                params.r.eval(bad)
            )));
        }
        for (name, v) in [
            ("burst_sigma_us", params.burst_sigma_us),
            ("channel_fwhm_us", params.channel_fwhm_us),
        ] {
            if let Some(x) = v
                && (!x.is_finite() || x < 0.0)
            {
                return Err(ResolutionError::InvalidFormat(format!(
                    "Ikeda–Carpenter {name} must be finite and >= 0, got {x}"
                )));
            }
        }

        let mut result = Self {
            coverage: Default::default(),
            automatic: false,
            params,
            grid: grid.clone(),
            flight_path_m,
            refs: ref_energies.into(),
            delay_bounds: Default::default(),
        };
        result.delay_bounds = (0..=result.ref_energies().len())
            .map(|i| result.delay_range(i))
            .collect();
        Ok(result)
    }

    pub fn synthesis_grid(&self) -> &SynthesisGrid {
        &self.grid
    }

    pub fn tabulated(&self) -> Result<TabulatedResolution, ResolutionError> {
        let kernels = self
            .refs
            .iter()
            .map(|&e| synth_kernel(&self.params, self.grid.n_tau, e))
            .collect::<Result<_, _>>()?;
        let mut table =
            TabulatedResolution::from_kernels(self.refs.to_vec(), kernels, self.flight_path_m)?;
        if self.coverage.allows_nearest() {
            table.coverage = super::KernelCoverage::nearest();
        }
        Ok(table)
    }

    #[must_use]
    pub fn params(&self) -> &IkedaCarpenterParams {
        &self.params
    }

    #[must_use]
    pub fn flight_path_m(&self) -> f64 {
        self.flight_path_m
    }

    #[must_use]
    pub fn ref_energies(&self) -> &[f64] {
        &self.refs
    }

    pub(super) fn analytic(&self) -> bool {
        margin_of(&self.params) == 0.
    }

    pub(super) fn check_range(&self, low: f64, high: f64) -> Result<(), ResolutionError> {
        if self.automatic {
            for e in [low, high] {
                let p = self.pulse(e);
                if !p.alpha.is_finite() || p.alpha <= 0. {
                    return Err(ResolutionError::InvalidRate);
                }
                if !(0.0..=1.0).contains(&p.r) {
                    return Err(ResolutionError::InvalidFormat(
                        "Choose a storage fraction between zero and one.".into(),
                    ));
                }
            }
            return Ok(());
        }
        self.coverage.check(
            "moderator grid",
            &[self.grid.e_min_ev, self.grid.e_max_ev],
            low,
            high,
        )
    }

    pub(super) fn energy(&self, energy: f64) -> f64 {
        let refs = self.ref_energies();
        if self.automatic {
            // The diagnostic below light arrival holds the last representable pulse.
            let e = if energy == f64::MAX {
                let scale = nereids_core::units::EnergyScale::nominal(self.flight_path_m());
                scale.energy_ev(scale.light_time_us().next_up())
            } else {
                energy
            };
            let p = self.pulse(e);
            if p.alpha.is_finite() && p.alpha > 0. && (0.0..=1.0).contains(&p.r) {
                return e;
            }
        }
        energy.clamp(refs[0], refs[refs.len() - 1])
    }

    pub(super) fn kernel(&self, energy: f64) -> Kernel<'_> {
        let energy = self.energy(energy);
        let pulse = self.pulse(energy);
        if self.analytic() {
            Kernel::Pulse(pulse)
        } else {
            Kernel::Folded(FoldedPulse {
                pulse,
                sigma: self.params.burst_sigma_us.unwrap_or(0.),
                channel: self.params.channel_fwhm_us.unwrap_or(0.),
            })
        }
    }

    fn pulse(&self, e: f64) -> Pulse {
        Pulse {
            alpha: self.params.alpha.eval(e),
            beta: self.params.beta,
            r: self.params.r.eval(e),
        }
    }

    pub(super) fn decreasing_after(&self) -> f64 {
        let refs = self.ref_energies();
        let a = self.pulse(refs[0]);
        let b = self.pulse(self.energy(f64::MAX));
        let slow = Pulse {
            alpha: a.alpha.min(b.alpha),
            beta: a.beta,
            r: a.r.max(b.r),
        };
        let analytic = 3.
            / if slow.r == 0. {
                slow.alpha
            } else {
                slow.alpha.min(slow.beta)
            };
        analytic + margin_of(&self.params)
    }

    fn delay_range(&self, j: usize) -> (f64, f64) {
        let refs = self.ref_energies();
        let a = j.saturating_sub(1);
        let b = j.min(refs.len() - 1);
        let p = self.pulse(refs[a]);
        let q = self.pulse(refs[b]);
        let slow = Pulse {
            alpha: p.alpha.min(q.alpha),
            beta: p.beta,
            r: p.r.max(q.r),
        };
        let margin = margin_of(&self.params);
        let quantile = slow.tail_quantile(f64::EPSILON);
        if margin == 0. {
            return (0., quantile);
        }
        let folded = FoldedPulse {
            pulse: slow,
            sigma: self.params.burst_sigma_us.unwrap_or(0.),
            channel: self.params.channel_fwhm_us.unwrap_or(0.),
        };
        let (mut lo, mut hi) = ((quantile - margin).max(0.), quantile + margin);
        for _ in 0..45 {
            let mid = lo.midpoint(hi);
            if folded.survival(mid) > f64::EPSILON {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        (-margin, hi)
    }

    pub(super) fn flight_bounds(&self, early: f64, late: f64) -> (f64, f64) {
        let refs = self.ref_energies();
        let scale = nereids_core::units::EnergyScale::nominal(self.flight_path_m());
        let mut bounds = (early, late);
        for j in 0..=refs.len() {
            let a = j.saturating_sub(1);
            let b = j.min(refs.len() - 1);
            let (lo, mut hi) = self.delay_bounds[j];
            if self.automatic && (j == 0 || j == refs.len()) {
                let e = if j == 0 {
                    scale.energy_ev(late - lo)
                } else {
                    f64::MAX
                };
                let e = self.energy(e);
                let pulse = self.pulse(e);
                let endpoint = self.pulse(refs[b]);
                if pulse.alpha < endpoint.alpha || pulse.r > endpoint.r {
                    hi = hi.max(pulse.tail_quantile(f64::EPSILON) - lo);
                }
            }
            let first = if j == refs.len() {
                0.0
            } else {
                scale.tof_us(refs[b])
            };
            let last = if j == 0 {
                f64::INFINITY
            } else {
                scale.tof_us(refs[a])
            };
            let start = (early - hi).max(first);
            let end = (late - lo).min(last);
            if start <= end {
                bounds.0 = bounds.0.min(start);
                bounds.1 = bounds.1.max(end);
            }
        }
        bounds
    }

    /// Sample the emission delay in microseconds and its density per microsecond.
    pub fn kernel_at(&self, energy_ev: f64) -> Result<(Vec<f64>, Vec<f64>), ResolutionError> {
        if !energy_ev.is_finite() || energy_ev <= 0. {
            return Err(ResolutionError::UnsortedEnergies);
        }
        self.check_range(energy_ev, energy_ev)?;
        synth_kernel(&self.params, self.grid.n_tau, self.energy(energy_ev))
    }
}

fn margin_of(params: &IkedaCarpenterParams) -> f64 {
    params
        .burst_sigma_us
        .map_or(0.0, |s| GAUSS_REACH_SIGMAS * s)
        + params.channel_fwhm_us.unwrap_or(0.0)
}

fn synth_kernel(
    params: &IkedaCarpenterParams,
    n_tau: usize,
    energy_ev: f64,
) -> Result<(Vec<f64>, Vec<f64>), ResolutionError> {
    let alpha = params.alpha.eval(energy_ev);
    let beta = params.beta;
    let r = params.r.eval(energy_ev);
    if !alpha.is_finite() || alpha <= 0.0 || !beta.is_finite() || beta <= 0.0 {
        return Err(ResolutionError::InvalidRate);
    }
    if !(0.0..=1.0).contains(&r) {
        return Err(ResolutionError::InvalidFormat(
            "storage fraction outside [0, 1]".into(),
        ));
    }

    let tau_max = Pulse { alpha, beta, r }.tail_quantile(f64::EPSILON / 64.);
    let capped_step = tau_max / (MAX_TAU_SAMPLES - 1) as f64;
    let core_step = 18. / alpha / (n_tau - 1) as f64;
    // The unbroadened pulse must have the same sampling error on both sides of a width probe.
    let dtau = core_step.max(capped_step);
    let sigma = params.burst_sigma_us.unwrap_or(0.);
    let fwhm = params.channel_fwhm_us.unwrap_or(0.);
    let margin = if sigma > 0. {
        GAUSS_REACH_SIGMAS * sigma.max(dtau)
    } else {
        0.
    } + if fwhm > 0. { fwhm.hypot(dtau) } else { 0. };
    if capped_step > 18. / alpha / (MIN_N_TAU - 1) as f64 && r > 0. {
        if sigma == 0. && fwhm == 0. && tau_max.is_finite() {
            let core = FAST_REACH_E_FOLDS / alpha;
            let count = n_tau.min(MAX_TAU_SAMPLES / 2);
            let mut times: Vec<_> = (0..count)
                .map(|j| core * (j as f64 / (count - 1) as f64))
                .collect();
            let log_span = tau_max.ln() - core.ln();
            let tail = (MAX_TAU_SAMPLES - count)
                .min(((log_span * count as f64).ceil() as usize).max(count));
            times.extend(
                (1..=tail).map(|j| (core.ln() + log_span * (j as f64 / tail as f64)).exp()),
            );
            let weights = times.iter().map(|&t| ic_pulse(alpha, beta, r, t)).collect();
            return Ok((times, weights));
        }
        let minimum =
            48. * alpha / (18. * (MAX_TAU_SAMPLES - 1) as f64 / (MIN_N_TAU - 1) as f64 - 64.);
        return Err(ResolutionError::InvalidFormat(format!(
            "At {energy_ev:.5} eV the storage lifetime is too long to sample the prompt peak. Increase the storage rate to at least {minimum:.6e} per µs or set the storage fraction to zero."
        )));
    }
    let j_lo: isize = -((margin / dtau).ceil() as isize);
    let j_hi: isize = ((tau_max + margin) / dtau).ceil() as isize;

    if !dtau.is_finite() || dtau <= 0.0 || j_hi.saturating_sub(j_lo) > MAX_TAU_SAMPLES as isize * 2
    {
        return Err(ResolutionError::InvalidFormat(format!(
            "At {energy_ev:.5} eV the folds exceed the supported time span. Reduce eight times the burst sigma plus the channel FWHM to less than {:.6e} µs.",
            (MAX_TAU_SAMPLES as f64 * dtau - tau_max / 2.).max(0.)
        )));
    }
    let taus: Vec<f64> = (j_lo..=j_hi).map(|j| j as f64 * dtau).collect();
    let mut weights: Vec<f64> = taus.iter().map(|&t| ic_pulse(alpha, beta, r, t)).collect();

    if sigma > 0. {
        weights = convolve_same(&weights, &gaussian_kernel(dtau, sigma));
    }
    if fwhm > 0. {
        weights = convolve_same(&weights, &triangle_kernel(dtau, fwhm));
    }

    Ok((taus, weights))
}

fn gaussian_kernel(dtau: f64, sigma: f64) -> Vec<f64> {
    // Below one cell, mix the identity and a resolved Gaussian in proportion to variance.
    let mix = (sigma / dtau).min(1.).powi(2);
    let sigma = sigma.max(dtau);
    let half = (GAUSS_REACH_SIGMAS * sigma / dtau).ceil() as isize;
    let mut k: Vec<f64> = (-half..=half)
        .map(|j| {
            let t = j as f64 * dtau / sigma;
            (-0.5 * t * t).exp()
        })
        .collect();
    normalize_sum(&mut k);
    for x in &mut k {
        *x *= mix;
    }
    k[half as usize] += 1. - mix;
    k
}

fn triangle_kernel(dtau: f64, fwhm: f64) -> Vec<f64> {
    // A discrete triangle with half-width n cells has variance (n² − 1)/6 in cells².
    let q = (fwhm / dtau).powi(2);
    let n = (1. + q).sqrt().floor();
    let mix = ((q - (n * n - 1.)) / (2. * n + 1.)).clamp(0., 1.);
    let half = n as isize;
    (-half..=half)
        .map(|j| {
            let t = j.abs() as f64;
            (1. - mix) * (n - t) / n.powi(2) + mix * (n + 1. - t) / (n + 1.).powi(2)
        })
        .collect()
}

fn normalize_sum(k: &mut [f64]) {
    let s: f64 = k.iter().sum();
    if s > 0.0 {
        for v in k.iter_mut() {
            *v /= s;
        }
    }
}

fn convolve_same(input: &[f64], kernel: &[f64]) -> Vec<f64> {
    let n = input.len();
    let kh = (kernel.len() / 2) as isize;
    let mut out = vec![0.0f64; n];
    for (i, o) in out.iter_mut().enumerate() {
        let mut acc = 0.0;
        for (kk, &kv) in kernel.iter().enumerate() {
            let src = i as isize + (kk as isize - kh);
            if src >= 0 && (src as usize) < n {
                acc += input[src as usize] * kv;
            }
        }
        *o = acc;
    }
    out
}
