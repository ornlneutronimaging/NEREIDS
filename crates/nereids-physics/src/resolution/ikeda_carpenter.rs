use super::{Kernel, ResolutionError, TabulatedResolution};

const LAMBDA_ANGSTROM_FACTOR: f64 = 0.285_993;

const DEFAULT_N_ENERGIES: usize = 64;

const DEFAULT_N_TAU: usize = 600;

const MIN_N_TAU: usize = 8;

const TRI_MIN_SAMPLES_PER_SIDE: f64 = 3.0;

const GAUSS_REACH_SIGMAS: f64 = 8.0;

const FAST_REACH_E_FOLDS: f64 = 40.0;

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
    let fast = 0.5 * alpha * at * at * (-at).exp();
    if r <= 0.0 {
        return fast;
    }
    let u = (alpha - beta) * tau;
    let coeff = beta * at.powi(3);
    let slow = if u.abs() <= 1.0 {
        coeff * (-beta * tau).exp() * storage_series(u)
    } else {
        let bracket = (-beta * tau).exp() - (-alpha * tau).exp() * (1.0 + u + 0.5 * u * u);
        beta * (alpha / (alpha - beta)).powi(3) * bracket
    };
    (1.0 - r) * fast + r * slow
}

pub(super) struct Pulse {
    alpha: f64,
    beta: f64,
    r: f64,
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

    fn survival(&self, t: f64) -> f64 {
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
    params: IkedaCarpenterParams,
    n_tau: usize,
    pub(super) tabulated: TabulatedResolution,
}

impl IkedaCarpenter {
    /// Construct a moderator with positive finite rates and a storage fraction in [0, 1].
    ///
    /// The reference grid defines the energy-law domain. The endpoint rates apply outside this interval.
    pub fn new(
        params: IkedaCarpenterParams,
        flight_path_m: f64,
        grid: &SynthesisGrid,
    ) -> Result<Self, ResolutionError> {
        if !flight_path_m.is_finite() || flight_path_m <= 0.0 {
            return Err(ResolutionError::InvalidFormat(format!(
                "Flight path must be a positive finite number, got {flight_path_m}"
            )));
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
        let ref_energies: Vec<f64> = (0..grid.n_energies)
            .map(|i| (ln_lo + (i as f64 / denom) * (ln_hi - ln_lo)).exp())
            .collect();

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

        let kernels: Vec<(Vec<f64>, Vec<f64>)> = ref_energies
            .iter()
            .map(|&e| synth_kernel(&params, grid.n_tau, e))
            .collect::<Result<_, _>>()?;

        let tabulated = TabulatedResolution::from_kernels(ref_energies, kernels, flight_path_m)?;

        Ok(Self {
            params,
            n_tau: grid.n_tau,
            tabulated,
        })
    }

    #[must_use]
    pub fn tabulated(&self) -> &TabulatedResolution {
        &self.tabulated
    }

    #[must_use]
    pub fn params(&self) -> &IkedaCarpenterParams {
        &self.params
    }

    #[must_use]
    pub fn flight_path_m(&self) -> f64 {
        self.tabulated.flight_path_m()
    }

    #[must_use]
    pub fn ref_energies(&self) -> &[f64] {
        self.tabulated.ref_energies()
    }

    fn energy(&self, energy: f64) -> f64 {
        let refs = self.ref_energies();
        energy.clamp(refs[0], refs[refs.len() - 1])
    }

    pub(super) fn kernel(&self, energy: f64) -> Result<Kernel<'_>, ResolutionError> {
        let energy = self.energy(energy);
        if self.params.channel_fwhm_us.unwrap_or(0.0) == 0.0
            && self.params.burst_sigma_us.unwrap_or(0.0) == 0.0
        {
            return Ok(Kernel::Pulse(Pulse {
                alpha: self.params.alpha.eval(energy),
                beta: self.params.beta,
                r: self.params.r.eval(energy),
            }));
        }
        if matches!(
            (&self.params.alpha, &self.params.r),
            (EnergyLaw::Const(_), EnergyLaw::Const(_))
        ) {
            return Ok(Kernel::Tabulated(
                self.tabulated.kernel(self.ref_energies()[0]),
            ));
        }
        let kernel = self.kernel_at(energy)?;
        Ok(Kernel::Folded(TabulatedResolution::from_kernels(
            vec![energy],
            vec![kernel],
            self.flight_path_m(),
        )?))
    }

    pub(super) fn flight_bounds(&self, early: f64, late: f64) -> (f64, f64) {
        let margin = margin_of(&self.params);
        let alpha_min = self
            .ref_energies()
            .iter()
            .map(|e| self.params.alpha.eval(*e))
            .fold(f64::INFINITY, f64::min);
        let r_max = self
            .ref_energies()
            .iter()
            .map(|e| self.params.r.eval(*e))
            .fold(0.0, f64::max);
        let horizon = Pulse {
            alpha: alpha_min,
            beta: self.params.beta,
            r: r_max,
        }
        .horizon();
        ((early - horizon - margin).max(0.0), late + margin)
    }

    /// Sample the emission delay in microseconds and its density per microsecond.
    pub fn kernel_at(&self, energy_ev: f64) -> Result<(Vec<f64>, Vec<f64>), ResolutionError> {
        synth_kernel(&self.params, self.n_tau, self.energy(energy_ev))
    }
}

fn tau_geometry(
    params: &IkedaCarpenterParams,
    n_tau: usize,
    alpha: f64,
    beta: f64,
    r: f64,
) -> Result<(f64, f64, f64), String> {
    let fast_reach = FAST_REACH_E_FOLDS / alpha;
    let slow_reach = if r > 0.0 {
        SLOW_REACH_E_FOLDS / beta
    } else {
        0.0
    };
    let tau_max = fast_reach + slow_reach;

    let core_span = 18.0 / alpha;
    let mut dtau_req = core_span / (n_tau as f64 - 1.0);
    let mut floor = core_span / (MIN_N_TAU as f64 - 1.0);
    let mut fold_desc = String::new();
    if let Some(fwhm) = params.channel_fwhm_us
        && fwhm > 0.0
    {
        let tri_floor = fwhm / TRI_MIN_SAMPLES_PER_SIDE;
        dtau_req = dtau_req.min(tri_floor);
        floor = floor.min(tri_floor);
        fold_desc.push_str(&format!(", channel triangle FWHM = {fwhm} µs"));
    }
    if let Some(sigma) = params.burst_sigma_us
        && sigma > 0.0
    {
        dtau_req = dtau_req.min(sigma);
        floor = floor.min(sigma);
        fold_desc.push_str(&format!(", burst σ = {sigma} µs"));
    }

    let capped_step = tau_max / (MAX_TAU_SAMPLES as f64 - 1.0);
    if capped_step > floor {
        return Err(format!(
            "the {MAX_TAU_SAMPLES}-sample τ-grid cap cannot resolve the requested physics: \
             the pulse spans τ_max = {tau_max:.3} µs (α = {alpha:.4} µs⁻¹, β = {beta:.4} µs⁻¹, \
             R = {r:.3}{fold_desc}), forcing a τ-step of {capped_step:.4} µs — above the \
             finest-feature resolution floor of {floor:.4} µs. Increase β (shorter storage \
             tail), set R = 0 (drop the storage term), or widen/disable the burst/channel fold"
        ));
    }
    Ok((dtau_req.max(capped_step), tau_max, margin_of(params)))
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

    let (dtau, tau_max, margin) = tau_geometry(params, n_tau, alpha, beta, r).map_err(|msg| {
        ResolutionError::InvalidFormat(format!(
            "Ikeda–Carpenter kernel at E = {energy_ev} eV: {msg}"
        ))
    })?;

    let j_lo: isize = -((margin / dtau).ceil() as isize);
    let j_hi: isize = ((tau_max + margin) / dtau).ceil() as isize;

    if !dtau.is_finite() || dtau <= 0.0 || j_hi.saturating_sub(j_lo) > MAX_TAU_SAMPLES as isize * 2
    {
        return Err(ResolutionError::InvalidFormat(
            "emission grid outside numerical range".into(),
        ));
    }
    let taus: Vec<f64> = (j_lo..=j_hi).map(|j| j as f64 * dtau).collect();
    let mut weights: Vec<f64> = taus.iter().map(|&t| ic_pulse(alpha, beta, r, t)).collect();

    if let Some(sigma) = params.burst_sigma_us
        && sigma > 0.0
    {
        weights = convolve_same(&weights, &gaussian_kernel(dtau, sigma));
    }
    if let Some(fwhm) = params.channel_fwhm_us
        && fwhm > 0.0
    {
        weights = convolve_same(&weights, &triangle_kernel(dtau, fwhm));
    }

    Ok((taus, weights))
}

fn gaussian_kernel(dtau: f64, sigma: f64) -> Vec<f64> {
    let half = ((GAUSS_REACH_SIGMAS * sigma / dtau).ceil() as isize).max(1);
    let mut k: Vec<f64> = (-half..=half)
        .map(|j| {
            let t = j as f64 * dtau / sigma;
            (-0.5 * t * t).exp()
        })
        .collect();
    normalize_sum(&mut k);
    k
}

fn triangle_kernel(dtau: f64, fwhm: f64) -> Vec<f64> {
    let a = fwhm;
    let half = ((a / dtau).ceil() as isize).max(1);
    let mut k: Vec<f64> = (-half..=half)
        .map(|j| (1.0 - (j as f64 * dtau).abs() / a).max(0.0))
        .collect();
    normalize_sum(&mut k);
    k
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
