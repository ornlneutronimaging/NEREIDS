use super::ikeda_carpenter::{EnergyLaw, IkedaCarpenter, IkedaCarpenterParams, SynthesisGrid};
use super::{Resolution, ResolutionError};
use crate::calibration::CalibrationRole;
use std::sync::{
    Arc, Mutex, OnceLock,
    atomic::{AtomicUsize, Ordering},
};

/// Slowing-down slope and intercept, storage rate and fraction, burst sigma and channel FWHM.
#[derive(Clone, Debug)]
pub struct Moderator<P> {
    grid: SynthesisGrid,
    pub shape: [P; 6],
    pub coverage: super::KernelCoverage,
    pub automatic: bool,
    cache: Arc<PulseCache>,
}

#[derive(Default, Debug)]
struct PulseCache {
    entry: Mutex<Option<([f64; 6], Arc<OnceLock<Result<Resolution, ResolutionError>>>)>>,
    builds: AtomicUsize,
}

impl<P> Moderator<P> {
    pub fn new(grid: SynthesisGrid, shape: [P; 6]) -> Self {
        Self {
            grid,
            shape,
            coverage: Default::default(),
            automatic: false,
            cache: Default::default(),
        }
    }

    pub fn synthesis_count(&self) -> usize {
        self.cache.builds.load(Ordering::Relaxed)
    }

    pub const ROLES: [CalibrationRole; 6] = {
        use CalibrationRole::*;
        [
            AlphaSqrt,
            AlphaConstant,
            Beta,
            StorageFraction,
            BurstSigma,
            ChannelFwhm,
        ]
    };

    /// Build the pulse at α(E) = a√E + b and the specified flight path in metres.
    ///
    /// Energies are in eV, rates in inverse microseconds, widths in microseconds, and the storage fraction lies in [0, 1].
    pub fn resolution(&self, values: &[f64], path: f64) -> Result<Resolution, ResolutionError> {
        let &[a0, a1, beta, fraction, burst, channel] = values else {
            return Err(ResolutionError::InvalidFormat(
                "expected six moderator shape parameters".into(),
            ));
        };
        let key = [a0, a1, beta, fraction, burst, channel];
        if !path.is_finite() || path <= 0. {
            return Err(ResolutionError::InvalidFlightPath);
        }
        let cell = {
            let mut entry = self
                .cache
                .entry
                .lock()
                .map_err(|_| ResolutionError::CacheUnavailable)?;
            if entry.as_ref().is_none_or(|(k, _)| *k != key) {
                *entry = Some((key, Arc::new(OnceLock::new())));
            }
            Arc::clone(&entry.as_ref().unwrap().1)
        };
        let mut response = cell
            .get_or_init(|| {
                let params = IkedaCarpenterParams {
                    alpha: EnergyLaw::SqrtE { a0, a1 },
                    beta,
                    r: EnergyLaw::Const(fraction),
                    burst_sigma_us: Some(burst),
                    channel_fwhm_us: Some(channel),
                };
                let resolution = Resolution::IkedaCarpenter(Arc::new(IkedaCarpenter::new(
                    params, path, &self.grid,
                )?));
                self.cache.builds.fetch_add(1, Ordering::Relaxed);
                Ok(resolution)
            })
            .as_ref()
            .map_err(Clone::clone)?
            .with_flight_path(path)?;
        response.set_coverage(self.coverage.clone());
        if let Resolution::IkedaCarpenter(ic) = &mut response {
            Arc::make_mut(ic).automatic = self.automatic;
        }
        Ok(response)
    }
}
