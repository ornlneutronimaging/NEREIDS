use super::ikeda_carpenter::{EnergyLaw, IkedaCarpenter, IkedaCarpenterParams, SynthesisGrid};
use super::{Resolution, ResolutionError};
use crate::calibration::CalibrationRole;
use std::sync::{Arc, Mutex};

/// Slowing-down slope and intercept, storage rate and fraction, burst sigma and channel FWHM.
#[derive(Clone, Debug)]
pub struct Moderator<P> {
    grid: SynthesisGrid,
    pub shape: [P; 6],
    cache: Arc<Mutex<PulseCache>>,
}

#[derive(Default, Debug)]
struct PulseCache {
    entry: Option<([f64; 6], Resolution)>,
    builds: usize,
}

impl<P> Moderator<P> {
    pub fn new(grid: SynthesisGrid, shape: [P; 6]) -> Self {
        Self {
            grid,
            shape,
            cache: Default::default(),
        }
    }

    pub fn synthesis_count(&self) -> usize {
        self.cache.lock().unwrap().builds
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
        let mut cache = self.cache.lock().unwrap();
        if let Some((previous, resolution)) = &cache.entry
            && previous == &key
        {
            return resolution.with_flight_path(path);
        }
        let params = IkedaCarpenterParams {
            alpha: EnergyLaw::SqrtE { a0, a1 },
            beta,
            r: EnergyLaw::Const(fraction),
            burst_sigma_us: Some(burst),
            channel_fwhm_us: Some(channel),
        };
        let resolution =
            Resolution::IkedaCarpenter(Arc::new(IkedaCarpenter::new(params, path, &self.grid)?));
        cache.builds += 1;
        cache.entry = Some((key, resolution.clone()));
        Ok(resolution)
    }
}
