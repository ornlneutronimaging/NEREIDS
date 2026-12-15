use super::*;

pub(super) fn instrument(path: f64) -> Resolution {
    Resolution::Gaussian(GaussianParams::new(path, 1.0, 0.0, 0.0).unwrap())
}

pub(super) fn pulse(path: f64) -> Resolution {
    let grid = SynthesisGrid {
        e_min_ev: 1.0,
        e_max_ev: 150.0,
        n_energies: 2,
        n_tau: 4001,
    };
    let params = IkedaCarpenterParams::constant(1.0, 0.25, 0.25);
    Resolution::IkedaCarpenter(Arc::new(IkedaCarpenter::new(params, path, &grid).unwrap()))
}

pub(super) fn triangle(path: f64) -> Resolution {
    Resolution::Tabulated(Arc::new({
        let mut t =
            TabulatedResolution::from_text("delay\n----\n1 0\n-1 0\n1 1\n3 0", path).unwrap();
        t.coverage = KernelCoverage::nearest();
        t
    }))
}

pub(super) fn moderator(r: f64, beta: f64, burst: f64, channel: f64) -> IkedaCarpenter {
    let grid = SynthesisGrid {
        e_min_ev: 5.,
        e_max_ev: 300.,
        n_energies: 3,
        n_tau: 129,
    };
    let p = IkedaCarpenterParams {
        alpha: EnergyLaw::SqrtE { a0: 0.48, a1: 0.27 },
        burst_sigma_us: Some(burst),
        channel_fwhm_us: Some(channel),
        ..IkedaCarpenterParams::constant(1., beta, r)
    };
    let mut ic = IkedaCarpenter::new(p, 25., &grid).unwrap();
    ic.coverage = KernelCoverage::nearest();
    ic
}
