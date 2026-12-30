# Instrument Resolution: Models and Calibration

A measured resonance dip is broadened by several largely separate effects: the
**instrument resolution** (moderator pulse + flight-path + detector timing — a
*beamline* property), **Doppler** broadening (free-gas effective temperature), the
**background / normalization** (the measurement), and **self-shielding /
multiple scattering** in optically-thick (black) resonances (the sample). On a
single spectrum these trade off — too narrow a resolution looks like too hot a
sample — so the instrument resolution must be characterized separately and then
held fixed when fitting unknown samples.

This page covers (1) the three resolution models NEREIDS provides and (2) the
**calibrate → pin → fit** procedure that determines the resolution from a known
standard.

For a flight path L and a flight time τ after subtracting the time origin, β = L/(cτ) and γ = 1/√(1−β²). Neutron kinetic energy is (γ−1)mc². At a fixed detector time, steep resonance slopes can amplify a small change in the energy coordinate.

## The three resolution models

The examples below pass resolution parameters to [`forward_model`](./python-api.md).
For fits and calibration, set `settings.instrument` on the analysis settings.

### Gaussian (analytical)

For both timing (`delta_t_us`, µs) and path spread (`delta_l_m`, m), supply
the width W in exp(−x²/W²). Multiply the standard deviation σ by √2 to get W.

```python
import numpy as np, nereids
hf = nereids.load_endf(72, 177)              # Hf-177
energies = np.linspace(2.0, 30.0, 2000)

T = nereids.forward_model(
    energies, [(hf, 5e-5)], temperature_k=300.0,
    flight_path_m=25.0, delta_t_us=1.0, delta_l_m=1e-3,
)
```

### Tabulated UDR (Monte-Carlo file)

**UDR** = *User-Defined Resolution* — SAMMY's term for a numerical resolution
function supplied as a `(time/energy, weight)` table (SAMMY manual,
"User-Defined Numerical Resolution Function"). In NEREIDS this is a
measured or simulated asymmetric kernel. This example uses the bundled synthetic table.

```python
table = nereids.load_resolution("examples/data/venus_resolution_synthetic.txt", flight_path_m=25.0)
T = nereids.forward_model(energies, [(hf, 5e-5)], temperature_k=300.0, resolution=table)
```

### Ikeda-Carpenter (analytical moderator model)

A physically-grounded analytic moderator pulse — `α(E)` (fast rate), `β` (slow
storage rate), `R` (storage fraction), with optional proton-burst and channel
terms. Build parameter laws with [`EnergyLaw`](./python-api.md), then synthesize
the kernel:

```python
ic = nereids.IkedaCarpenter(
    flight_path_m=25.0, e_min_ev=0.5e-3, e_max_ev=1000.0,
    alpha=nereids.EnergyLaw.sqrt_e(0.30, 0.0),   # α(E) = 0.30·√E
    beta=0.10,
    r=nereids.EnergyLaw.exp_mev(25.0),           # R(E) → 0 in the eV regime
)
tab = ic.as_tabulated()                          # a TabulatedResolution
T = nereids.forward_model(energies, [(hf, 5e-5)], temperature_k=300.0, resolution=tab)
```

`ic.kernel_at(energy_ev)` returns the `(tof_offsets_us, weights)` kernel at one
energy for inspection.

A moderator calibration shares its pulse parameters and delay bounds across geometry probes, refinement levels and map pixels with the same shape and synthesis grid. Sampled tables are constructed on request. Their delay spacing depends on the prompt and storage rates and the requested sample count. Narrow folds interpolate in variance on this grid. Increase `n_tau` to resolve the leading edge more closely. Pass the returned calibration object to either fitter to retain the moderator law.

## Calibrate on a reference

For the Hf-177 evaluation `hf` above, supply detector times `times_us` (µs),
measured transmission `ref_transmission`, its standard uncertainties
`ref_sigma` and the foil’s `known_density` (atoms/barn). This example assumes
a free-gas effective temperature of 300 K.

The default geometry bounds are ±10 µs and ±5% of the flight path. Here the
timing width varies from 0 to 20 µs with path width and decay time fixed.
To fit only the timing width, fix `settings.time_zero_us` and
`settings.flight_path_m` with `a.Param.fixed`.

```python
from nereids import analysis as a

reference = [(hf, known_density)]
data = a.Dataset.transmission(ref_transmission, ref_sigma, times_us=times_us, t0_us=0., flight_path_m=25.)
settings = a.defaults.calibration(data, reference)
settings.reference.temperature_k = 300.
settings.instrument = {"Gaussian": [a.Param.free(1., 0., 20.), a.Param.fixed(.001), a.Param.fixed(0.)]}
report = a.calibrate(data, a.Selection.pixel(0, 0), reference, settings)
calibration = report.calibration
```

For counts, use `a.Dataset.counts` with measured bin edges and exposure. Both paths accept the same instruments. Use `settings.instrument = a.measured_response(table)` to hold a kernel fixed. To fit its width at 70 eV with the former scale and exponent bounds, replace the Gaussian before calling `a.calibrate`.

```python
kernel = a.measured_response(table)["Measured"]["Tabulated"]
settings.instrument = {"Tabulated": dict(kernel, reference_ev=70.,
    width=[a.Param.free(1., .1, 10.), a.Param.free(0., -1., 1.)])}
```

A moderator grid contains minimum and maximum energy in eV, reference energy count and pulse sample count. The six parameters of the moderator shape follow this order.

| Entry | Meaning | Unit |
|---|---|---|
| `alpha_sqrt` | Slope of α(E) in √E | µs⁻¹ eV⁻½ |
| `alpha_constant` | Intercept of α(E) | µs⁻¹ |
| `beta` | Inverse storage lifetime | µs⁻¹ |
| `storage_fraction` | Stored fraction | dimensionless |
| `burst_sigma_us` | Gaussian burst standard deviation | µs |
| `channel_fwhm_us` | Triangular channel FWHM | µs |

Scalar starts freed all six moderator parameters. Use [0, 1] for the storage fraction. The others have no upper bound. The lower bounds are zero for both widths and `sys.float_info.min` for β.

For nonnegative slope `m` and intercept `b`, set both lower bounds to zero, then raise the first positive coefficient’s lower bound to `min(start, sys.float_info.min)`. For a negative coefficient, use its start as its lower bound. For the other, take the next float above `-m * sqrt(E_max)` if `m < 0` or `-b / sqrt(E_min)` if `b < 0`, capped at its start.

To vary only the storage fraction in the pulse, keep the prompt rate positive across the grid and fix the other five parameters.

```python
grid = a.defaults.moderator_grid
settings.instrument = {"Moderator": {
    "energy_bounds": grid[:2], "grid_shape": grid[2:],
    "shape": [a.Param.fixed(.48), a.Param.fixed(.27), a.Param.fixed(.1),
              a.Param.free(.13, 0., .3), a.Param.fixed(0.), a.Param.fixed(0.)],
}}
```

A symmetric fold changes the response quadratically near zero width. Counts fits use squared burst and channel widths even at zero. For a free moderator width, the nonnegative part of its interval must have distinct endpoints after squaring. Counts fits reject a positive start or bound that underflows to zero when squared. Transmission probes inside the bound for moderator widths starting at zero. The point transmission solver uses squared Gaussian timing and path widths for zero starts. Python calibration requires a positive start for a free Gaussian timing width. An explicit Gaussian pulse in the analysis API requires at least one positive starting width. Both paths report widths and standard errors in physical units. A width at a bound has no standard error. Counts maps take a fixed moderator calibration shared by all pixels. Calibrate a representative spectrum first when the shape is unknown.

For time-bin fits, `pre_origin_limit` sets the maximum fraction of a flat incident beam's bin response that may come from flight times at or below the light transit time L/c. The default is `1e-6` for all kernel families. An optimum constrained by this limit raises `CountsPreOriginLimitError` or `TransmissionPreOriginLimitError` with the limiting bin and possible remedies. Fit and calibration reports expose `report.grid.max_pre_origin_fraction`. Point-sampled transmission fits report zero. Fits omit detector points and bins starting at or before the light arrival time, including the bin containing that time. When fitting the time origin or flight path, every retained point and bin edge must satisfy t − t₀ > L/c at the fitted geometry. The GUI shows the omitted indices and plots residuals on the energy scale used for the fit. Python and MCP expose the same note in `provenance.light_time_note`. A saved project retains the note. The flat-flux diagnostic extends the highest-energy moderator or tabulated kernel below L/c. Gaussian path spread uses the absolute flight time there. No neutron energy is assigned to that interval.

Early windows that passed a cutoff at time zero can fail this limit. At 25 m with Gaussian timing of 0.3 µs and a path spread of 0.2 m, the 1.00–1.16 µs bin loses 2.13 × 10⁻⁶ of the response below L/c, compared with 3.11 × 10⁻⁷ below zero. This exceeds the default limit of 10⁻⁶.

Counts calibration profiles an independent beam count in each included bin. Geometry and pulse parameters act through the response-averaged sample transmission. The response average uses measured open rates by default and includes the same five additive transmission background terms as the transmission fit. Use count templates for detector backgrounds independent of the beam. The default normalization reference energy depends on the included detector bins.

If a free storage fraction reaches a bound in counts calibration with nonzero deviance, the solver starts one retry on the same grid. It sets the fraction halfway across its allowed interval, restores the supplied storage rate and keeps the other fitted values. Both attempts share the iteration limit. The solver keeps the first fit and lists its bound unless the retry passes the response and grid checks with lower deviance. Cancelling stops the entire calibration.

For counts fits with the Ikeda–Carpenter response, each solve ranks nodes by their mass across each run of included bins. The smallest are omitted while the total lost flat-flux response in every bin fits half the limit. The layout stays fixed for all trials and derivative probes, including parallel probes. Before the first edge, translated nodes and weights stretch linearly from L/c to that edge. Only survival from below L/c can reject a step for exceeding the limit.

The reported fraction includes pre-origin mass, masked nodes and mass beyond the held grid at the final point. If it exceeds the limit, the fit rebuilds the layout there and repeats up to three times. A convergence error carries the last fraction and repeat count. An invalid beam flux at a retained node reports the receiving bin and incident flight time.


## Choosing a calibrant (important)

The fit absorbs *every* unmodeled broadening into the "resolution", so a poor
calibrant yields a contaminated, non-transferable result:

- **Use non-black resonances** (`T_min ≈ 0.2–0.8`). Geometric thinness is not
  enough — at a strong resonance the cross-section is thousands of barns, so even
  a thin foil is optically thick at the peak and its self-shielding / multiple
  scattering would be soaked into the "resolution".
- **Model the background / normalization** during calibration using the background and normalization coefficient bounds,
  then re-fit it per sample (it does not transfer).
- **Same geometry** for calibrant and sample (flight path, sample-to-detector).

## Guidance

- An incorrect response can bias both density and temperature even when the
  fit converges. Check the fit against a reference of known density.
- **One calibrant may constrain neither the width nor the response family.**
  Check whether varying the width changes the predicted spectrum. The moderator kernel is anchored at
  emission. Its pulse is zero for negative delays. The fit uses the time
  origin and flight path to place the response on the detector clock.
  A change in pulse delay can shift a resonance in much the same way as a
  change in geometry. Fit the time origin and flight path within bounds
  supported by instrument metrology and inspect their covariance with the
  fitted resolution parameters.
