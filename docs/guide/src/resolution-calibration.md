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

All three are passed to [`forward_model`](./python-api.md) and the fitters the
same way; only the kernel *source* differs.

### Gaussian (analytical)

Energy-dependent Gaussian from instrument timing parameters:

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
measured/simulated asymmetric kernel, e.g. a VENUS FTS file:

```python
udr = nereids.load_resolution("fts_bl10.txt", flight_path_m=25.0)
T = nereids.forward_model(energies, [(hf, 5e-5)], temperature_k=300.0, resolution=udr)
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

When you enter six moderator parameters, the program evaluates the pulse
at every energy it needs. Editing the synthesis grid or supplying `grid`
sets explicit limits. Cover the pulse tails and trial geometries too.
To hold the nearest pulse outside an explicit grid,
select **Use nearest pulse outside the grid** or pass
`extend_response_nearest=True`. Results list the affected ranges in eV.
A long emission tail can reach energies far above the detector window.

A moderator calibration shares its pulse parameters and delay bounds across geometry probes, refinement levels and map pixels with the same shape and synthesis grid. Sampled tables are constructed on request. Their delay spacing depends on the prompt and storage rates and the requested sample count. Narrow folds interpolate in variance on this grid. Increase `n_tau` to resolve the leading edge more closely. Pass the returned calibration object to either fitter to retain the moderator law.

## Calibrate on a reference

For a supplied reference transmission, pass measured detector times, a known composition and its free-gas effective temperature. Supply the starting time offset and flight path with bounds. For the Gaussian family the three shape parameters are the timing width in microseconds, path width in metres and decay time in microseconds.

```python
calibration, statistics = nereids.calibrate_transmission(
    times_us, ref_transmission, ref_sigma, [(hf, known_density)], temperature_k=300.,
    t0_us=(0., -5., 5.), flight_path_m=(25., 24., 26.),
    shape=[(1., 0., 5.), 0.001, 0.],
)
sample = nereids.fit_transmission(times_us, transmission, sigma, [(hf, 5e-5)],
                                 temperature_k=293.6, fit_temperature=True, calibration=calibration)
```

A paired reference requires the counts likelihood. Use `calibrate_counts(sample_counts, open_counts, bin_edges_us, isotopes, ...)`. Both paths support Gaussian widths, width corrections to a tabulated kernel and moderator pulse parameters. A moderator grid contains minimum and maximum energy in eV, reference energy count and pulse sample count. For both paths, pass `family="moderator"` and six shape entries in order. A fit holds scalar entries fixed. Calibration fits scalar starts within the [default bounds](defaults.md). Supply `grid` to override the default synthesis grid. Any explicit geometry or pulse triple `(initial, lower, upper)` uses inclusive bounds and holds the remaining scalars fixed. Three equal entries pin a parameter.

| Entry | Meaning | Unit |
|---|---|---|
| `alpha_sqrt` | Slope of α(E) in √E | µs⁻¹ eV⁻½ |
| `alpha_constant` | Intercept of α(E) | µs⁻¹ |
| `beta` | Inverse storage lifetime | µs⁻¹ |
| `storage_fraction` | Stored fraction | dimensionless |
| `burst_sigma_us` | Gaussian burst standard deviation | µs |
| `channel_fwhm_us` | Triangular channel FWHM | µs |

The prompt rate must stay positive on the synthesis grid. For nonnegative starts, the default bounds keep the slope positive unless it starts at zero, in which case the intercept stays positive. If one coefficient starts negative, its start becomes its lower bound and the other coefficient must keep the rate positive at the limiting grid endpoint. For example, `shape=(0.48, 0.27, 0.1, (0.13, 0., 0.3), 0., 0.)` fits the stored fraction. A zero stored fraction gives pure prompt emission.

A symmetric fold changes the response quadratically near zero width. Counts fits burst and channel widths in squared units even at zero. Transmission probes inside the bound for moderator widths starting at zero. For point data, Gaussian timing and path widths starting at zero are fitted in squared units. Both paths report widths and standard errors in physical units. A width at a bound has no standard error. Counts maps take a fixed moderator calibration shared by all pixels. Calibrate a representative spectrum first when the shape is unknown.

For time-bin fits, `pre_origin_limit` sets the maximum fraction of a flat incident beam's bin response that may come from flight times at or below the light transit time L/c or energies above the sample’s usable range. The default is `1e-6` for all kernel families. An optimum constrained by this limit raises `CountsPreOriginLimitError` or `TransmissionPreOriginLimitError` with the limiting bin and possible remedies. Fits expose `max_pre_origin_fraction` and calibrations include it in the statistics dictionary. Point-sampled transmission fits report zero. Fits omit detector points and bins starting at or before the light arrival time, including the bin containing that time. The GUI shows the omitted indices and plots residuals on the energy scale used for the fit. Python and MCP expose the same note in `provenance.light_time_note`. A saved project retains the note. The flat-flux diagnostic extends the highest-energy moderator or tabulated kernel below L/c. Gaussian path spread uses the absolute flight time there. No neutron energy is assigned to that interval.

Early windows that passed a cutoff at time zero can fail this limit. At 25 m with Gaussian timing of 0.3 µs and a path spread of 0.2 m, the 1.00–1.16 µs bin loses 2.13 × 10⁻⁶ of the response below L/c, compared with 3.11 × 10⁻⁷ below zero. This exceeds the default limit of 10⁻⁶.

Counts calibration profiles an independent beam count in each included bin. Geometry and pulse parameters act through the response-averaged sample transmission. The response average uses measured open rates by default and includes the same five additive transmission background terms as the transmission fit. Use count templates for detector backgrounds independent of the beam. The default normalization reference energy depends on the included detector bins.

A group fixed at zero density contributes no response and imposes no energy cutoff. For flat flux, an omitted mass of f bin widths bounds the absolute error of transmission in [0, 1] by f divided by the full bin mass in the same units. A varying incident spectrum requires flux-weighted masses.

At the start of each counts solve with an Ikeda–Carpenter pulse, nodes are ranked by their mass across each run of included bins. The smallest are omitted while the total lost flat-flux response in every bin fits half the limit. The layout stays fixed for all trials and derivative probes, including parallel probes. Before the first edge, translated nodes and weights stretch linearly from the usable flight-time boundary to that edge. When the two coincide, the first cell stretches to include any interval that opens between them. Raising the budget permits more omitted pulse mass. It cannot extend the evaluation to a higher detector energy.

The usable upper energy is the lowest limit among the sample nuclides. For each nuclide it is the evaluation end at zero kelvin. At positive temperature the limit moves inward until the missing upper Doppler weight for both a constant and a 1/v cross section is at most `1e-4`. The corresponding flight time replaces L/c as the earliest integration boundary for both sample and incident flux. Moving this boundary changes the integration interval continuously. The budget applies to flat flux. Counts, statistical uncertainties and incident spectral shape determine the effect on a fit statistic.

A detector bin extending above that limit is invalid. Interior gaps still undergo the Doppler check. For a pulse constant above its last reference energy the omitted fraction is the bin average of the pulse survival at the delay from the limiting flight time.

The reported fraction includes pre-origin mass, masked nodes and mass beyond the held grid at the final point. If the fitted share exceeds the limit, counts fits can reselect nodes at the fitted temperature and pulse up to three times per refinement level. They refuse a result still over budget. The final share uses the fitted temperature, including on a convergence failure. A convergence error carries the last fraction and repeat count. An invalid beam flux at a retained node reports the receiving bin and incident flight time.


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

- **Density / isotopic characterization** is robust to the resolution-model
  choice; **temperature** is sensitive — calibrate carefully before trusting a
  fitted temperature.
- **The resolution *width* is well-determined; the resolution *family* is not,
  from a calibrant alone.** The moderator kernel is anchored at
  emission. Its pulse is zero for negative delays. The fit uses the time
  origin and flight path to place the response on the detector clock.
  A change in pulse delay can shift a resonance in much the same way as a
  change in geometry. Fit the time origin and flight path within bounds
  supported by instrument metrology and inspect their covariance with the
  fitted resolution parameters.
