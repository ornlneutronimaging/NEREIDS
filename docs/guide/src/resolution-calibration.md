# Instrument Resolution: Models and Calibration

A measured resonance dip is broadened by several largely separate effects: the
**instrument resolution** (moderator pulse + flight-path + detector timing — a
*beamline* property), **Doppler** broadening (sample temperature), the
**background / normalization** (the measurement), and **self-shielding /
multiple scattering** in optically-thick (black) resonances (the sample). On a
single spectrum these trade off — too narrow a resolution looks like too hot a
sample — so the instrument resolution must be characterized separately and then
held fixed when fitting unknown samples.

This page covers (1) the three resolution models NEREIDS provides and (2) the
**calibrate → pin → fit** procedure that determines the resolution from a known
standard.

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

### Ikeda–Carpenter (analytical moderator model)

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

> **Performance note.** An `IkedaCarpenter` synthesizes its kernel table **once**
> at construction and caches it (`as_tabulated()` just clones it). The cost to know
> about is that IC is **not plan-cached** when fitting the `t0`/`L` energy-scale at
> run time: unlike a loaded `TabulatedResolution`, its broadening plan is rebuilt
> each energy-scale evaluation, so an IC run-time fit over a large grid is slower
> than the tabulated path. Resolution *calibration* is once-per-experiment, so the
> calibrate → pin → fit workflow is unaffected; for production spatial maps, pin
> the calibrated kernel via `as_tabulated()` (which is plan-cached).

## Calibrate on a reference

Pass measured detector times, a known reference composition and its temperature. Supply the starting time offset and flight path with bounds. For the Gaussian family the three shape parameters are the timing width in microseconds, path width in metres and decay time in microseconds.

```python
calibration, statistics = nereids.calibrate_transmission(
    times_us, ref_transmission, ref_sigma, [(hf, known_density)], temperature_k=300.,
    t0_us=(0., -5., 5.), flight_path_m=(25., 24., 26.),
    shape=[(1., 0., 5.), 0.001, 0.],
)
sample = nereids.fit_transmission(times_us, transmission, sigma, [(hf, 5e-5)],
                                 fit_temperature=True, calibration=calibration)
```

For counts, use `calibrate_counts(sample_counts, open_counts, bin_edges_us, isotopes, ...)`. Both paths support Gaussian widths, width corrections to a tabulated kernel and moderator pulse parameters. A moderator grid contains minimum and maximum energy in eV, reference energy count and pulse sample count. Transmission moderator parameters are the two prompt rate coefficients, storage rate, storage fraction, burst sigma and channel FWHM. Counts use constant prompt and storage rates and a constant storage fraction.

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
  from a calibrant alone.** The `ic` kernel anchors its *mode* at zero offset, so a
  right-skewed pulse's centroid lags by ~1/α(E), shifting a broadened dip's
  apparent energy. For the `a1=0` prompt law that lag is **≈1/√E — the same basis as
  a flight-path (`L_scale`) error** (leading-order for `a1≠0`) — so absolute dip
  position cannot distinguish an asymmetric kernel from a small `L` miscalibration. Fit the time offset and flight path within bounds supported by instrument metrology, and inspect their covariance with the fitted resolution parameters.
