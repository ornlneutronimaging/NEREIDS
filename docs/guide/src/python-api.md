# Python API Reference

The `nereids` Python package is a PyO3 layer over the Rust pipeline. This
page is a curated narrative reference covering the typed APIs Python users
reach for most often, with argument tables, array-shape contracts, and
dispatch rules.

For the exhaustive auto-generated reference (every function, class, and
attribute exported by the package), see the **[generated Python API
reference](python/index.html)** built by [pdoc](https://pdoc.dev) from the
installed wheel and the shipped `nereids/__init__.pyi` type stubs.

Install the base package with:

```bash
pip install nereids
```

Optional extras are:

```bash
pip install "nereids[mcp]"  # MCP server console script
pip install "nereids[gui]"  # GUI wheel dependency, when available for your platform
```

## Data Objects

### `ResonanceData`

Returned by `load_endf(...)`, `load_endf_file(...)`, and
`create_resonance_data(...)`.

Important properties:

| Property | Type | Meaning |
|----------|------|---------|
| `z` | `int` | Atomic number. |
| `a` | `int` | Mass number. |
| `awr` | `float` | Atomic weight ratio. |
| `n_resonances` | `int` | Resonance count across parsed ranges. |
| `target_spin` | `float` | Target spin from the first evaluable range (parse-and-skip placeholders are skipped). |
| `scattering_radius` | `float` | Effective scattering radius in fm, from the first evaluable range. |
| `l_values` | `list[int]` | Orbital angular momentum values present in the data. |
| `has_unevaluated_ranges` | `bool` | True when the file carries parsed-but-not-evaluated spans (URR, LRU=0, or LRF=1/2 with a competitive width, LRX=1); their resonances contribute no cross section. |
| `skipped_ranges` | `list[str]` | One description per parsed-but-not-evaluated span. |

### Counts Fit Objects

A counts fit is built from raw open-beam and sample counts binned on shared
time-bin edges (microseconds), not an energy grid.

| Object | Meaning |
|--------|---------|
| Value | One fitted quantity: known, fitted from a start, within bounds, or measured with a Gaussian prior. |
| Material | Isotopes each with an areal density in atoms/barn, and a temperature in K. |
| Region | Both runs' counts for one set of pixels, its background [b0, b1, b2, d, f], its area in pixels, the gamma transmission, and the material. |
| RoomBackground | Counts per microsecond per pixel per frame that follow each run's duration, and each run's frames. |
| Spread | The share of each detector cell's counts recorded elsewhere, the spread kernel, and each region's cells. |
| EnvironmentScatter | The fraction of the neutrons the sample environment scatters evenly over the detector, and the detector's mean counts per pixel in each bin of each run. |
| Filter | A filter in the beam crossed by both runs: isotopes with their shares of its atoms, its areal density in atoms/barn, and its temperature in K. |
| Measurement | The time-bin edges, charge ratio, normalization, time and room backgrounds and regions of one fit. |
| Pulse | Ikeda-Carpenter pulse parameters and the energy span they hold over. |
| Calibration | Timing offset t0 (microseconds), flight path (m), and Pulse. |
| RegionFit | One region's fitted densities, temperature, background, predicted counts and overdispersion. |
| CountsFit | Every region's RegionFit plus the shared normalization, t0, flight path, pulse numbers, covariance and deviance. |
| Patch | What a patch's non-excluded pixels lie behind: sample, mixed, or outside. |
| MapMeasurement | A cube of both runs' counts, the sample/empty/excluded masks, the material and the patch side. |
| CountsMap | Per-patch fits, densities, density standard deviations, temperature and shared covariance. |

NO_TIME_BACKGROUND is a module tuple of three known Values, [0, 0, 1], that
Measurement and MapMeasurement accept as the time background.

#### Value

Value.known(value), Value.fitted(start), Value.within(start, lower, upper) and
Value.measured(value, sd) build the four kinds. The kind property returns
"known", "fitted", "within" or "measured"; value, start, lower, upper and sd
return the matching fields (None where a kind has no such field).

#### PhononSpectrum

PhononSpectrum(step_ev, density) is a crystal's phonon density of states:
values every step_ev eV from 0, the first 0, quadratic in the energy up to the
first point and linear between the others, scaled to unit area.
PhononSpectrum.debye(theta_k, points=1000) is Debye's, 3*w**2/w_D**3 up to
w_D = k*theta_k. max_ev is the highest phonon energy, and
effective_temperature_k(temperature_k) the temperature of the free gas whose
Doppler width Delta gives the lattice's variance Delta**2/2.

#### Material

Material(isotopes, temperature_k, library="endf8.1", thickness_variance=None,
lattice=None, covariances=[], excluded_ranges=[]) takes a list of (ResonanceData, Value) pairs, each density in
atoms/barn, a temperature Value in K, and the relative variance v of the areal
density over the region's pixels, known 0 by default: the region transmits
(1 + v*D)**(-1/v), the mean for a Gamma-distributed areal density, D the
optical depth at the mean density. lattice is the PhononSpectrum the nuclei
vibrate with: the cross sections are broadened by the harmonic lattice and
temperature_k is the thermodynamic temperature. None broadens by the free gas,
for which a solid's temperature is its effective one. covariances pairs an
index into isotopes with that isotope's ResonanceCovariance, which the fit's
covariance carries. excluded_ranges lists (low eV, high eV, reason) ranges where an
isotope's evaluated cross section is wrong: the fit leaves out the sample
run's bins that overlap a range at the fitted t0, flight path and pulse, and
a pulse calibration file records the ranges. State the evidence as the
reason; a poor fit is not one. Ta-181 in ENDF/B-VIII.1 has its line at
13.84 eV where VENUS foils show it at 13.79 eV, so
excluded_ranges=[(13.6, 14.2, "ENDF/B-VIII.1 line at 13.84 eV, measured at 13.79 eV")]
leaves it out.

#### ResonanceCovariance

ResonanceCovariance holds the covariance of the energy, neutron width and
capture width, in that order, of each listed resonance of one evaluation.
resonances lists them as (range, L-group, resonance) indices into the
ResonanceData it was read with, and covariance is the matrix over the
3 * len(resonances) parameters, in eV**2.

load_resonance_covariance(data, window_ev, path=None, library="endf8.1",
mat=None) reads the File 32 covariance of the energy, neutron width and
capture width of data's Reich-Moore resonances between window_ev = (low, high)
eV, from the ENDF file at path or from the library's evaluation of data's
isotope, and returns None when the evaluation has none. Read it with the same
evaluation as data: its resonances are indices into data.

#### Region

Region(open_counts, sample_counts, pixels, background, gamma_transmission,
material=None, open_live=None, sample_live=None, capture_gammas=None,
in_scatter=None, timing_offset_us=None) holds one region. background
is b(E) = b0 + b1/sqrt(E) + b2*sqrt(E) + d*exp(-f/sqrt(E)) as five Values
[b0, b1, b2, d, f], f 0 or more; three Values [b0, b1, b2] hold d and f at 0.
The optional Poisson recording efficiencies are per bin in (0, 1]. See
[Raw Timepix-1 Runs](#raw-timepix-1-runs) for the explicit first-hit law. capture_gammas is the share
epsilon of the sample's captures whose gammas the region records, known 0 by
default; the sample run gains c_q*a*epsilon*phi*(1 - T)*sum(n*sigma_gamma)/D.
in_scatter is the share Omega of the neutrons scattered once in the sample and
leaving through its back face that the region records, known 0 by default;
the sample run gains c_q*a*Omega*phi*sum(n*sigma_s*G), G each isotope's share
of single scatters leaving through the back face at the mean areal density.
timing_offset_us is dt in microseconds, known 0 by default: the region's
pixels record every count dt later than t0's clock, a neutron of flight time u
at t0 + dt + u and the time background dt late.
A fitted dt needs t0 or another region's dt known or measured, and a detector
spread needs every region's dt known and the same.

#### Measurement

Measurement(time_edges_us, charge_ratio, normalization, regions,
time_background=None, room_background=None, spread=None, environment_scatter=None) holds one open-beam/sample run
pair. time_edges_us are the shared time-bin edges in microseconds (length =
bins + 1), charge_ratio is the sample run's proton charge over the open-beam
run's, and normalization is the sample run's normalization a. time_background
is [C, A, tau], [C, A, tau, D] or NO_TIME_BACKGROUND: the counts per µs per
pixel C + D·(t − t₁)/W + A·exp(−(t − t₁)/τ), W the edges' span; a fitted D
needs tau known or within an upper bound of at most W/2, and a tau that is not
known is at least the first bin's width; give a faster decay as known.
room_background is
RoomBackground(rate, frames) or None: rate counts per microsecond per pixel
per frame in both runs, not scaled by the charge ratio, the normalization or
the gamma transmission, and frames the (open-beam, sample) frames. spread is
Spread(share, kernel, grid, cells) or None: region r records
(1 - h)*mu_r + h*sum(F_rq*mu_q) of the counts mu arriving in the regions,
F_rq the share of region q's spread counts recorded in region r's cells, for
the kernel's (weight, length in cells) terms
sum(w*exp(-r/s)/(2*pi*s**2)) on a grid of (rows, columns) cells.
The `environment_scatter` argument defaults to `None`.
Use `EnvironmentScatter.full_detector(fraction)` when the regions partition all
illuminated detector pixels on one clock. Each bin redistributes a fraction
of its predicted neutron counts in proportion to region area. Photon counts
stay local, including time background and sample capture gammas. A single
region covering the whole detector can use a known fraction or an independent
measurement. Estimating it from the counts requires spatial contrast.

For partial coverage, use `EnvironmentScatter(fraction, open_mean, sample_mean,
photon_mean=(open_photons, sample_photons))`. The first two arrays are total
counts per pixel before live losses, averaged over the good detector pixels.
The photon arrays are independently measured mean photon counts on the same
pixels, bins and exposure scale, excluding room background. Supply all means
on the recorded clock of the region. Multiple regions sharing a spectrum
need the same known timing offset. Supply the photon means when
photon counts contribute to either run. A fit with active photon terms and
scatter requires these arrays. In each bin, the total must cover the measured
photons and the modeled room counts. The fit treats measured means as exact.

Open pixels alone measure s: call fit_counts on a
Measurement whose regions are open pixels with material None and b0 known 0,
with s and the normalization fitted, and give the sample's Measurement that s
and its standard deviation as Value.measured. No cross section or temperature
enters s this way. It needs the ratio of sample_mean to open_mean to change
from bin to bin, as resonances make it; under a grey shadow alone s and the
normalization do not separate. A spread and an environment
scatter together are refused.
filter is Filter(isotopes, areal_density, temperature_k) or None: both runs
of every region arrive multiplied by exp(-N*sum(x_i*sigma_i)), sigma_i each
isotope's total cross section broadened by the free gas at temperature_k and
x_i its share of the filter's atoms. Give a filter whose lines are narrower
than the beam curve can follow, such as a cadmium sheet; the fit then
measures N, which CountsFit.filter_density reports. The open-beam fits that
start the counts fit hold N at its start.

#### Pulse

Pulse(alpha0, alpha1, beta0, beta1, r, fwhm_squared_us2, energy_span_ev,
n_tau=600, line_span_ev=None, r_high=None, detector_tail=None, exponents=None): the
Ikeda-Carpenter laws alpha = alpha0*E^p_alpha + alpha1 and
beta = beta0*E^p_beta + beta1 in 1/microsecond, the storage fraction R over energy_span_ev (eV), or linear in
sqrt(E) from R at its low end to r_high at its high end when r_high is given,
and the proton triangle with fwhm_squared_us2 equal
to h^2 in microseconds squared. detector_tail is (f, tau_D): the detector
records a fraction f of the counts late by an exponential delay of mean tau_D
microseconds; None records none late. exponents is (p_alpha, p_beta), each
within 0 to 1; None is a known 1/2, slowing down in an infinite medium. Each
parameter is a Value so it can be
held or fitted.

#### Calibration

Calibration(t0_us, flight_path_m, pulse) gives the timing offset in
microseconds and the flight path in metres. Both are Values, known or fitted.
Calibration.from_pulse_calibration_file(path) reads a pulse calibration file:
t0 and the flight path are fitted from the calibrated ones, and the fitted
pulse numbers are fitted from theirs under the calibration's prior, its mean
and covariance (Pulse.has_prior); the others are known.
from_pulse_calibration_file(path, held=True) holds the instrument instead: t0,
the flight path and every pulse number are known at the calibrated values, and
the pulse carries no prior.

calibrate_pulse(measurement, calibration, path, foil, open_run, sample_run)
writes that file: it fits a calibration foil alone, in one region, with each
density measured (Value.measured) or known absent (Value.known(0.0)) and the
temperature known or measured, and
returns the foil's fit. foil, open_run and sample_run name the foil and its two
runs. A foil with a density neither measured nor known absent, or with a fitted temperature, a
fit that does not converge and a pulse number the counts do not determine are
refused.

record_pulse_transfer(path, other_path) tests whether the pulse of the file at
path agrees with that of a second, physically different foil calibrated alone,
which shares no run with it but the open-beam run. It returns d², its degrees
of freedom and p over the pulse numbers both foils fitted. With p above 0.01
the file at path is rewritten with the transfer recorded; otherwise ValueError
is raised and the file is left as it was.

#### RegionFit and CountsFit

RegionFit.densities are the fitted areal densities in atoms/barn,
temperature_k the temperature in K (None without a material), predicted_open
and predicted_sample the counts per bin the fit predicts, overdispersion the
[open-beam, sample] values (None when unmeasured), excluded_bins the
sample bins the material's excluded_ranges leave out, with those of every
region that spreads counts into it, and timing_offset_us the region's timing
offset in microseconds.

CountsFit.regions holds one RegionFit per region. normalization, t0_us,
flight_path_m, alpha, beta, r, fwhm_squared_us2, r_high and detector_tail (each
None without one), time_background and
room_background are the shared fitted values; covariance is the fitted-quantity covariance (None when
the fit did not converge), unbounded_mean and unbounded_covariance the same
Gaussian without the bounds, on_bound the bounds flags, deviance the half
count deviance with the run likelihood weights, converged the fit status, and
unconverged the rule that ended a fit that did not converge, with the
quantities the fitter was still moving, the decrease still predicted and the
impossible or refused trial steps at its step limit or with no step (None
when it did).
measured_pulls and pulse_consistency are None when unavailable.

#### Patch, MapMeasurement and CountsMap

Patch.kind is "sample", "mixed" or "outside". MapMeasurement(time_edges_us,
open_counts, sample_counts, excluded, sample, empty, material, charge_ratio,
normalization, background, binning=1, empty_background=None, open_live=None,
sample_live=None, time_background=None, gamma_transmission=None,
room_background=None) holds the
(time bin, row, column) counts and the (row, column) masks; its patches()
method returns each patch's kind. time_background is [C, A, tau] or [C, A, tau, D] per pixel,
shared by every patch, or NO_TIME_BACKGROUND by default; gamma_transmission
is that of every sample patch, known 1 by default, and the empty pixels take 1.

CountsMap exposes the per-patch fits (fits, failed, empty), density maps
densities and density_sd in atoms/barn, temperature_k and temperature_sd_k in
K, the two overdispersion maps, identified, and the shared normalization,
time_background, room_background, t0_us, flight_path_m, alpha, beta, r, fwhm_squared_us2, r_high, detector_tail, shared, shared_covariance,
deviance and converged. n_fitted counts the fitted patches.

quantities names a patch's fitted quantities. covariance((row, column)) is
that patch's covariance of them, the shared quantities' uncertainty included,
and sensitivity((row, column)) their change per unit change of each shared
quantity. cross_covariance(a, b) is the covariance of patch a's quantities
with patch b's that the shared quantities carry. Each returns None where a
patch has no fit; covariance and cross_covariance also return None where the
map has no shared covariance.

identified is True where the map converged, the patch did not fail, and
each fitted density and the fitted temperature has a finite standard
deviation, or, for a density, is 0. Whether the model describes a patch's
counts is its overdispersion; neither says whether the values are right.

### `NexusData`

Returned by `load_nexus_histogram(...)` and `load_nexus_events(...)`.

| Property | Type | Meaning |
|----------|------|---------|
| `counts` | `NDArray[float64]` | Counts cube with shape `(n_tof, height, width)`. |
| `tof_edges_us` | `NDArray[float64]` | TOF bin edges in microseconds, length `n_tof + 1`. |
| `flight_path_m` | `float or None` | Flight path from NeXus metadata when available. |
| `dead_pixels` | `NDArray[bool_] or None` | Dead-pixel mask, `True` means dead. |
| `n_rotation_angles` | `int` | Number of rotation angles in histogram input. |
| `event_total`, `event_kept` | `int or None` | Event loader statistics. |

## ENDF Loading

```python
u238 = nereids.load_endf(92, 238, library="endf8.1")
u238_local = nereids.load_endf_file("examples/data/u238_ex027.endf")
```

`load_endf(...)` fetches and caches evaluated nuclear data. Supported library
names include `endf8.0`, `endf8.1`, `jeff3.3`, `jendl5`, `tendl2023`, and
`cendl3.2`. First use can require network access; cached files are reused
afterwards. `load_endf_file(...)` parses a local ENDF file and does not
download data.

The cache is in the user's cache folder. Set the environment variable
`NEREIDS_ENDF_CACHE` to use another folder, for example one folder that a
site fills for all users where downloads are blocked. The folder holds one
subfolder per library: `ENDF-B-VIII.0`, `ENDF-B-VIII.1`, `JEFF-3.3`,
`JENDL-5`, `TENDL-2023`, or `CENDL-3.2`. Each file is named for its isotope,
for example `JENDL-5/Ta-181.endf`. When a download fails, the
`ConnectionError` gives the file's URL and its cache path.

Both loaders evaluate resolved LRF=3 ranges, LRF=1/2 ranges without a
competitive width (LRX=0), and LRF=7 ranges in the Reich-Moore form (KRM=3)
without fission pairs. An LRF=7 range with an unsupported option raises
`ValueError`. So does a file with **no** evaluable range (for example one
whose only range is unresolved) — loading it would yield zero cross-section
everywhere. A mixed
evaluation loads, emits a `UserWarning` naming the skipped spans, and flags
them via `has_unevaluated_ranges` / `skipped_ranges`.

## Forward Modeling

```python
import numpy as np
import nereids

u238 = nereids.load_endf(92, 238)
energies = np.linspace(1.0, 30.0, 2000)

transmission = nereids.forward_model(
    energies,
    [(u238, 0.001)],
    temperature_k=300.0,
    flight_path_m=25.0,
    delta_t_us=5.0,
    delta_l_m=0.005,
)
```

`forward_model(...)` returns a 1D `float64` transmission spectrum on the
input energy grid. Pass either `isotopes=[(ResonanceData, density), ...]` or
`groups=[(IsotopeGroup, density), ...]`, but not both. Gaussian resolution is
enabled by the `flight_path_m`, `delta_t_us`, and `delta_l_m` parameters.
Tabulated resolution can be supplied with `resolution=load_resolution(...)`.

`delta_t_us` and `delta_l_m` are **W-parameters**, the width in
`exp(-x^2/W^2)`, not standard deviations.
The conversions are `sigma = W/sqrt(2)` and `FWHM = 2*sqrt(ln 2)*W = 1.6651*W`.
This is SAMMY's convention, shared with the Doppler width, so the two kernels
compose without a conversion.
A measured 1-sigma timing jitter must be converted before it is passed here;
supplying it unconverted gives a kernel 29 % too narrow, and a resolution that
is too narrow is absorbed into a fitted temperature that is too high.

Two helpers do the conversion, so no one has to scale by hand:

| Function | Converts | Formula |
|---|---|---|
| `width_from_sigma(sigma)` | a standard deviation | `W = sigma * sqrt(2)` |
| `width_from_fwhm(fwhm)` | a full width at half maximum | `W = FWHM / (2*sqrt(ln 2))` |

```python
resolution = nereids.resolution_broaden(
    energies,
    cross_sections,
    flight_path_m=25.0,
    delta_t_us=nereids.width_from_sigma(0.5),   # 0.5 us measured 1-sigma
    delta_l_m=nereids.width_from_sigma(2e-3),
)
```

`width_from_fwhm` is also the conversion SAMMY's `Deltag` needs, so a timing
width read from a SAMMY `.inp` can be passed straight through it.

## Counts Fitting

fit_counts(measurement, calibration) fits the areal densities and temperatures
of the regions' materials, each region's background terms and gamma
transmission, the normalization, the time background, and the timing offset,
flight path and pulse numbers that are not known, to the raw counts of both
runs.

```python
import numpy as np
import nereids

u238 = nereids.load_endf(92, 238)
edges = np.linspace(200.0, 400.0, 401)          # microseconds, bins + 1
open_counts = np.array([...])                   # one per bin
sample_counts = np.array([...])

region = nereids.Region(
    open_counts=open_counts,
    sample_counts=sample_counts,
    pixels=1.0,
    background=[nereids.Value.known(0.0)] * 3,
    gamma_transmission=nereids.Value.known(1.0),
    material=nereids.Material(
        isotopes=[(u238, nereids.Value.fitted(0.001))],
        temperature_k=nereids.Value.fitted(293.6),
    ),
)
measurement = nereids.Measurement(
    time_edges_us=edges,
    charge_ratio=1.0,
    normalization=nereids.Value.fitted(1.0),
    regions=[region],
)
pulse = nereids.Pulse(
    alpha0=nereids.Value.known(0.35),
    alpha1=nereids.Value.known(0.05),
    beta0=nereids.Value.known(0.25),
    beta1=nereids.Value.known(0.0),
    r=nereids.Value.known(0.15),
    fwhm_squared_us2=nereids.Value.known(0.0),
    energy_span_ev=(1.0, 200.0),
)
calibration = nereids.Calibration(
    t0_us=nereids.Value.known(3.0),
    flight_path_m=nereids.Value.known(25.0),
    pulse=pulse,
)
result = nereids.fit_counts(measurement, calibration)
print(result.regions[0].densities, result.deviance, result.converged)
```

The measurement is keyed on time-bin edges in microseconds; convert to or from
an energy axis with tof_to_energy and energy_to_tof when needed. Every Value is
either held (known) or fitted, so a fit can free or fix each density,
temperature, background term, normalization, t0, flight path and pulse number
independently. The material's excluded_ranges give the sample bins left out
of the likelihood. A tabulated instrument resolution is not part of this
engine: the pulse is the moderator model.

### Energy span of the fit grid

grid_energy_span(time_edges_us, calibration) returns the lowest and highest
energy in eV of the grid fit_counts starts from for these time edges. The grid
is taken at the calibration's starting t0, flight path and pulse, without a
region's timing offset, and includes the earlier times the pulse reaches. It
raises ValueError if the calibration or the time edges are invalid. The
thermometry workflow uses it to choose the energy window of the File 32
resonance covariances.

```python
lowest_ev, highest_ev = nereids.grid_energy_span(edges, calibration)
```

### Expected counts without a fit

expected_counts(measurement, calibration, beams) returns the counts the count
model of fit_counts expects in both runs of every region, live fractions
included. Each Value takes its known, starting or measured value, and the
counts of the regions are not read. It returns an `ExpectedCounts` with the open
and sample counts of each region and the grid.

Each region needs a Beam, a function of the time on the time edges' clock at
which a neutron arrives without the pulse's delay. A fit gives one as
RegionFit.beam. fit_open_beam(time_edges_us, open_counts, calibration) fits one
to an open-beam run and returns an `OpenBeamFit`. Beam(knot_span_us,
coefficients, held_curvature=None) builds one from the coefficients of
ln(beam); a fitted beam's knot_span_us, coefficients and held_curvature rebuild
it. Beam.held_curvature is the curvature of ln(beam) in the logarithm of that
time the beam keeps before its first knot, or None for the spline's mean
curvature.

```python
# An open run without a filter; pass open_live and known when it has them.
open_fit = nereids.fit_open_beam(edges, open_counts, calibration)
expected = nereids.expected_counts(measurement, calibration, [open_fit.beam])
ratio = expected.sample[0] / expected.open[0]
```

fit_open_beam does not apply the filter of a Measurement, so a beam fitted to
a filtered open run already holds the filter, and it takes the counts as
Poisson. For a measurement with a filter or a FirstHit open run, use
RegionFit.beam.

With halvings=None the grid is halved until halving changes the counts by at
most 0.01 in sum((fine - coarse)**2 / fine). With the measurement and
calibration of a fit that held every quantity known, the beams of that fit
and halvings=fit.halvings, the result equals the predicted counts of that
fit for every run without a FirstHit acquisition. A fit that fitted a quantity
predicts at its fitted value.

The counts of a run with a FirstHit acquisition are its arrivals: the Poisson
mean of everything that can record a hit, neutrons, photons and background,
before the first-hit response. The predicted counts of a fit of such a run
include that response, which depends on the counts recorded in earlier bins.

## Counts Mapping

fit_map(map, calibration) fits one material across patches of pixels as one
counts fit, with the empty pixels pinning the normalization. Build the
MapMeasurement from (time bin, row, column) open-beam and sample counts, the
(row, column) excluded/sample/empty masks, the material, and the patch side.

```python
map_measurement = nereids.MapMeasurement(
    time_edges_us=edges,
    open_counts=open_cube,          # (n_bins, height, width)
    sample_counts=sample_cube,      # (n_bins, height, width)
    excluded=np.zeros((height, width), dtype=bool),
    sample=np.ones((height, width), dtype=bool),
    empty=np.zeros((height, width), dtype=bool),
    material=material,
    charge_ratio=1.0,
    normalization=nereids.Value.fitted(1.0),
    background=[nereids.Value.known(0.0)] * 3,
    binning=1,
)
counts_map = nereids.fit_map(map_measurement, calibration)
print(counts_map.densities[0].shape, counts_map.converged)
```

CountsMap.densities holds one (patch row, patch column) map per isotope in
atoms/barn; density_sd holds the matching standard deviations. Patches of kind
"mixed" and "outside" are not fitted.

## Raw Timepix-1 Runs

A Timepix-1 pixel records at most one hit per trigger and shutter. Use
`FirstHit(shutters, preceding_counts=None)` for one pixel in a `Region`.
Use `MapFirstHit(shutters, preceding_counts=None)` for a `MapMeasurement`.
Each shutter is `(start_us, end_us, triggers)`. Triggers must be known integers
from 1 through 2^53. They count beam-carrying triggers, not proton charge.
Pass these objects as `open_first_hit` and `sample_first_hit`. Each run can
select its own law. Do not also pass a live array for a first-hit run.

For raw counts C in a bin, N triggers and R triggers with no earlier hit,
the fit uses

    R = N - sum(earlier counts in this shutter)
    p = 1 - exp(-mu / N)
    C | earlier counts ~ Binomial(R, p)

Here mu is the total expected arrivals after physical folding and backgrounds.
The conditional recorded mean is R*p and its variance is R*p*(1-p). Independent
Poisson arrivals per trigger and a constant rate across triggers are required.
All physical sources that consume a hit enter mu before this detector response.
The fit uses this law for its objective, score, Fisher information, numerical
refinement and residuals. It supports density and temperature through the same
`fit_counts` and `fit_map` paths. It does not fit an extra dispersion for this law.

Counts stay integer and each bin must lie inside one shutter. Counts before
excluded fit bins still consume hits. If the first bin starts after its shutter
opens, supply `preceding_counts`, including an explicit zero when appropriate.
For a map, this is a uint64 image with the same spatial shape as the counts.
A zero risk set with zero counts contributes no information. Counts greater
than the risk set are refused.

First-hit regions must contain one pixel. First-hit maps require `binning=1`
and at most one empty pixel. Pixel pooling, uncertain triggers and missing
history are unsupported. A sum of different pixel probabilities is not a
binomial with an average live fraction. Bins can be merged within a shutter
if their integer counts and earlier history are retained.

`load_fits_run(folder, chunk=None, beam_pulses=None, nexus=None)` returns raw FITS
counts, time-bin edges in µs and shutter metadata. `fits_run_chunks(folder)` lists
the chunks. With no selection, identical chunks load once with a `UserWarning`.
Chunks that differ require an explicit selection.

Supply the run's VENUS NeXus file as `nexus` to use its proton-charge and camera
logs. The first nonzero acquisition state starts the charge window. The last
charge entry ends it. The window must cover the camera triggers and the counter
posts during acquisition. Each shutter receives the smaller of its camera trigger
count and the number of charged entries in the window. The window charge gives
the run's charge for thermometry.

For each run loaded with `nexus`, a `UserWarning` prints the stored pulse bounds,
charge bounds and window charge as shortest round-trip decimals. Charges use
the log's unit.
The bounds allow for entries without a trigger, missing pulse slots in each
counter interval, and one acquisition past the last charge entry. The counter
limits how many missing slots can belong to exposed acquisitions. The warning
uses the camera setting when it is logged from camera start. Otherwise, total
triggers and counted acquisitions bound the acquisition size. The upper charge bound
assumes each unlogged pulse carried at most the largest charge in the window.
Supply `beam_pulses` alone for a known beam-trigger count within the camera count.
The GUI permits camera-only inspection. Raw fits in the GUI and MCP require
both runs' NeXus files. The caller must establish that the files describe the
selected acquisition and that arrival rates are constant across beam triggers.

For manual Python use, check that loaded trigger values are integers before
conversion:

```python
counts, edges_us, shutters = nereids.load_fits_run(raw_folder)
assert all(1 <= n <= 2**53 and n == int(n) for _, _, n in shutters)
acquisition = nereids.FirstHit([(a, b, int(n)) for a, b, n in shutters])
# Pass acquisition as the corresponding Region open_first_hit or sample_first_hit.
```

Without explicit first-hit metadata, a run keeps the ordinary Poisson law.
Its `open_live` or `sample_live` array represents a known recording efficiency.
`live_fractions` and `region_live` remain available for inspection and legacy
calculations; survival scaling alone is not the finite-bin first-hit likelihood.

`RegionFit.predicted_open` and `predicted_sample` contain recorded conditional
means. `likelihood_weights` gives each run's objective weight. It is one for
first-hit runs and inverse dispersion for Poisson runs. First-hit
`overdispersion` is `None`. Pulse calibration files record non-Poisson
`count_laws`; older version-6 files without that field retain Poisson provenance.
Files with `count_laws`, including a transfer record, require a reader with
first-hit support (NEREIDS PR #940 or later). Earlier version-6 readers reject
these files. Omission retains compatibility only for Poisson provenance.
A calibration foil whose temperature was known is written with a null `sd` for
its temperature; such a file, or a transfer record holding such a foil, needs a
reader that takes a known calibration temperature. Earlier version-6 readers
reject it.

## Thermometry Workflow

`nereids.thermometry` reads a foil's temperature from raw Timepix-1 runs in two
calls. A run is its frame folder and the NeXus file that holds its
proton-charge log.

```python
from nereids.thermometry import calibrate, read_temperature

calibration = calibrate(
    sample=(reference_frames, reference_nexus),
    open_beam=(reference_open_frames, reference_open_nexus),
    material="Ta",
    thickness_mm=0.127,
    temperature_k=301.79,
)
reading = read_temperature(calibration, sample=(frames, nexus), open_beam=(open_frames, open_nexus))
reading.temperature_k, reading.sigma_k
```

- `calibrate` holds the reference foil's temperature. It fits t0 and the flight
  path with the pulse at its start, then t0, the flight path, alpha0, beta0, R,
  h squared, the normalization and each isotope's areal density. `usable` is
  true when the calibration returned converged with nothing on a bound and an
  sd for every quantity, and, under the zero-gap rule below, a flight path was
  found; `read_temperature` refuses a calibration that is not usable.
- By default (`flight_path_rule="zero_gap"`) `calibrate` then holds the flight
  path where the reference, read as a sample with `read_temperature`'s fit,
  reads its own temperature, and refits t0 and the pulse there.
  `flight_path_rule="fitted"` keeps the fitted flight path.
  - A trial is within tolerance when its gap is at most `GAP_TOLERANCE` (0.1)
    of its sd. All trials stay within `LENGTH_REACH` (0.4 %) of the start, at
    most `MAX_TRIALS` (10) of them.
  - Once the gap changes sign between neighbouring read trials (the bracket
    nearest the start), the end with the smaller gap is the anchor, and a
    straight line is fitted to the read trials within `GAP_LINE_HALF_WIDTH_M`
    (15 mm) of it. A read trial inside the bracket near that line's root is
    kept when the line holds `GAP_NOISE_TRIALS` (5) or more trials, slopes as
    the bracket does, and a parabola does not explain its trials' scatter (F
    at most the 0.90 quantile, `GAP_CURVATURE_F`).
  - Near the root means within the larger of the root's sd and the search's
    resolution, and the root itself must lie within that distance of the
    bracket. The trial's gap must be at most `GAP_NOISE_FACTOR` (2) times the
    scatter; with no read trial there, the reference is read at the root.
  - The search starts at the fitted flight path and reads steps to either
    side; when only the start reads, up to two reads halfway to the nearest
    failure come before the larger steps and the ends of the reach.
  - Until a bracket exists, it steps from the trial with the smallest absolute
    gap to the farther of its Newton point and its slope line's root (below)
    when both lie ahead, else to the Newton point, clamped to 0.16 % of the
    start. The Newton point uses the line through trials within 15 mm, else
    the secant to the nearest read trial.
  - Inside a bracket every step stays in it and within 15 mm of the anchor. It
    takes the anchor's line's slope when that line is straight (F at most the
    0.90 quantile) and its root lies inside the bracket, else a secant to the
    bracket's far end.
  - That secant scales the far end's gap for each anchor-side read since the far
    end was read, after the first, by 1 − g_new/g_old, or by ½ when that is not
    positive (Anderson and Björck, 1973).
  - A secant point within the gap's tolerance width of a read trial gives way to
    the middle of the widest interval between trials.
  - A trial whose calibration or reading fails is kept with a NaN gap and
    stepped past. Before a bracket the next step is halved toward the best
    trial, or mirrored past it. Inside a bracket, one failure gives a secant
    step from the anchor toward the far end that stops halfway to the failure,
    and a second gives a step past the farthest failure toward that end. No
    halving enters an interval walled by failed trials on both sides.
  - With no such flight path the calibration is not converged and
    `unconverged` says why, naming every failed trial. `gap_trials` lists every
    flight path tried with the reference's gap and sd there, and `reference`
    is the reading kept, carrying the fit's sd alone.
  - The flight path's sd adds in quadrature (σ_ref² + σ_TC²)^½ over the size
    of the slope line's slope, that line's root sd, and the kept trial's
    distance from its root. σ_ref is that reading's sd; σ_TC is the reference
    temperature's sd: by default the sd, n − 1 weighted, of the time-weighted
    means of the reference run's four foil thermocouple logs
    (`FOIL_THERMOCOUPLES`), or `temperature_sd_k`.
  - The slope line passes through the n read trials nearest the kept trial,
    counted by rank, for the largest n of three or more whose scatter a
    parabola does not explain beyond the 0.999 quantile of F
    (`GAP_SLOPE_CURVATURE_F`). With none, the secant to the nearest other read
    trial is used and the last two terms are 0.
  - Known limits: on a gap that curves sharply between the kept trial and its
    neighbours, all on one side, the slope can be steeper than the gap's there,
    twice as steep in one test case. Curvature that leaves no parabola signal,
    or a chance F beyond the 0.999 quantile, can misstate the slope either way;
    so can opposite reading errors across a short span on a straight gap.
  - `gap_line` is the line that kept the trial on the gap's scatter, else the
    line about the kept trial, or None with no other read trial within 15 mm.
- `read_temperature` holds the instrument and fits the temperature, the
  normalization and the densities. `sigma_fit_k` is the fit's standard
  deviation from the counts, with the instrument and the nuclear data taken as
  exact. The fit carries the evaluation's File 32 resonance-parameter covariance
  over the energies its grid spans: `sigma_nuclear_k` is that term, and
  `nuclear_data_included` is true only when every fitted isotope's covariance is
  carried. When it is false, `nuclear_data_note` says which isotope's covariance
  is missing or unusable and why; `sigma_nuclear_k` is then None or partial.
  Under the zero-gap rule the run is read again with the trial calibration at the
  nearest other flight path (`nearby`); the size of the slope between the two
  readings times the flight path's sd is `sigma_flight_path_k`.
  `sigma_instrument_k` carries the calibration fit's instrument covariance into
  the reading, None when the calibration holds none. `sigma_k` adds the fit's
  sd, the File 32 term, `sigma_flight_path_k` and `sigma_instrument_k` in
  quadrature. Model errors are not in it. A fit that converges without an sd for the temperature
  is refused.
- Defaults, listed in `FoilCalibration.defaults`: JENDL-5; isotopes of natural
  abundance 0.1 % or more; each areal density from `foil_areal_density` under a
  prior of relative sd 0.058, an assumed 10 % thickness tolerance taken as
  uniform; the Debye phonon spectrum of `debye_temperature`; neutron energies
  below 200 eV for the calibration and below 44 eV for a reading, where the
  Doppler sensitivity sits (on the April Ta foil, fits that take in the lines
  above about 95 eV read the temperature far low and the density high); no
  background. An element without a tabulated density or Debye temperature is
  refused.
- With `region=None` the pixels behind the foil alone are found from each pair
  and returned as `FoilRegion`; a pair that does not show a frame, a foil and
  open beam is refused. Pass a boolean (row, column) mask to choose the pixels.
- A result names the chunk loaded of each run (`chunks`) and holds the counts
  the fit expects in each fitted bin (`predicted_open`, `predicted_sample`). A
  reading also gives its region's centre less the calibration's
  (`region_shift`), in pixels, when both regions were found from their pairs;
  it is None when either was passed as a mask.
- `calibrate` starts the flight path at 25 m, the VENUS nominal, and places the
  window with it; pass `flight_path_m` for another instrument.
- The resonance data are read from the ENDF cache or downloaded. A host the
  data service refuses (HTTP 403) needs `NEREIDS_ENDF_CACHE` set to a folder
  that holds the file.
- `calibrate_pooled` and `read_pooled` take the pooled counts of a region
  (`Pooled`) in place of runs.

## Pixel Masks

Pixel masks exist **only to exclude pipeline-corrupting pixels** (dead or
hot/railed detector defects).  They are not a data-quality or coverage
filter: low-count pixels are alive and must be kept (the KL-domain fitters
handle them), and coverage/thickness inhomogeneity is a model concern, not a
masking concern.  Downstream, a masked pixel is hard-excluded — never
fitted, `NaN` in the result maps.  Masks are `(height, width)` boolean
arrays, `True` = exclude, and feed directly into
`the excluded mask of a MapMeasurement`.

```python
# Recommended entry point: dead ∪ hot over sample AND open beam.
mask = nereids.detect_bad_pixels(sample, open_beam=open_beam)

# Individual criteria:
dead = nereids.detect_dead_pixels(sample)             # exactly zero in every TOF bin
hot  = nereids.detect_hot_pixels(sample, k_mad=6.0)   # railed/hot point defects
gone = nereids.detect_dead_pixels_chunked([chunk_a, chunk_b])  # intermittent deadness

excluded = mask          # pass as MapMeasurement(excluded=...)
```

### `detect_bad_pixels(sample, open_beam=None, hot_k_mad=6.0)`

Union mask `dead(sample) ∪ hot(sample) [∪ dead(ob) ∪ hot(ob)]` — deadness
and hotness are per-acquisition, so a mask built from one stack alone misses
failures in the other.  This is the validating entry point (rejects
non-finite/negative counts and empty TOF axes with `ValueError`).
`hot_k_mad=None` disables the hot screen (dead-only mask).

### `detect_dead_pixels(data)`

Legacy single-stack detector: flags pixels that are exactly `0.0` in every
TOF bin.  Assumes counts already validated finite and non-negative; prefer
`detect_bad_pixels` for new code.

### `detect_hot_pixels(data, k_mad=6.0)`

Two-stage hot/railed screen on **raw counts**: a global robust cut on log
total counts (median + `k_mad` · max(1.4826 · MAD, Poisson floor)) nominates
candidates, and a local 8-neighbor confirmation (≥ 10× the neighbors'
median, iterated to a fixpoint) keeps contiguous bright *scene* regions —
open-beam areas, slit apertures — unmasked while catching isolated point,
line, and small-cluster defects.  Pass raw detected counts, not
proton-charge-normalized rates or transmission ratios: scaling breaks the
Poisson floor.

### `detect_dead_pixels_chunked(chunks)`

Intermittent deadness: a pixel dead for part of the acquisition is invisible
in a summed stack (uniformly reduced counts, no zeros).  Given per-chunk
stacks (e.g. per-run splits or event data re-histogrammed in time windows),
flags pixels all-zero in **any** chunk.  Chunk so that live pixels expect
λ ≥ 20 counts each (false-flag probability ≤ m·e^(−λ)).  Spatial dims must
match across chunks; the TOF axis may differ.

## TIFF and NeXus I/O

```python
stack = nereids.load_tiff_stack("transmission_stack.tif", pixel_policy="allow")
folder_stack, info = nereids.load_tiff_folder(
    "frames",
    pattern="frame_*.tif",
    sum_chunks=True,        # sum chunked VENUS runs element-wise (default)
    pixel_policy="reject",  # "reject" | "clip" | "allow" (default "reject")
    return_info=True,       # also return the load-provenance dict
)
info["n_chunks"]            # DAQ chunks detected (1 if not chunked)
info["chunks_summed"]       # True when they were summed element-wise
info["n_clipped_pixels"]    # pixels clamped under pixel_policy="clip"
# full key set: n_files, n_chunks, chunk_ids, chunks_summed,
# n_clipped_pixels, chunk_inconsistent, n_unrecognized_files,
# unrecognized_examples
edges_us = nereids.read_tof_sidecar(
    "run_764/run_764_Spectra.txt",
    n_frames=folder_stack.shape[0],
)

sample = nereids.load_nexus_histogram("sample.nxs")
open_beam = nereids.load_nexus_histogram("open_beam.nxs")
energies = nereids.tof_to_energy_centers(
    sample.tof_edges_us,
    sample.flight_path_m or 25.0,
)
health = nereids.run_health("sample.nxs")   # RunHealth: pause/beam-dip fractions
```

`load_tiff_folder` detects chunked VENUS folders
(`<prefix>_<chunk>_<frame>.tif`) and sums chunks element-wise by default,
emitting a `UserWarning` naming the summed chunks (and one with the
clipped-pixel count under `pixel_policy="clip"`); `return_info=True`
returns the load provenance as a second value. `read_tof_sidecar`
converts a VENUS `*_Spectra.txt` sidecar (frame **start** times in
seconds — the left bin edges, verified on measured autoreduce output)
into the N+1 ascending microsecond TOF bin edges that
`tof_to_energy_centers` expects. Negative or non-finite pixels are rejected
at load time unless `pixel_policy` says otherwise. `run_health` returns a
`RunHealth` summary of the `/entry/DASlogs` pause and beam-power logs using
last-value-held time-weighted integration (SNS PV-name defaults).

See [Data I/O and NeXus/TOF](./data-io.md) for ordering and pairing rules,
chunk semantics, the pixel-value policy, and run health.

## Beam-State Filtering (DASlogs and Event Banks)

Facility NeXus files record slow-control PVs under `/entry/DASlogs/<pv>` as
**transition logs**: each value takes effect at its timestamp and persists
until the next entry.  Averaging the value array directly is wrong whenever
entries are unevenly spaced — on a real VENUS run the entry-mean of the
`pause` log read 0.43 while the time-weighted pause fraction was 0.90.

### `read_run_log(path, pv)`

Returns a `RunLog` with `times` (seconds since run start), `values`,
`duration_s`, `offset_iso` (ISO-8601 epoch of the clock), and
`n_dropped_corrupt` — the number of corrupt device-reconnect records
(backward time jumps or subnormal garbage payloads, both seen in real SNS
files) dropped from the log.

### `intervals_where(times, values, duration_s, min_value=None, max_value=None)`

Derives `(t_start, t_end)` intervals where the PV satisfies the bounds,
under correct step-function semantics: the last value persists to
`duration_s` (padded one f32 ULP — SNS records duration in float32 while
pulse times are float64, and the final pulse of about half of real runs is
stamped just beyond it), time before the first entry never matches, `NaN`
never matches, and adjacent segments merge.

### `intervals_intersect(a, b)`

Composes conditions across PVs (e.g. not-paused AND beam power above
threshold).  Inputs are validated and normalised (sorted, merged).

### `load_nexus_bank_spectrum(path, bank, n_bins, tof_min_us, tof_max_us, keep_intervals=None)`

Loads one NXevent_data bank (e.g. `"monitor1"`) as a `BankSpectrum` — a 1-D
TOF spectrum (`tof_edges_us`, `counts`) with retention statistics
(`pulses_total`/`pulses_kept`, `events_total`/`events_kept`, drop counters,
`pulse_time_offset_iso`).  With `keep_intervals`, only pulses whose
`event_time_zero` falls inside the intervals (half-open, DASlogs clock)
are histogrammed.  `units` attributes are required on both event datasets
(never guess a scale); a bank with zero events loads gracefully to a zero
spectrum — on VENUS every imaging-detector bank is empty because tpx1 is
frame-mode, and only monitors carry events.

```python
pause = nereids.read_run_log("run.nxs.h5", "pause")
live = nereids.intervals_where(
    pause.times, pause.values, pause.duration_s, max_value=0.5
)
power = nereids.read_run_log("run.nxs.h5", "BL10:Det:rtdl:BeamPowerAvg")
stable = nereids.intervals_where(
    power.times, power.values, power.duration_s, min_value=1.5
)
keep = nereids.intervals_intersect(live, stable)

mon = nereids.load_nexus_bank_spectrum(
    "run.nxs.h5", "monitor1",
    n_bins=500, tof_min_us=0.0, tof_max_us=16667.0,
    keep_intervals=keep,
)
print(mon.pulses_kept, "/", mon.pulses_total, "pulses in stable beam")
```

## Element and Utility APIs

```python
nereids.element_symbol(92)        # "U"
nereids.element_name(92)          # "Uranium"
nereids.parse_isotope_str("U-238") # (92, 238)
nereids.natural_abundance(92, 238)
nereids.natural_isotopes(26)
nereids.element_z("Ta")                # 73
nereids.bulk_density(73)               # 16.65 g/cm³ (NIST SRD 126, Table 1)
nereids.atomic_weight(73)              # 180.948 u
nereids.foil_areal_density(73, 0.127)  # 7.037e-4 atoms/barn for 0.127 mm
nereids.debye_temperature(73)          # 224.2 K; None unless tabulated
nereids.tof_to_energy(tof_us, flight_path_m)
nereids.energy_to_tof(energy_ev, flight_path_m)
```

## How This Page Is Generated

The published docs site renders three things side by side:

| Site path | Source | What it shows |
|-----------|--------|---------------|
| `/` (this page) | Hand-maintained `docs/guide/src/python-api.md` | Curated narrative tour of the typed APIs |
| `/python/` | [pdoc](https://pdoc.dev) over the installed `nereids` wheel and `nereids/__init__.pyi` stubs | Auto-generated exhaustive reference |
| `/api/` | `cargo doc` (rustdoc) | Rust crate API reference |

To rebuild the whole site locally:

```bash
pixi run doc-build   # depends on: doc-guide, doc-api, doc-python
pixi run doc         # serves target/book/ at http://localhost:8000
```

`doc-python` invokes `pdoc -o target/book/python --no-show-source nereids`
after `pixi run build` has produced an importable wheel. Whenever
`bindings/python/python/nereids/__init__.pyi` or PyO3 docstrings in
`bindings/python/src/lib.rs` change, both the auto-generated `python/`
reference and any affected sections of this curated page should be reviewed
in the same PR.

This page does not execute notebooks or compile-test Python snippets. The
Rust quickstart on this site IS compile-tested by `cargo check --workspace
--examples` (see `crates/nereids-pipeline/src/counts_fit.rs`).
