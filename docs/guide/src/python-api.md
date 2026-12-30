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
pip install --only-binary :all: "nereids[mcp]"  # Avoid compiling caio on RHEL 8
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
| `target_spin` | `float` | Target spin from the first range. |
| `scattering_radius` | `float` | Effective scattering radius in fm. |
| `l_values` | `list[int]` | Orbital angular momentum values present in the data. |

### `Calibration`

Use `report.calibration` from `analysis.calibrate` for later fits and maps. The calibration supports `as_dict()` and `Calibration.from_dict(record)`.

### `NexusData`

Returned by `load_nexus_histogram(...)` and `load_nexus_events(...)`.

| Property | Type | Meaning |
|----------|------|---------|
| `counts` | `NDArray[float64]` | Counts cube with shape `(n_tof, height, width)`. |
| `tof_axis_kind` | `str` | Either `edges` or `centers`. |
| `tof_edges_us` | `NDArray[float64] or None` | Measured TOF edges in microseconds, length `n_tof + 1`. |
| `tof_centers_us` | `NDArray[float64] or None` | Measured TOF centers in microseconds, length `n_tof`. |
| `flight_path_m` | `float or None` | Flight path from NeXus metadata when available. |
| `dead_pixels` | `NDArray[bool_] or None` | Dead-pixel mask, `True` means dead. Pass it to `Dataset` as `pixel_mask`. |
| `n_rotation_angles` | `int` | Number of rotation angles in histogram input. |
| `event_total`, `event_kept` | `int or None` | Event loader statistics. |

## ENDF Loading

```python
import nereids

u238 = nereids.load_endf(92, 238)
u238_local = nereids.load_endf_file("examples/data/u238_ex027.endf")
```

`load_endf(z, a, library=...)` returns `ResonanceData` for atomic number
`z` and mass number `a`. Each library has its own table of ground-state
isotopes and material numbers. `load_endf` and `IsotopeGroup.load_endf`
use JENDL-5 (`jendl5`) by default. To use ENDF/B-VIII.1, pass
`library="endf8.1"`. JENDL-5 lists Fe-60 but omits Ag-108. ENDF/B-VIII.1
lists Ag-108 but omits Fe-60.

Both loaders check the selected table before reading the cache or
downloading an evaluation. A missing isotope raises
`ValueError` with alternative libraries when available. `load_endf_file(...)`
parses a local ENDF file or ZIP archive offline.

The loaders require valid File 3 tables for total, elastic, nonelastic, fission
and capture cross sections when present (MT 1, 2, 3, 18 and 102). They omit
malformed tables for other reactions with a `UserWarning` identifying the
isotope and section. They never reorder energy points.

## Forward Modeling

`forward_model` and `trace_detectability` use a free-gas effective temperature of
293.6 K if you omit `temperature_k`. Both require an instrument response.
Pass `resolution="none"` to omit instrument broadening explicitly. A Gaussian needs all three of `flight_path_m`, `delta_t_us` and `delta_l_m` even when `delta_e_us` is supplied. Prediction arrays and detectability reports record the response in `.provenance`.

Copies and full reshapes of predictions and cross sections retain provenance.
A shorter slice has no record for its reduced energy range. Arithmetic, stacking,
concatenation, index results, byte-swapped copies and dtype-changing views
produce plain arrays. Assignments, including through `.flat`, in-place arithmetic,
`fill`, `sort`, `partition`, `put`, `setfield`, in-place `byteswap` and
`np.put_along_axis` invalidate the record on prediction views sharing storage.
Treat these arrays as immutable. Writes through raw buffers or plain NumPy
views bypass tracking.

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

### Isotope subsets

`IsotopeGroup.subset(26, [54, 57, 58], mode="natural")` keeps the natural
shares of these three isotopes. At a bulk density of 0.01 atoms/barn they
contribute 0.0008246 atoms/barn in total. Fe-56 contributes nothing.
With `mode="renormalized"` the same three isotopes account for all
0.01 atoms/barn. Omitting the mode raises an error.

In both cases `members` sums to one. `subset_info` gives the mode, omitted
(Z, A) pairs and retained fraction. Fits return the bulk density and its
uncertainty. The GUI Markdown export gives bulk densities and labels subset
rows with the mode and retained fraction when fit settings are available.
GUI map exports keep single-component names such as Hf (nat). Unsafe names
such as Fe-54/57 and names with identical lowercase forms use numbered keys.
TIFF exports include a key-to-label map in `tiff-labels.json`. If the file
system treats two remaining names as identical, the GUI reports the duplicate
and stops the export. Each HDF5 density and uncertainty dataset has a `label`
attribute with the original name. HDF5 labels cannot contain a NUL character.
Fit, map and calibration reports retain the selection in
`provenance.settings.spectrum.groups[i].subset`. Both binned prediction arrays
use `provenance["settings"]["spectrum"]["groups"][i]["subset"]`. Direct `analysis.predict`
reports use `provenance.groups[i].subset`. For `forward_model`, read the selection
from the input group.

### Predictions on measured time bins

`analysis.predict_bins(dataset, isotopes, settings=None, expected_open=None, *, level=0, calibration=None)` evaluates the supplied parameters on measured time bins. For N bin means, supply N+1 edges in microseconds as `bin_edges_us` when constructing the dataset. Set the instrument and temperature on the settings or supply the instrument through `calibration`.

For transmission, the function returns a length-N array of dimensionless mean transmissions in input order.
Every excluded bin has a NaN prediction. This includes bins starting at or
before light arrival, bins outside the fit window and manually flagged bins.
Edges may increase or decrease. The default weighting is uniform in time.
For a linearly interpolated relative rate on the detector clock, pass
`incident_flux=[(time_us, rate), ...]` when constructing the dataset.
Quadrature levels range from 0 to 5.

A fit warns if an explicit beam spectrum, tabulated pulse or moderator grid
ends inside the selected range. Beyond either end the model holds the last
available value on that side. Beam rates need to span the selected bin
centres. Pulse tables and moderator grids are checked at selected edges
(centres for point data). Constant responses stay quiet. This check can
miss a pulse tail. It skips calibration because the time scale may move.

For counts the function requires increasing edges and returns expected counts in a `(2, N)` array,
open beam first and sample second. Both rows are NaN in excluded bins. Supply one nonnegative expected open count per bin before background.
These expected counts also supply the default response weights. Quadrature levels range from 0 to 3.

Supply the sample-to-open `exposure_ratio` or both `proton_charges=(sample_charge, open_beam_charge)` on the dataset. Set `settings.background` for a floor proportional to the beam.
Supply beam-independent backgrounds in counts per bin through `settings.background_shapes`. The two multipliers in `settings.background_scales` default to one.
If the fit predicts zero sample counts in a bin with positive beam rate, fitting the open-beam background scale can underestimate standard errors. Hold that scale fixed or exclude the affected bins.

### Estimate detector background from images

`analysis.detector_background` estimates neutrons scattered behind the detector
and counted later at another pixel. Use both measured cubes in increasing time
order, including the empty areas and the foil. Each source already contains
returned neutrons, so the fitted strength is effective. The templates
retain both beam and foil dips. This model omits
scattering in the foil and capture gamma rays from it. The latter matter
when the foil is within a few centimetres of the detector.

This synthetic example sums 8 × 8 pixel blocks, calibrates the time origin
on an iron reference and refits its density. It assumes no broadening and
mixes a little of the foil spectrum into a clear strip to illustrate the
workflow. The geometry, depth and exponent are example inputs only.

```python
import numpy as np
import nereids as nr
from nereids import analysis as a

edges_us = np.linspace(98., 106., 33)
geometry = dict(flight_path_m=10., t0_us=0.)
iron = nr.create_resonance_data(26, 56, 55., 1e-5, [(50., .5, .15, .8)], formalism="slbw")
isotopes = [(iron, .00015)]
beam_1d = np.full(32, 10000)
pair = a.Dataset.counts(beam_1d, beam_1d, edges_us, exposure_ratio=1., **geometry)
model = a.defaults.fit(pair, isotopes)
model.instrument = "None"
model.spectrum.temperature = a.Param.fixed(300.)
foil = a.predict_bins(pair, isotopes, model, beam_1d)[1]
open_pixels = np.broadcast_to(beam_1d[:, None, None], (32, 16, 24))
sample_pixels = open_pixels.copy()
sample_pixels[:, :, :8] = np.rint(foil[:, None, None])
sample_pixels[:, :, 8:] = np.rint((.995 * beam_1d + .005 * foil)[:, None, None])

def blocks(image):
    n, rows, cols = image.shape
    return image.reshape(n, rows // 8, 8, cols // 8, 8).sum(axis=(2, 4))

sample, beam = blocks(sample_pixels), blocks(open_pixels)
region = np.array([[True, False, False], [True, False, False]])
empty_blocks = ~region
selection = a.Selection.region([(0, 2, 0, 1)])
bg = a.detector_background(
    sample, beam, edges_us, 1., empty_blocks, region,
    pixel_pitch_mm=8 * .125, depth_mm=4., energy_exponent=.25,
    margin=(0, 0), **geometry)
print(bg.empty_pixels, bg.strength, bg.standard_error, bg.level, bg.chi_square, bg.degrees_of_freedom)
data = a.Dataset.counts(sample, beam, edges_us, exposure_ratio=1.,
                        detect_pixels=False, **geometry)
cal_settings = a.defaults.calibration(data, isotopes)
cal_settings.instrument = "None"
cal_settings.reference.temperature_k = 300.
cal_settings.flight_path_m = a.Param.fixed(10.)
cal_settings.time_zero_us = a.Param.free(0., -.25, .25)
cal_settings.background_shapes = bg.background_shapes
cal = a.calibrate(data, selection, isotopes, cal_settings).calibration

settings = a.defaults.fit(data, isotopes)
settings.spectrum.temperature = a.Param.fixed(300.)
settings.background_shapes = bg.background_shapes
fit = a.fit(data, selection, isotopes, settings, calibration=cal)
print(fit.estimates[0].value)
```

Only the row and column counts must be multiples of eight in this example.
Sum 8 × 8 blocks first and release the originals to use about 0.6 GB per
pair, since full 512 × 512 × 5000 images need about 40 GB including the
working copy and roughly 70 billion pixel pairs per run with complementary
masks and no margins.
The result holds open then sample counts per bin per selected pixel
(per block here), at each arm's exposure. Use the same region and grid for
calibration and fit. Keep both template scales at one. Do not multiply by the area.
When fitting a free temperature, compare the dip temperatures and their
errors in `fit.counts.sensitivity.dip_temperatures`.

Fit one strength per detector setup, including the reference in the same
call as the samples. Pass matching sequences of sample and open cubes
with shared time edges and geometry. Supply one exposure ratio
per pair or one scalar for all pairs. For pair `i`, use
`bg.background_shapes[i]` in its calibration or fit and inspect
`bg.level[i]`. A single pair of cubes still gives the two templates
directly and a scalar level.

When the foil moves, pass a sequence of empty masks and a sequence of foil
masks in the same order as the pairs. Either mask can be a single 2-D array
for all pairs. Overlap within a pair stops the calculation and reports
the one-based pair number and the number of overlapping locations.
Check `bg.empty_counts[i]` and the separate nonnegative strength estimate
`bg.strengths[i]` for each pair. Large changes can prompt a check of the
masks and setup. They do not identify the cause. The templates still use
`bg.strength`, fitted across the series. With varying empty masks,
`bg.empty_pixels` gives the smallest empty count.

Both masks select with `True`. Keep empty areas as far from blurred metal
edges as you can while retaining enough blocks. Check `empty_pixels`, the
number of empty pixels or blocks used, alongside `standard_error`. With
only 11 blocks left, one strength estimate fell from 0.30 to 0.20 ± 0.03.
The function applies no distance cut. It cannot detect swapped sample and
open arms or foil inside the empty mask. To handle dead pixels, sum 8 × 8
blocks first because the call stops if any full-resolution pixel (or any
block after summing) has no open counts across all bins.

Outside the image the nearest edge repeats through the specified margins,
then illumination stops. Give the extra rows and columns per side in the
same units as the images (blocks here). Use `(0, 0)` for no extension.

For pitch `p`, depth `h`, transverse separation `r` and
`R = √(h² + r²)`, each source contributes its count rate at
`t₀ + (t − t₀)/(1 + (h + R)/L)`, using consistent lengths for flight path
`L` and the return path. The weight is
`p²/(4πR²) × (E(t)/20 eV)^q`. The calculation splits
weights between 64 evenly spaced path lengths, interpolates rates between
bin centres, holds the first rate for earlier times and multiplies by the
receiving bin width. Empty sample sources use the exposure-scaled open
counts. Do not copy strengths between definitions. For example, in a
separate synthetic case this definition gave 0.337, while using measured
empty sample counts as sources gave 0.320.

The empty-area fit pools both arms. For mean counts `S, O`, exposure ratio
`c` and unit-strength returns `Hs, Ho`, it regresses `S/(cO)`
on `(Hs/c − Ho)/O`, a constant and a linear time trend. Inspect `level`,
the fitted constant at the weighted mean time. A departure from one can
indicate an exposure mismatch. Each pair needs independent contrast and
at least four bins with positive totals in both arms, otherwise it raises
`AnalysisError`. Each pair has its own level and drift. The fit weights
all bins by inverse Poisson ratio variance and constrains strength to be
nonnegative.

If separate strength estimates scatter more than counting noise predicts,
the series is less reproducible than a single fit suggests. For `m > 1`
pairs, the fit measures scatter by the increase in χ² when the slopes
are forced to agree, divided by `m − 1`. It does this before applying
the zero bound. The count variance of the common strength is multiplied
by the largest of one, the overall reduced χ² and the scatter when available.
The reported `standard_error` is one-sided at zero. It assumes independent
pairs and omits source noise and bias shared across pairs. The counts fit
treats the templates as known.

The empty areas cannot determine depth or exponent. Their misfit gives
no warning of the resulting temperature shifts. One return law described
all setups tested on a microchannel plate detector, with a depth of
4.8 ± 2.8 mm and an exponent of 0.24 ± 0.11, leaving about ±4 K of model
uncertainty at room temperature. For this type of detector, try a depth
of 6 mm and an exponent of 0.2.
Other detectors need their own depth and exponent.

### Estimate a sample temperature

To calibrate on a known reference and read other runs with shared uncertainties,
use [thermometry](thermometry.md).

`analysis.sample_temperature` is an explicit [Debye conversion](physics.md#sample-temperature-of-a-debye-solid).
Supply the effective and Debye temperatures in kelvin and the energy (eV),
natural width (eV) and target-to-neutron mass ratio for every line. The
returned ratios follow the input order. Keep the caution with the result.

Near the zero-point floor of three eighths of the Debye temperature,
invert both uncertainty interval endpoints. Flag intervals reaching or
crossing the floor as lacking a positive lower bound.

```python
from nereids import analysis

estimate = analysis.sample_temperature(304.1531, 250., [(1., 0.002, 100.), (125., 3., 100.)])
print(estimate.sample_k, estimate.weak_binding_ratios, estimate.caution)
```

The MCP tool `sample_temperature` uses the same inputs. Rust callers use
`nereids_physics::doppler::sample_temperature`. No fit changes its reported
effective temperature.

## Shared analysis

Temperature inputs, bounds, fitted values and map uncertainties use the
[free-gas effective temperature](physics.md#doppler-broadening) in kelvin.
The estimate key `temperature` and its standard error share this definition.
Reports record it in
`provenance.temperature_model`.

Use `nereids.analysis` to keep selection, settings and the report together. Consult the [defaults](defaults.md) before migrating scripts. Supply measured geometry and set `settings.spectrum.temperature` explicitly. Fit the [forward model](#forward-modeling) above with the same response and geometry.

```python
from nereids import analysis as a

data = a.Dataset.transmission(
    transmission, np.full_like(transmission, .01), energies_ev=energies,
    flight_path_m=25., t0_us=0.,
)
materials = [(u238, .0008)]
settings = a.defaults.fit(data, materials)
settings.instrument = {"Gaussian": [a.Param.fixed(5.), a.Param.fixed(.005), a.Param.fixed(0.)]}
settings.spectrum.temperature = a.Param.fixed(300.)
pixel = a.Selection.pixel(0, 0)
observed = a.spectrum(data, pixel)
report = a.fit(data, pixel, materials, settings)
prediction = report.predicted
fit_energies = report.energies_ev
record = report.as_dict()
print(report.estimates[0].value)  # 0.001 atoms/barn
```

`report.provenance.endf_library` records the nuclear data library used for a spectrum, a map or a replayed pixel. `load_endf` and `IsotopeGroup.load_endf` attach the library to each `ResonanceData` object. Grouping these evaluations preserves that source.

Reports list distinct known libraries in sorted order, separated by commas. The dataset’s `endf_library` is a fallback only for hand-built or unknown sources. A local file ignores that label and, alone, reports `None`.

Region spectra and regional nuisance fits sum the selected sample and open-beam
counts in each bin before normalizing and propagating Poisson uncertainty.
Both arms use the same exclusions. A pixel with zero open counts can still
contribute sample counts. A zero summed open beam drops the bin.

Positive infinite uncertainty omits any point, whatever its transmission.
NaN transmission is missing, as is zero with zero or NaN uncertainty.
A measured zero needs positive, finite uncertainty. A negative uncertainty
makes it invalid. Omitting measured zeros can bias a regional mean upward.
In the fit window, any remaining infinite transmission or invalid uncertainty
fails a spectrum fit. Maps flag failed pixels and reject a shared region
with no usable pixels. `a.spectrum` shows gaps at invalid bins and explains
them in `region_warning`. Desktop **Analyze** and **Results** show warnings.
The missing-point warning gives only a count. The invalid-point error also
gives the first zero-based (row, column) and one-based bin.
Correct the file, change regions or mask pixels with Python `pixel_mask`
or MCP `data.dead_pixels` or `data.mask_path`.

Without counts, a region uses the arithmetic mean of pixel transmissions in
each bin. Unweighted fits give each included bin equal weight, even when
different numbers of pixels contribute. For the mean density of an uneven
region, average the fitted pixel densities. A regional fit can give a lower value.

With more than one selected, unmasked pixel, `region_warning` on the
spectrum, fit, calibration or map report explains that low-count bias cannot
be checked. A transmission map and its MCP summary count missing observations
across all selected pixels in `region_warning`, separately from `dropped_bins`.
`region_fit.region_warning` counts only the pixels used in the shared fit.

A `Dataset` takes a snapshot for fitting. Its fields and array views are read-only. The views may share storage with your input arrays, so leave those unchanged and make a new `Dataset` for a different measurement.

For counts use `a.Dataset.counts(sample, beam, edges_us, t0_us=origin, flight_path_m=length, exposure_ratio=ratio)` or supply `proton_charges=(sample_charge, open_beam_charge)` instead of `exposure_ratio`. A region accepts a list of rectangles in (row start, row end, column start, column end) order with exclusive ends. A pixel inclusion mask alone gives independent fits in `a.map`. Estimate values and errors are two-dimensional NumPy arrays. Use `report.pixel(row, column)` on a map to reconstruct one prediction. Supply `report.pixel(row, column, dataset)` to include observations and residuals. Use the original dataset. Replay checks the fit statistic of that pixel, which cannot identify every change to the data. Replayed fits have `covariance=None`. Fit a single spectrum for full covariance.

Use the counts fit for whole, nonnegative sample and open-beam counts with bin edges in increasing time order, including calibration and maps. Fitting their ratio can bias the density at low counts. Transmission remains available for fractional pairs, bin centres alone, decreasing time edges and maps where the per-pixel mask excludes a bin on a selected, unmasked pixel. Paired ratios use propagated Poisson errors. For other errors, supply transmission and its uncertainties directly.

A weighted transmission fit, including a reference calibration or shared regional fit, warns when the median of `(T/σ)²` across the fitted
bins is below 1.5 times their number. This estimates the effective count per
bin only when uncertainties came from the same counts. Independent errors
can trigger the warning too. Deep lines and narrow windows can still give
biased densities above this threshold. The warning leaves the fit unchanged.
Fit the original counts if they are whole counts with bin edges, or combine
counts into fewer, wider bins before normalizing. A map counts only pixels
with a free parameter and reports the shared regional fit separately.

To share a normalization across a counts map, fit the region, then hold its estimate fixed at the same reference energy. With counts settings and a free first normalization coefficient:

```python
region = a.fit(data, a.Selection.region([(0, 1, 0, 2)]), materials, settings)
held = {e.name: a.Param.fixed(e.value) for e in region.estimates}
settings.spectrum.reference_ev = region.reference_energy_ev
settings.spectrum.normalization[0] = held["normalization coefficient 1"]
report = a.map(data, mask, materials, settings)
```

Use the same pattern for other normalization coefficients, `settings.background` and `settings.spectrum.temperature`. Pixel errors omit uncertainty in held estimates.

To reproduce the former regional defaults on a transmission map, fit normalization and background over the region first. Pixel errors omit the uncertainty of these shared estimates.

```python
settings.region_nuisance = dict(included=a.Selection.map(mask).Map,
                                normalization=True, background=True, temperature=False)
report = a.map(data, mask, materials, settings)
```

To reproduce `region_mask` alone, keep the regional mask above and pass `a.Selection.region([])` as the second argument to `a.map` to fit every pixel.

For either fit path, set `settings.spectrum.excluded` to a shared bin mask. For transmission maps, pass `a.map(data, mask, materials, settings, excluded=excluded)` to skip individual observations. Each true entry excludes one (bin, row, column). Supply the same cube again after restoring settings. Counts fits accept only the shared mask.

Use `settings.as_dict()` and `report.as_dict()` to list public record fields. Access them as attributes, including nested fields such as `settings.spectrum.normalization`.

| Report | Where to read results |
| --- | --- |
| Fit | Each entry in `estimates` has a `name`, `value`, `standard_error` and `bound`. Use `parameter_names` for the ordered labels and `termination_code` for the short stop label. Read `residuals.values` and, for counts, `counts.expected_open` and `counts.expected_sample`. |
| Map | Look up `estimates` by name for the `value`, `standard_error`, `bound`, `at_limit` and `determined` planes. A missing error alone does not imply an undetermined value. Use `fitted`, `converged` and `failed` to select pixels. Read `region_fit` and `held_nuisance` for the regional fit. |
| Fit or calibration | Read `statistic` and `statistic_kind`, `degrees_of_freedom`, `iterations` and `termination`. The `grid` record gives `level`, `max_shift`, `max_pre_origin_fraction` and `uniform_fallback_bins`. |

The former `n_total` is `report.fitted.sum() + report.failed.sum()`. If a callback stops the map early, `report.status_counts.unvisited` counts the pixels not reached. Integer planes retain values outside `report.fitted` where the old arrays had NaN. Use `np.where(report.fitted, report.degrees_of_freedom, np.nan)` to restore that convention. `report.unweighted` indicates residual-variance scaling.

Use `a.Param.free(start, lower, upper)` for explicit bounds and `a.FitSettings.from_dict(settings.as_dict())` to restore settings. Reference fits use `a.defaults.calibration` and `a.calibrate`. Set `settings.reference.temperature_k` and supply one density per component in `settings.reference.densities`. Explicit `(isotope, density)` pairs populate the corresponding entries. Calibration holds the reference temperature and numeric densities fixed independently of the sample settings. Counts calibration can also fit bounded reference densities as described below. The resulting calibration dictionary uses the project record keys.

Set `settings.instrument = a.measured_response(table)` to hold a measured kernel fixed. Set `settings.instrument = "None"` for no broadening. Gaussian timing (µs) and path (m) widths use W = √2 σ in exp(−x²/W²). The third parameter is the exponential decay time (µs). For [reference calibration](resolution-calibration.md), vary at least one geometry or pulse parameter.

For counts calibration with an explicit instrument, a known temperature
and an independently bounded reference density, set
`settings.reference.densities = [a.Param.free(start, lower, upper)]`.
Supply finite nonnegative bounds in atoms/barn. Use one entry per group.
Numeric entries stay constant. The reference fit varies the bounded density
jointly with the free geometry or pulse parameters. Their covariance
includes that variation. Read `report.reference_densities` for the fitted
groups in input order. Each entry gives a generated label (`name`), `value` and
`standard_error` in atoms/barn, and `bound`. A density on a bound has
no standard error and appears in `report.bound_parameters`. The remaining
errors are then conditional on its value.
The calibration transfers only geometry and response to the sample.

`Dataset.counts` detects dead and hot pixels before selecting regions. Set `detect_pixels=False` on the dataset to omit detection. Supplied masks remain active. Inspect `detected_count` and `exposure_source`. Supply both proton charges or an explicit `exposure_ratio`, which takes precedence. Use `exposure_ratio=1.` for equal exposures. Invalid charges raise `AnalysisError`. `CountsFitError` is an alias covering both paths.

The module also exposes `predict`, `detectability` and `energy_grid`.

A truthy return from `progress(done, total, statistic)` requests cancellation. For a two-argument map callback, pass `progress=lambda done, total, stat: callback(done, total)`. Inspect `AnalysisError.kind` and the exception's fields for details. Pass `sigma=None, unweighted=True` only to opt into residual-variance scaling. Check `errors_scaled_by_residual_variance` on the fit.

Regenerate the defaults page from an installed build with `python -c 'from nereids.analysis import defaults; print(defaults.markdown(), end="")' > docs/guide/src/defaults.md`.

### Compare a map pixel with a separate fit

The default transmission normalization energy uses the ends of the selected
energy window after shared fit exclusions. Missing points split the response
grid without moving this reference, even when a point is missing from every
valid selected pixel. A bin missing everywhere is excluded from the map’s
prediction domain. Counts and transmission predictions are NaN at excluded
points. Mask these gaps before taking sums or means.

Counts maps use the pooled open beam for incident flux. A separate pixel fit
uses that pixel's open beam by default, so different beam shapes can change
the result. Use `report.pixel(row, column, dataset=data)` to replay the map
with its original beam and reference energy.

### Compare cached evaluations

Call `nereids.analysis.compare_libraries(fit)` on a single fit or a replayed
map pixel from `report.pixel(row, column, dataset=data)`. It reads only the
local cache. Each member lists missing libraries,
parse warnings, errors and the library files whose SHA-256 matches the fit.
An empty comparison list means fewer than two usable evaluations.
If no readable cached file matches the fitted digest, the warning names
the fitted library when known. A missing digest means identity is unknown.

For each library pair the report gives the largest absolute differences in
total and capture cross sections, in barns. It shows both values, the energy,
and the signed difference (second minus first). Equal absolute differences
select the highest sampled energy. Cold samples use resolved poles in retained
intervals and offsets of ±0.5 and ±1 natural width that fall in retained
intervals. Tabulated extrema guide integration only. Without resolved poles,
the cold peak and wing comparisons are absent.
The Doppler comparison uses the fitted free-gas effective temperature and
retained detector centres. Bins use their time midpoints. The comparison
does not average over bins, fold the instrument response or refit the data.
It leaves the original report and its uncertainty estimates unchanged.

### Pre-origin limits

For each measured bin, `pre_origin_limit` bounds the fraction of the response
to a flat beam that comes from flight times at or below the light transit time L/c. It defaults to `1e-6`
and must lie strictly between zero and one. When this bound prevents a fit
or calibration from reaching its optimum, the counts solver raises
`CountsPreOriginLimitError` and the transmission solver raises
`TransmissionPreOriginLimitError`.

Both exceptions inherit from `AnalysisError`. Compare `fraction` with
`pre_origin_limit` and inspect `time_us` and `bin_end_us` for the limiting
bin edges in microseconds after time zero. Narrow the pulse or exclude bins
starting before `cutoff_us`. On both fit and calibration reports, read
`report.grid.max_pre_origin_fraction`.

## Spatial Mapping

For a counts fit of one pixel or a summed region, `report.count_errors` gives
each fitted value and unit, the Poisson SE and a robust SE in the same units.
The robust SE measures sensitivity to dependence within the summed region
and up to two bins apart. It misses longer correlations. A smaller second
error does not mean a more precise value. Neither error gives calibrated
intervals under dependence or weak identification. Maps and replayed map
pixels omit this sensitivity.

`effective_bins` estimates how many bins determine each value. If their
expected squared influences are v, this is (Σv)² / Σ(v²). Below 10, the
report gives a reason instead of a second error. It also withholds the
second error if a bin with zero fitted beam depends on both free background
scales. Even above the cutoff the estimate can run small. In a synthetic
example with a 15-bin line and independent counts, roughly 92% of estimates
fell within two robust errors of the truth, compared with 95% for two
Poisson errors.

For a counts spectrum with free temperature, read
`s = report.counts.sensitivity` and `s.temperature_error_with_scatter` (K).
The estimate and its Poisson error stay unchanged. This extra error is
conditional on the supplied calibration, background templates and cross sections.
Maps and transmission fits are unchanged.

Each entry in `s.dip_temperatures` gives the zero-based detector `bin` of a
fitted minimum, `temperature_k` and `standard_error` (K). Maxima separate dips.
Each temperature is a linear estimate at the common solution with shared
nuisance parameters and can lie outside the fit bounds. Large shifts can
be unreliable. Count errors use the larger of the common Poisson and
available robust errors as their scale. Disagreement between dips can
itself raise the robust error.
A dip needs enough information to distinguish the common temperature from
zero by one such error with other parameters held. Saturated cores can
still have informative wings. With fewer than two usable dips or a singular
system the extra error is `None` and the list is empty.

The check weights dips by squared influence on the common reading and
subtracts expected scatter including shared covariance. It propagates
excess scatter as independent dip offsets of equal variance. `s.note` flags
disagreement only when there is excess scatter and the extra error exceeds
2.1 times the Poisson error. Two dips give only one contrast, so the error is
very uncertain. Even perfect agreement cannot reveal a bias shared by all dips.

`report.counts.sensitivity` counts supported bins and pairs one and two
bins apart. A selected bin needs an observed count or a positive fitted
mean in at least one arm. Gaps keep their original positions. The two
arms contribute one score per bin. An [HC3-style leverage adjustment](https://doi.org/10.1016/0304-4076(85)90158-7)
divides that score by one minus the pair leverage before applying
[Newey and West (1987)](https://doi.org/10.2307/1913610) weights of
1, 2/3 and 1/3 at lags zero, one and two.

Counts and transmission fits and maps leave density unbounded by default.
A negative estimate can be consistent with zero or indicate a poor fit.
Set `settings.spectrum.groups[i].density = a.Param.free(start, 0., None)` to impose a zero lower bound on component `i`.
A zero lower bound can raise the mean of a weak component by collecting negative fluctuations at zero.

With no open counts in any included bin, a density without a lower bound
has no finite estimate. With no sample counts and a nonnegative additive
floor the same applies without an upper bound. Transmission fits with a
nonnegative constant normalization and nonnegative background also require
some positive transmission for an unbounded upper density. These fits fail
and maps leave the estimate missing. Individual empty bins are allowed.

When pixel uncertainties come from the observed sample and open counts, downward transmission fluctuations receive more weight. The resulting upward density bias can be of order √(bins / open counts per bin) standard errors per pixel. Use `analysis.map` on the raw counts to avoid this bias in low-count maps and in averages over many pixels.

Mean density pull (sample SD) across 256 pixels, with 240 bins, seed 1947 and both densities free. Each pair of fits uses the same ratios. Pull is fitted minus true density, divided by the reported standard error.

| Open counts per pixel per bin | Fe-56, observed variance | Fe-56, expected variance | F-19, observed variance | F-19, expected variance |
|---:|---:|---:|---:|---:|
| 4,000 | +0.230 (0.973) | −0.161 (0.972) | +0.325 (1.049) | +0.011 (1.047) |
| 16,000 | +0.121 (1.083) | −0.075 (1.086) | +0.202 (0.986) | +0.048 (0.983) |
| 64,000 | +0.066 (0.959) | −0.030 (0.957) | +0.052 (1.064) | −0.026 (1.065) |

Catch `FitDidNotConverge` to inspect a stopped fit. Its subclasses `CountsDidNotConverge` and `TransmissionDidNotConverge` inherit `summary` and `detail` from `AnalysisError`. Its `parameters`, `parameter_names`, and `active_bounds` use the same parameter order. The exception also carries `statistic`, `iterations`, `moving` (names of parameters that changed in the last accepted step), and `cancelled`. A true `no_progress` means the solver exhausted its feasible descent steps. The `refinement_level` identifies the quadrature at the returned point. Transmission stops also list parameters with zero sensitivity in `insensitive` when descent fails. A counts error involving an invalid bin carries `arm`, `bin` (zero-based), `time_us` (measured midpoint), `quantity`, and `value`.
In `nereids.analysis`, set `settings.max_iterations` on the fit settings and pass the callback to `fit` or `calibrate`. Maps apply the budget to each fit. Call `report.pixel(row, column)` on an analysis map to inspect the exception. For a saved map without the last iterate, a convergence failure raises `FitDidNotConverge` with `statistic=None`.
- Sample counts, open-beam counts, transmission and uncertainty cubes use shape `(bin, row, column)`.
- For N transmission samples, pass N centers as `times_us`. For counts or binned transmission means, pass N+1 edges as `bin_edges_us` on the dataset.
- `pixel_mask`, when supplied, uses shape `(height, width)` with `True`
  marking pixels to skip.

## Count correlations

Use `a.count_correlations(dataset, selection, excluded=None)` on a uniform
patch, or **Analyze → Region → Count correlations** with all drawn rectangles
and the panel’s bins and mask. Within each arm, gains must stay constant
over time and all pixels must share one spectral shape. Violating these
assumptions can mimic correlation even for independent counts.

Each pixel’s gain is its share of all counts in the included bins of that
arm. Its residual is `(count − gain × bin total) / sqrt(gain)`. For pairs
of residuals x and y, `correlation` is 2Σxy / Σ(x² + y²). Neighbours pair
once at lag 0 and in both directions at lags 1 and 2. Same-pixel pairs use
lags 1 and 2. Gaps stay in place. Read `reason` for missing values. Two
pixels or bins force opposite residuals.

`expected` divides the expected numerator by the expected denominator
under independence, given the pixel and bin totals. For equal totals this
reference is −1/(pixels−1) across neighbours, −1/(bins−1) in time and their
product across both. With few pairs the mean coefficient can differ even
at high counts. In one test with three pixels and three bins, the coefficient
for the same pixel two bins apart averaged −0.35 against a reference of −0.50.

## Pixel Masks

Pixel masks exist **only to exclude pipeline-corrupting pixels** (dead or
hot/railed detector defects).  They are not a data-quality or coverage
filter: low-count pixels are alive and must be kept (the KL-domain fitters
handle them), and coverage/thickness inhomogeneity is a model concern, not a
masking concern.  Downstream, a masked pixel is hard-excluded — never
fitted, `NaN` in the result maps.  Masks are `(height, width)` boolean
arrays, `True` = exclude, and feed directly into
`Dataset.counts` or `Dataset.transmission` as `pixel_mask`.

```python
# Recommended entry point: dead ∪ hot over sample AND open beam.
mask = nereids.detect_bad_pixels(sample, open_beam=open_beam)

# Individual criteria:
dead = nereids.detect_dead_pixels(sample)             # exactly zero in every TOF bin
hot  = nereids.detect_hot_pixels(sample, k_mad=6.0)   # railed/hot point defects
gone = nereids.detect_dead_pixels_chunked([chunk_a, chunk_b])  # intermittent deadness

data = a.Dataset.transmission(cube, uncertainty, times_us=times_us, pixel_mask=mask,
                              t0_us=calibration.t0_us, flight_path_m=calibration.flight_path_m)
settings = a.defaults.fit(data, isotopes)
settings.spectrum.temperature = a.Param.fixed(293.6)
result = a.map(data, a.Selection.region([]), isotopes, settings, calibration=calibration)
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

The NeXus example needs measured `tof_edges_us` and a known `flight_path_m`.
Either can be `None`.

```python
stack = nereids.load_tiff_stack("transmission_stack.tif", pixel_policy="allow")
folder_stack, info = nereids.load_tiff_folder(
    "frames",
    pattern="frame_*.tif",
    sum_chunks=True,        # sum chunked VENUS runs element-wise (default)
    pixel_policy="reject",  # "reject" | "clip" | "allow" (default "reject")
    return_info=True,       # also return the load-provenance dict
)
info["n_chunks"]            # DAQ chunks detected (0 for unchunked frame names)
info["chunks_summed"]       # True when they were summed element-wise
info["n_clipped_pixels"]    # pixels clamped under pixel_policy="clip"
# full key set: n_files, n_chunks, chunk_ids, chunks_summed,
# n_clipped_pixels, chunk_inconsistent, n_unrecognized_files,
# unrecognized_examples
edges_us = nereids.read_tof_sidecar(
    "scan/scan_Spectra.txt",
    n_frames=folder_stack.shape[0],
)

sample = nereids.load_nexus_histogram("sample.nxs")
open_beam = nereids.load_nexus_histogram("open_beam.nxs")
nereids.require_matching_edges(sample.tof_edges_us, open_beam.tof_edges_us)
energies = nereids.tof_to_energy_centers(
    sample.tof_edges_us,
    sample.flight_path_m, delay_us=0.,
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

`require_matching_edges` checks the two axes in acquisition order. A difference in
length or value raises `EdgeMismatchError` with the first differing index and
the corresponding sample and open-beam values.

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
`event_time_zero` falls inside the half-open intervals (seconds on the pulse
clock) are histogrammed. This example assumes each log’s `offset_iso` matches
the bank’s `pulse_time_offset_iso`. Otherwise shift each log’s intervals by
its epoch minus the pulse epoch before intersecting them.  `units` attributes are required on both event datasets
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

`doc-python` invokes `pdoc -o target/book/python --no-show-source nereids nereids.analysis`
after `pixi run build` has produced an importable wheel. Whenever
`bindings/python/python/nereids/__init__.pyi` or PyO3 docstrings in
`bindings/python/src/` change, both the auto-generated `python/`
reference and any affected sections of this curated page should be reviewed
in the same PR.

This page does not execute notebooks or compile-test Python snippets.

### Existing result objects

`CountsFit`, `CountsMap`, `TransmissionFit` and `TransmissionMap` remain
importable from `nereids` for code that constructs or checks existing results.
New calls to `analysis.fit` and `analysis.map` return `FitReport` and `MapReport`.
