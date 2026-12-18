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
| `target_spin` | `float` | Target spin from the first range. |
| `scattering_radius` | `float` | Effective scattering radius in fm. |
| `l_values` | `list[int]` | Orbital angular momentum values present in the data. |

### `TransmissionFit`

`fit_transmission` returns densities in atoms/barn, temperature in kelvin, the three normalization coefficients and reference energy in eV. `undetermined` lists free parameter roles with vanishing derivatives. `dropped_infinite_sigma` counts bins excluded for infinite uncertainty. It also returns predicted transmission, chi-square, degrees of freedom, parameter roles, active bounds and covariance.

Supply measured `bin_edges_us` for transmission obtained by dividing sample counts by open-beam counts. Use N+1 edges in the same order as the N observations. Passing `times_us=None` takes the bin midpoints. With edges, `fit.bin_averaged` is true. Without edges the model evaluates each supplied time as a point.

The default incident flux is constant per microsecond of flight time. Supply `incident_flux=[(time_us, rate), ...]` to weight the detector-bin average by the incident spectrum. Times are on the detector clock before broadening. Rates are linearly interpolated. Cover the included bins or pass `extend_flux_nearest=True` to hold the endpoint rates outside the table. The overall rate scale cancels in the ratio.

For the two-resonance, 296 K example below, point-mode bias on noise-free bin-integrated data increases with bin width. Values depend on the line shapes, instrument and fit weights.

| Bin width (µs) | Temperature bias (K) | Fe-56 density bias | F-19 density bias |
|---:|---:|---:|---:|
| 0.125 | +0.84 | -0.010% | -0.035% |
| 0.25 | +3.03 | -0.043% | -0.120% |
| 2 | +207.13 | -2.769% | -6.331% |

A counts map returns a usable fit for a pixel that stops at round-off, but counts that pixel in neither `n_converged` nor `n_failed`.

In `provenance.settings`, each free parameter records its lower and upper limits and
`bound_source`. A policy box is `Policy`. Supplying a box or editing its limits
makes it `User`, even if the numbers match. Older records without a source read
as `Unknown`. Rust callers constructing `FitParameter::Free` specify a `BoundSource`.

`default_bound_parameters` names terms held by a policy limit. For maps this
list covers all fitted pixels. Inspect a replayed pixel for its own list.
For a transmission map, `held_bound_parameters` names terms that reached a
limit in the region fit and were fixed in every pixel.
`held_default_bound_parameters` gives the subset at a policy limit.

Map results expose `error_summary`. Its `counts` group lists the number
of pixels in each error class by parameter, with extra counts for each
term that caused withholding. Several terms can affect the same pixel.
`lines` contains the same sentences in Python, the GUI, MCP and the
Markdown report. When several limits affect one error, the sentence
names them together. Each contributor counts once in the mean.

A mean includes finite values from converged pixels even when no usable
error is available. The summary counts those contributors separately.
`pixel_checks` on a replayed fit gives the conditional covariance, limit
effects and temperature retry details. `error_notes` explains the reasons.
An absent record means the checks were not evaluated. A missing
standard error is still unavailable. The limit check releases one term
at a time. Two limits can have a combined effect that neither release
reveals. No coverage is guaranteed for the remaining errors.

For free temperature the second start uses the endpoint farther from
the initial guess in square root of kelvin, the scale of Doppler width.
With no upper limit the high candidate is four times the initial
temperature or 4 K, whichever is greater. A width span within the square
root of machine epsilon of the high width skips the retry.
The comparison uses the finer grid and a deviance gain above 1e-5.
Within that margin a converged fit wins over a round-off stop.
Without positive residual variance from the first unweighted fit, only
an exact tie favours convergence. A retry cannot establish a global optimum.
Progress counts completed pixels and checks cancellation between starts.

HDF5 map exports with a fit report include an `errors` group.
`names`, `pixel_checks` and `summary` contain UTF-8 JSON bytes. The
checks use row-major pixel indices. `bound_i` is the limit plane for
entry i of `names`, starting at zero. Its codes are 0 for interior,
1 for lower, 2 for upper and 3 for fixed. `status` records fit outcomes.

For counts and transmission maps, `pixel_checks.shape` records the likelihood rise two errors
above and below each free density and temperature, after one bounded
adjustment of the other parameters. A rise outside [4/1.2², 4×1.2²] or an
unavailable probe gives a warning with the side. A larger rise suggests
a narrower range and a smaller rise a wider one. A negative rise means
the probe found a better fit nearby. The optimizer did not reach the
best solution. A blocked or unavailable probe says nothing about shape.
The check does not locate endpoints or change the estimate or error.
A missing error is recorded separately. A result without a warning has no coverage guarantee. The thresholds come from synthetic
independent counts.

Transmission uses the same bins and weights as the fit. With relative
weights the check divides the change in squared residuals by the selected
fit’s residual variance. Without a positive variance the two sides have
no usable error to probe.

For both fitting paths, `bound_parameters` lists the names of free parameters that ended at a lower or upper bound. They have no standard error. When `errors_conditional` is true, the other errors assume those parameters are held at the reported values. These fields also appear on replayed pixels, analysis reports and in calibration statistics.

`degrees_of_freedom` subtracts every declared free parameter from the included bin count, including parameters at bounds or with zero sensitivity. The minimum is zero. Counts use one observation per informative sample and open-beam pair. Without detector background templates, pairs with both counts zero contribute no information.

Unweighted transmission scales covariance by chi-square divided by the reported `degrees_of_freedom`. Standard errors use the square root of that factor. With zero degrees of freedom, scaled errors and standardized residuals are unavailable.

### `TransmissionMap`

`map_transmission` returns density and uncertainty maps in detector coordinates, per-pixel fits and errors, and a completion flag.

### `Calibration`

`calibrate_transmission` and `calibrate_counts` return a pair of a calibration and a fit-statistics dictionary. Pass the calibration through the `calibration` keyword. Use `as_dict()` for JSON and `Calibration.from_dict()` to restore it.

### `NexusData`

Returned by `load_nexus_histogram(...)` and `load_nexus_events(...)`.
For an unlabelled time axis, pass `tof_unit="ns"`, `"us"`, `"ms"` or `"s"`.
Blank units count as missing. A supplied unit must agree with any recorded unit.
Returned times are in microseconds with
the recorded `tof_offset_ns` subtracted when present.

| Property | Type | Meaning |
|----------|------|---------|
| `counts` | `NDArray[float64]` | Counts cube with shape `(n_tof, height, width)`. |
| `tof_axis_kind` | `str` | Either `edges` or `centers`. |
| `tof_edges_us` | `NDArray[float64] or None` | Measured TOF edges in microseconds, length `n_tof + 1`. |
| `tof_centers_us` | `NDArray[float64] or None` | Measured TOF centers in microseconds, length `n_tof`. |
| `flight_path_m` | `float or None` | Flight path from NeXus metadata when available. |
| `dead_pixels` | `NDArray[bool_] or None` | Dead-pixel mask, `True` means dead. |
| `n_rotation_angles` | `int` | Number of rotation angles in histogram input. |
| `event_total`, `event_kept` | `int or None` | Event loader statistics. |

## ENDF Loading

```python
u238 = nereids.load_endf(92, 238, library="endf8.1")
u238_local = nereids.load_endf_file("examples/data/u238_ex027.endf")
```

`load_endf(z, a, library=...)` returns `ResonanceData` for atomic number
`z` and mass number `a`. Each library has its own table of ground-state
isotopes and material numbers. For example, Fe-60 is listed in `jeff3.3`,
`jendl5` and `tendl2023`, but absent from `endf8.1` (the default),
`endf8.0` and `cendl3.2`.

`load_endf` and `IsotopeGroup.load_endf` check the selected table before
reading the cache or downloading an evaluation. A missing isotope raises
`ValueError` with alternative libraries when available. `load_endf_file(...)`
parses a local ENDF file or ZIP archive offline.

The loaders require valid File 3 tables for total, elastic, nonelastic, fission
and capture cross sections when present (MT 1, 2, 3, 18 and 102). They omit
malformed tables for other reactions with a `UserWarning` identifying the
isotope and section. They never reorder energy points.

## Forward Modeling

Forward models and detectability calculations require an instrument response.
Pass `resolution="none"` to omit instrument broadening explicitly. A Gaussian needs all three of `flight_path_m`, `delta_t_us` and `delta_l_m` even when `delta_e_us` is supplied. Prediction arrays and detectability reports record the response in `.provenance`.

Below 5 eV, the scattering warning rounds the minimum energy for display.
The value in `scattering_limit.minimum_ev` retains full precision. If a
warning filter raises this warning as an error, the `nereids` logger
records it and the calculation returns its result. MCP spectrum and map
archives include `scattering_warning` when the limit applies.

For predictions and cross sections, `.provenance` checks the array's data
type, shape and bytes in row order. It returns `None` if any differ.
Restoring the original values, shape and type restores the record.
Reading the record scans the array once.

Use `a.copy()`, `copy.copy(a)`, `copy.deepcopy(a)`, `np.copy(a, subok=True)`
or pickle to keep the record. NumPy operations follow the usual subclass
rules. A derived array that keeps the subclass shows the record only for
identical data. Plain arrays such as `np.asarray(a)` and the default
`np.copy(a)` have no record.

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
Cover the contributing energies, which can extend beyond the detector
window. To hold the nearest kernel outside the table, pass
`extend_response_nearest=True` to `load_resolution` or the fit. The MCP
resolution object accepts the same field. The `extensions` record gives
the energy ranges in eV, including trial geometries and widths.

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

### Broadening a sampled spectrum

Both `resolution_broaden` and `apply_resolution` require an endpoint choice.
Use `ends="supported"` to get NaN wherever the numerical kernel reaches
past the samples. Use `ends="nearest"` to hold the nearest endpoint value.
In both cases, `result.provenance["unsupported_points"]` counts the affected
outputs. `result.provenance["extensions"]` lists ranges actually extended.
Inspect this record before converting to a plain NumPy array. Permission
to extend a tabulated response or moderator grid is separate.

### Predictions on measured time bins

Both predictors require a response. Supply Gaussian widths, a resolution object,
a calibration or `family="none"` for no broadening.
Both predictors evaluate the supplied parameters without fitting. For N bins,
pass N+1 detector times in microseconds as `bin_edges_us`. Supply either
`isotopes=[(ResonanceData, density), ...]` or `groups=[(IsotopeGroup, density), ...]`.
Use areal densities in atoms/barn and supply `temperature_k` in kelvin for both predictors.
Pass `t0_us` in microseconds and `flight_path_m` in metres, or supply a
`calibration` containing the geometry and resolution.

`predict_binned_transmission(bin_edges_us, isotopes, *, refinement_level=0, ...)`
returns a length-N array of dimensionless mean transmissions in input order.
Edges may increase or decrease. The default weighting is uniform in time.
Pass `incident_flux=[(time_us, rate), ...]` for a linearly interpolated
relative rate on the detector clock. Quadrature levels range from 0 to 5.

`predict_counts(bin_edges_us, expected_open, isotopes, *, refinement_level=0, ...)`
requires increasing edges and returns expected counts in a `(2, N)` array,
open beam first and sample second. Supply one nonnegative expected open count per bin before background.
These expected counts also supply the default response weights. Quadrature levels range from 0 to 3.

Supply the sample-to-open exposure ratio `c` or both `proton_charges=(sample_charge, open_beam_charge)`. Use `background` for a floor proportional to the beam. Add beam-independent backgrounds
with `open_beam_background_shape` and `sample_background_shape` in counts
per bin. Their respective multipliers, `open_beam_background_scale` and
`sample_background_scale`, default to one.

### Estimate a sample temperature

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
The estimate key `temperature`, fields `temperature_k` and `temperature_map`,
and their uncertainties share this definition. Reports record it in
`provenance.temperature_model`. Older projects use the same kernel.

Use `nereids.analysis` to keep selection, settings and the report together. Consult the [defaults](defaults.md) before migrating scripts. Supply measured geometry and set `settings.spectrum.temperature` explicitly. The example uses a time origin of zero and a 25 m path.

```python
from nereids import analysis as a

data = a.Dataset.transmission(transmission, sigma, times_us=times_us,
                              t0_us=0., flight_path_m=25.)
materials = [(isotope, 0.001)]
settings = a.defaults.fit(data, materials)
settings.instrument = "None"
settings.spectrum.temperature = a.Param.fixed(300.)
pixel = a.Selection.pixel(0, 0)
observed = a.spectrum(data, pixel)
report = a.fit(data, pixel, materials, settings)
prediction = report.predicted
record = report.as_dict()
```

`report.provenance.endf_library` records the nuclear data library used for a spectrum, a map or a replayed pixel. `load_endf` and `IsotopeGroup.load_endf` attach the library to each `ResonanceData` object. Grouping these evaluations preserves that source.

`Dataset.energies_ev` uses the geometry supplied with the data. It has no knowledge of a reference calibration passed to a fit. After a fit, the spectrum and residual plots use the calibrated scale and omit bins at or before light arrival.

Fit and calibration `result_notes.cautions` name pairs of free terms whose errors cannot be interpreted separately. The warning appears when one minus the squared correlation is at most the square root of machine precision. A timing or path width this small relative to its own error also gets a warning. Reported errors stay unchanged.

For hand-built parameters or a local file, pass `endf_library="ENDF/B-VIII.1"` to `Dataset`, `Dataset.counts` or `Dataset.transmission` when you know the source. A loaded evaluation keeps its own library. Reports list distinct known libraries in sorted order, separated by commas, and use `None` when the source is unknown.

Paired counts require the counts likelihood for fits, maps and calibration.
Contradictory settings raise `AnalysisError`. Provide integer counts and
measured time-bin edges. Only supplied transmissions can use a regional
nuisance fit. Inspecting a saved ratio fit keeps its recorded estimates.

A region sums the selected counts in each arm. A zero summed open beam
leaves the displayed ratio undefined. The likelihood still uses the sample
counts in that bin.

Without counts, a region uses the arithmetic mean of pixel transmissions in
each bin. With more than one selected, unmasked pixel, `region_warning` on the
spectrum, fit, calibration or map report explains that low-count bias cannot
be checked. On a transmission map,
`region_fit.region_warning` carries the same warning when a regional fit is used.

For counts use `a.Dataset.counts(sample, beam, edges_us, t0_us=origin, flight_path_m=length, exposure_ratio=ratio)` or supply `proton_charges=(sample_charge, open_beam_charge)` instead of `exposure_ratio`. A region accepts a list of rectangles in (row start, row end, column start, column end) order with exclusive ends. Pass a boolean inclusion mask to `a.map`. Estimate values and errors are two-dimensional NumPy arrays. Use `report.pixel(row, column)` on a map to reconstruct one prediction. Supply `report.pixel(row, column, dataset)` to include observations and residuals from the original data. Replayed fits have `covariance=None`. Fit a single spectrum for full covariance. Compatibility maps materialize pixel fits on access. Their `errors` entries contain strings for failed pixels.

Use `a.Param.free(start, lower, upper)` for explicit bounds and `a.FitSettings.from_dict(settings.as_dict())` to restore settings. Reference fits use `a.defaults.calibration` and `a.calibrate`. Set `settings.reference.temperature_k` and supply one known density per component in `settings.reference.densities`. Explicit `(isotope, density)` pairs populate the corresponding entries. Calibration holds these values fixed independently of the sample settings. The resulting calibration dictionary uses the project record keys.

A calibration dictionary keeps the fitted response and its `reference_support`.
The window lists measured intervals, gaps and the response envelopes in eV.
Masks split intervals. A gap requires an energy step more than three times
an adjacent step. The opposite side must confirm that ratio within two
steps, unless fewer than two steps remain on that side. This catches
isolated points but can split short runs of coarse spacing near an endpoint. Each retained bin contributes to the
nearest resolved line in its interval, with ties going to the lower energy.
The mean, RMS and largest absolute residual use the stated weighting.
Small residuals on reference lines cannot verify the assumed pulse elsewhere.
For unbounded point responses, each interval retains at least 99% of the normalized response on the level-zero response grid without resonance refinement. This share is relative to the truncated grid and can overstate coverage of the full pulse. `minimum_response_share` gives the smallest retained share across the points. Binned support uses the common evaluation limit at the configured temperature.

Read `result_notes.cautions` first, then `result_notes.details`. The fit and
map convenience functions, calibration statistics and MCP results return
these two lists in a `result_notes` dictionary. The Markdown map report
includes both. The GUI shows the cautions above **Optimizer converged**.
That label describes the optimizer. Check the residuals for agreement
with the data. The cautions name early bins omitted at the light-time
cutoff and give any replacement for a requested normalization energy.

A fit more than three standard deviations above its reference leads with
a caution and the window of largest deficit, when available. Otherwise the
window stays under **Checks and error details**. Weighted transmission uses
the χ² reference for the remaining degrees of freedom. Paired counts use
the conditional binomial deviance reference without a fitting adjustment.
Unweighted fits, stops at round-off and fits without a reference are
excluded. The map counts flagged pixels. For count maps the saved pixel
check `high_deviance` is absent when unavailable, including in older files.

The GUI keeps the calibration contribution visible. Contributions below
1 % of the statistical error are described by this limit. From 1 % to
below 10 %, the summary gives an approximate percentage. Larger contributions
use the units of the fitted value. See **Checks and error details** for the
assumption about independent reference counts. The numerical errors remain
in `provenance.calibration_transfer.errors` and
`provenance.calibration_transfer.reference_terms` in Python and MCP.

Compare the sample intervals with the measured reference intervals and
the energy range sampled by the instrument response. A gap between reference
windows can leave part of the sample outside calibration coverage. Treat an
unknown range as unverified. Read the calibration error separately from the
statistical error. Calibration errors for a counts reference assume
independent reference counts. Pixel errors omit calibration uncertainty.

Check `result.provenance.calibration_coverage` for the sample window.
`extrapolated` flags a measured interval or response envelope outside the
corresponding reference intervals. Maps compare their common domain.
`Unknown` means support is unavailable, including for older calibrations.

For a single spectrum, `result.provenance.calibration_transfer` records both
sample shifts for each one-standard-error direction of the calibration
correlation matrix, converted back to physical units. Each density or
temperature error combines the directional RMS shifts in quadrature.
The two signs contribute even when both shifts have the same sign.
Inspect `shifts` for the larger side and `status` for asymmetry or bounds.
Up to eight independent directions require at most sixteen sample refits.
The central secants in `sensitivity` are in calibration parameter order.
Strong correlation can amplify solver noise by the inverse square root of
the smallest correlation eigenvalue. Mixed curvature between directions is
invisible to these refits. Maps omit them.

A change in residual norm or parameter step in statistical errors above
both 0.1 and eight times the fixed-sample residual displacement flags a
possible change of minimum. This screen can also reject strong nonlinearity
and cannot exclude all changes of minimum.

The covariance in error order sums outer products of the half-differences.
A diagonal entry can be far below the squared RMS, even zero for a purely quadratic shift.
The estimated mean shift sums the two-side averages. A shift above half the
RMS in magnitude raises a warning. Nonlinear shifts can make the RMS differ
from the standard deviation of a Monte Carlo ensemble.

Statistical errors condition on the response. Adding statistical and calibration
variances assumes independence. A shared open beam violates that assumption.

In **Calibrate from a reference sample**, enter the reference temperature
and each density. Use the error fields for their standard uncertainties.
Clear a field to leave the uncertainty unspecified. A blank field never
supplies a zero. Recalibrate and fit again after changing these inputs.

Expand **Checks and error details** to see the requested shifts and the
error from each supplied uncertainty that gave a reliable response.

For a fitted map pixel, open **Residuals** to see its checks. Turn on **Expert** to inspect cached lines for that pixel.
For a single fit, expand **Checks and error details**. The largest deficit
identifies one window worth inspecting. A false-alarm bound applies only
to independent Gaussian errors in the linear approximation.
**Inspect cached lines** searches
local evaluations on demand. Lines centred outside the window can overlap
through their width or the instrument response. A coincidence alone cannot
identify an absorber.

In an MCP single-spectrum manifest, set `fit.inspect_cached_lines` to
`true` to include `cached_lines` when a deficit exists. This can take
time on a large cache. Python's `analysis.residual_coincidences` returns
the same lines and display text. For each cached line, `library` names
the cache location and `in_fit` means the fit included that isotope.
Only `same_evaluation` confirms matching file digests. Even a match
does not establish a contribution from this line. The peak first-elastic percentage uses
all incident neutrons at the reported bin centre. No detector correction
is applied.

The map summary shows both the observed spread across pixels and the
excess after subtracting measurement variance. One refit of the pooled
spectrum estimates the shift due to excess spread. Compare smaller
regions if the excess is significant and the shift exceeds half a
statistical standard error. No refit is needed for zero excess.

At calibration, optionally supply `reference_density_uncertainties` in atoms/barn
(one standard uncertainty or `None` per component) and
`reference_temperature_uncertainty_k` in K. In the analysis API these are
`settings.reference.density_uncertainties` and
`settings.reference.temperature_uncertainty_k`. The calibration saves both
signs of the response change in `reference_support.terms`.

Each fit's `provenance.calibration_transfer.reference_terms` lists shifts per
1% increase in each reference density and per 1 K increase in the reference
free-gas effective temperature. Recalibration uses the larger of that step and
the supplied uncertainty, then rescales both signs to the stated step.
Each supplied uncertainty enables its contribution. To include shifts without
uncertainties, select the extra fits in the calibration panel or pass
`reference_sensitivities=True` at calibration (`settings.reference.sensitivities`
in the analysis API). Other terms report `not computed`.
Check the status before using it. A bound, deficient rank or a mismatch between
opposite shifts above both 10% of the largest magnitude and 1% of the sample statistical error at the tested displacement can invalidate a linear estimate.
Each source adds up to two calibrations and two sample refits. Its shift is
half the difference of the signed sample changes, independent of the
calibration covariance and its secants. Both fits must retain the same bins
and pass the change-of-minimum screen. `refit_minus` and `refit_plus`
are the signed sample changes at the full negative and positive increments.
`minus` and `plus` multiply them by the stated step divided by the increment.
The pairs agree when the uncertainty does not exceed the step.
These checks cannot detect an incorrect pulse model.

Every fit, map and calibration requires an instrument response. Supply a calibration for a sample fit or map, specify a pulse, or choose `family="none"` for no broadening. In `nereids.analysis`, set `settings.instrument = "None"` for this choice. The report records it in `provenance.settings.instrument`. Selecting `family="gaussian"` requires at least one positive width among `delta_t_us` (µs), `delta_l_m` (m) and `delta_e_us` (µs), or the equivalent three entries in `shape`.

During reference calibration, scalar values are starting points. Time origin varies by ±10 µs and flight path by ±5%. To fit Gaussian timing, supply a positive starting width through `delta_t_us` or `shape=(time, path, decay)`, with or without `family="gaussian"`. Time width varies from 0 to 20 µs. Path width and decay stay fixed unless given explicit bounds. A held time width may be zero when another Gaussian width is positive. For `family="tabulated"`, supply a table. The default `shape=(1, 0)` starts from the measured table. Scale varies from 0.1 to 10 and exponent from −1 to 1.

With `family="moderator"` and no `grid`, the pulse rates are evaluated at
each contributing energy, including those beyond the initial synthesis grid.
An explicit grid must span the contributing energies, even when its limits
equal the defaults.
Use `extend_response_nearest=True` in the fit or `IkedaCarpenter`
constructor to hold the nearest pulse outside the grid.
`kernel_at` warns when it uses an endpoint beyond the grid.

A bare `resolution=` object or `family="fixed"` holds the kernel. In `a.calibrate`, an existing calibration supplies the held kernel and the energy selection scale. Time origin and flight path start from the dataset. Any explicit geometry or pulse triple `(start, lower, upper)` holds all companion scalars. Three equal values pin that parameter. At least one geometry or pulse parameter must vary. Both paths accept `family="moderator"` with six starting values for the [moderator pulse](resolution-calibration.md#ikeda-carpenter-analytical-moderator-model). Optional `grid` sets the energy bounds and synthesis counts.

A declared mask must match the detector dimensions. Supply a Boolean
for `detect_pixels`. Explicit `detect_pixels=True`
requires paired count cubes. For a single spectrum or pre-normalized transmission,
omit detection or pass `detect_pixels=False`.

`map_counts` detects dead and hot pixels before selecting regions. Set `detect_pixels=False` on the dataset or map call to omit detection. Supplied masks remain active. Inspect `detected_count` and `exposure_source` (`explicit` or `charges`). Counts fits, calibrations and maps require both proton charges or an explicit `c` ratio, which takes precedence. Use `c=1.` for equal exposures. Pre-normalized transmission requires neither. When used, invalid charges raise `AnalysisError`. `CountsFitError` is an alias covering both paths.

The module also exposes `predict`, `detectability` and `energy_grid`.

A truthy return from `progress(done, total, statistic)` requests cancellation. Inspect `AnalysisError.kind` and the exception's fields for details. Pass `sigma=None, unweighted=True` only to opt into residual-variance scaling. Check `errors_scaled_by_residual_variance` on the fit.

A supplied transmission has no count arms to check its weights against.
Fits, calibration and maps record this in `weight_warning`. An unweighted
fit uses unit weights and estimates the error scale from the residuals.
For a weighted fit, supply a positive uncertainty per observation. Positive
infinity omits an observation. Zero, negative and NaN errors in the fit
window invalidate the fit, including a region with other valid pixels.
Inspecting a saved fit preserves the recorded uncertainty convention.

Regenerate the defaults page from an installed build with `python -c 'from nereids.analysis import defaults; print(defaults.markdown(), end="")' > docs/guide/src/defaults.md`.

### Compare a map pixel with a separate fit

The default transmission normalization energy uses the ends of the selected
energy window after common exclusions. Missing points in individual spectra
split the response grid and leave this reference unchanged.

Counts maps use the pooled open beam for incident flux. A separate pixel fit
uses that pixel's open beam by default, so different beam shapes can change
the result. Use `report.pixel(row, column, dataset=data)` to replay the map
with its original beam and reference energy.

### Compare cached evaluations

Inspect `fit.provenance.residual_screen` for the largest negative sum of
standardized residuals divided by the square root of the window length.
The scan uses 4, 8, 16, 32 and 64 consecutive retained bins and splits at
point gaps as for calibration. Counts use signed deviance residuals.
A deficit cannot identify an absorber. A clean scan cannot exclude one.

For independent Gaussian errors with known standard deviations, the
linearized least-squares residual projection can only reduce the variance
of a unit window. For M windows and score z, `independent_gaussian_union_bound`
equals `min(1, M exp(−z²/2))`, an upper bound on the false-alarm probability.
Calibration uncertainty can correlate residuals even for independent sample errors.
Correlated errors require matched controls.
The response interval is unavailable for a fitted moderator shape.

Call `nereids.analysis.residual_coincidences(fit, control_maxima=...)`
to scan cached evaluations for lines whose half-widths intersect the
response envelope or the reported interval if no envelope is available.
This is a separate lookup. No files are downloaded. The optional controls
are independent null scan maxima exchangeable with the fitted spectrum
under the null. The returned upper-tail rank adds one to both the number
at least as large and the number of controls.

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
select the highest sampled energy. Cold samples use all available
line centres and offsets of ±0.5 and ±1 width within each retained interval.
The Doppler comparison uses the fitted free-gas effective temperature and
retained detector centres. Bins use their time midpoints. The comparison
does not average over bins, fold the instrument response or refit the data.
It leaves the original report and its uncertainty estimates unchanged.

## Single-Spectrum Fitting

### Transmission Data

```python
fit = nereids.fit_transmission(times_us, transmission, sigma, [(isotope, 0.001)],
                              family="none", t0_us=0., flight_path_m=25., temperature_k=300.)
```

`times_us` contains measured detector times. Supply a positive finite standard deviation for every included observation. Pass `excluded` to mask observations. For ordinary fits scalar parameters are fixed. A triple gives the initial value, lower bound and upper bound for a varied coefficient.

### Raw Counts

```python
result = nereids.fit_counts(
    sample_counts, open_beam_counts, bin_edges_us, [(u238, 0.0005)],
    family="none", temperature_k=293.6, flight_path_m=flight_path_m, t0_us=t0_us, c=sample_charge / open_beam_charge,
)
```

Provide nonnegative integer counts in increasing detector time and one more measured edge in microseconds than bins. Each bin has an independent incident count profiled from both arms. The response average includes the normalized transmission and the additive floor. `CountsFit.background` holds the five floor coefficients and `fitted_background` holds the open and sample count-template multipliers.

For a spectrum or region, read `fit.error_summary` on either fitting interface.
Each entry in `estimates` pairs the Poisson-model SE with a robust SE or
the reason it is unavailable. The Poisson error assumes all counts are
independent. The robust error checks dependence between neighbouring pixels
and up to two time bins apart. It can be smaller than the Poisson error.
For independent counts in short simulated spectra, the Poisson error was
more reliable.

The window follows bin positions across gaps. Empty pairs without a possible
detector background contribute neither bins nor pairs. The field
`lag_two_us` gives the range of centre separations for pairs two bins apart.
Finer binning of the same data shortens this window and can lower the robust
error when dependence lasts longer. Treat the error as a sensitivity check.
The short-spectrum caution appears at 64 or fewer informative bins or
at 26 or fewer effective bins for any estimate. These are warnings only.

The green check indicates that the optimizer converged. For a converged
count fit, a deviance more than three standard deviations above its
conditional mean prompts a caution when the reference is available. This
display choice leaves the fit and errors unchanged. The reference makes
no correction for fitting. Dependent counts can raise the deviance. Check
the residuals for structure at resonance lines, which points to a model
mismatch. Neither error accounts for model bias.

Transmission fits show their
supplied or residual-scaled errors and have no count scores.

Read the separate `calibration_se` on each applicable estimate and
`calibration_status` on the summary. For a counts reference, the calibration error assumes independent reference counts. A missing calibration error does
not mean zero. The list in `cautions` distinguishes averaging pixel
ratios, assumptions about weights and a possible bias from low counts.
Map pixels retain their own checks. The regional sensitivity does not
apply to them.

The sensitivity record contains the included bin count, excluded positions,
available pairs, number of interior terms, variance multiplier and weights.
When a saved sensitivity disagrees with the fitted bins, `FitReport`
warns and omits that sensitivity. The fitted values and statistic remain available.
Effective bins measure the concentration of information for a particular
estimate. Greater concentration means fewer effective bins.
The following ranges come from 112,500 synthetic fits. The percentages
give the share of all attempts within two errors of the truth, with
95.45% expected for Gaussian errors. Each range spans the count levels,
applicable targets and dependence patterns for that shape.

| Shape (bins) | Effective bins | Independent Poisson | Independent robust | Dependent Poisson | Dependent robust |
|---|---:|---:|---:|---:|---:|
| Sparse (16) | 4.5–6.4 | 95.47–96.07% | 82.47–83.47% | 63.80–81.73% | 79.67–84.00% |
| Sparse (64) | 14.3–26.3 | 95.20–95.87% | 91.73–91.93% | 60.53–80.47% | 89.73–93.47% |
| Saturated (64) | 16.4–22.0 | 95.00–96.07% | 88.00–90.53% | 63.07–81.40% | 87.27–91.87% |
| Depth 2 (1,024) | 328.7–363.0 | 92.80–95.73% | 92.13–95.40% | 57.27–80.33% | 87.47–95.53% |
| Depth 5 (3,072) | 543.6–569.8 | 95.33–95.80% | 95.20–95.47% | 60.20–80.60% | 93.87–96.47% |

The sparse fits tested density. The bounded fits also tested log width.
In all 96 comparisons with dependent counts, the mean robust error was
closer to the observed scatter than the mean Poisson error. It was often
still too small. For example, at 1,024 bins and three open counts per
pixel per bin, only 87.47–93.07% fell within two robust errors. Many fits
reached a limit. The shapes and depths also differ, so these results
establish no safe minimum number of bins or counts.

When a limit binds, the remaining errors are conditional on that limit.
On a provisional fit, inspect the signed score imbalance in target units.
A missing score record on replay leaves the robust error unavailable.

Check `CountsFit.termination` or the counts calibration statistics key `termination`.
A stationary score gives `"stationary"`. A stop at deviance round-off before score convergence gives `"roundoff"` and retains the estimates.
For a map, `fits[row, column]` retains that result, `converged_map` is false and `errors` has no entry for it.
The analysis fit report describes this stop as “Deviance reached round-off before convergence”.
Transmission fits that converge report `"statistical"` or `"step_size"`.

When neither search can find an improving step, a fit or calibration can return `"roundoff"` with the current estimates and covariance. The optional `stop_message` says “Search stopped before convergence” and reports the estimated distance to the optimum in standard errors. It takes the larger of the bounded Fisher or Gauss–Newton estimate and a secant estimate from the slopes at both ends of that step. A step that rounds to zero or fails to reduce its downhill slope leaves the search error in place. The estimate is local and can miss a flat region with a much better fit farther away. The limit is 0.01 standard errors, equivalent to a predicted gain of 5e-5 in half the statistic. A valid trial must limit loss to both 5e-5 and the predicted gain plus a rounding allowance. If the full step overshoots, its loss can instead be covered by the reversed endpoint slope plus rounding, provided the initial downhill slope is at most 5e-5 and a shorter trial at the secant minimum passes both loss limits. A singular matrix, a missing sensitivity or a statistic above 5e-5 divided by machine epsilon leaves the search error in place. A retained map pixel counts toward `n_total` and contributes to neither `n_converged` nor `n_failed`.

`CountsFit` includes the two predicted histograms, fitted densities, temperature, standard errors and covariance. On both paths, sample fit uncertainties exclude uncertainty in the calibration used for the fit. The `roles` field gives the row and column order of the full covariance matrix. Rows and columns without estimated uncertainty contain NaN. Roles use one-based parameter numbers and both fits label bounds as `free`, `fixed`, `lower`, or `upper`. Per-pixel failures are exception objects. Both fits report `statistic` and `degrees_of_freedom`. The statistic is the Poisson deviance (twice `half_deviance`) for counts and raw χ² for transmission. Maps expose `statistic_map` and `degrees_of_freedom_map`. Transmission’s `chi_squared_map` contains raw χ². Configuration and fit failures raise `CountsFitError`.

| Option | Meaning |
|--------|---------|
| `groups`, `initial_densities` | Fit one density per isotope group with fixed member fractions. |
| `density_bounds`, `density_free` | Bounds and fit flags in component order. |
| `temperature_k` | Required temperature in kelvin. Use 0 explicitly for no Doppler broadening. |
| `fit_temperature` | Fit temperature from the supplied `temperature_k` start. |
| `incident_flux` | Optional detector-clock pairs of time in microseconds and nonnegative relative rate. |
| `extend_flux_nearest=True` | Hold the nearest tabulated rate outside the supplied detector times. Otherwise cover the included bins. |
| `uniform_flux=True` | Use a flat rate for the response average. Omit `incident_flux` with this option. |
| `background` | Five [transmission background coefficients](physics.md#poisson-kl-divergence) in order. Each is a fixed value or (initial, lower, upper). All default to fixed zero. |
| `open_beam_background_shape`, `sample_background_shape` | Additive background counts per measured bin for each arm. |
| `open_beam_background_scale`, `sample_background_scale` | A fixed multiplier or (initial, lower, upper) for the corresponding template. Both default to one. |
| `fit_b0`, `baseline` | Fit sample normalization and configure the quadratic baseline in log energy. |
| `excluded` | One boolean per detector bin. True excludes both arms. |
| `flight_path_m`, `t0_us`, `resolution` | Fixed instrument calibration. A resolution object supplies its own flight path. |

### Pre-origin limits

Each detector bin must start at or after the flight time for the highest
usable energy. Shorten the high-energy window if an edge crosses that limit.
Increasing `pre_origin_limit` only permits a larger omitted pulse tail.

For each measured bin, `pre_origin_limit` bounds the fraction of the response
to a flat beam that comes from flight times at or below the light transit time L/c or above the lowest usable sample evaluation end. It defaults to `1e-6`
and must lie strictly between zero and one. When this bound prevents a fit
or calibration from reaching its optimum, the counts solver raises
`CountsPreOriginLimitError` and the transmission solver raises
`TransmissionPreOriginLimitError`.

Both exceptions inherit from `AnalysisError`. Compare `fraction` with
`pre_origin_limit` and inspect `time_us` and `bin_end_us` for the limiting
bin edges in microseconds after time zero. Narrow the pulse or exclude bins
starting before `cutoff_us`. Successful fits and calibration statistics
report `max_pre_origin_fraction`.

## Spatial Mapping

Counts and transmission fits and maps leave density unbounded by default.
A negative estimate can be consistent with zero or indicate a poor fit.
For a single component, pass `density_bounds=[(0., None)]` to impose a zero
lower bound. For multiple components, supply one pair per component and use
`(None, None)` to leave a component unbounded. A zero lower bound can raise
the mean of a weak component by collecting negative fluctuations at zero.

With no open counts in any included bin, a density without a lower bound
has no finite estimate. With no sample counts and a nonnegative additive
floor the same applies without an upper bound. Transmission fits with a
nonnegative constant normalization and nonnegative background also require
some positive transmission for an unbounded upper density. These fits fail
and maps leave the estimate missing. Individual empty bins are allowed.

A supplied transmission may already contain a bias. When pixel uncertainties come from the observed sample and open counts, downward transmission fluctuations receive more weight. The resulting upward density bias can be of order √(bins / open counts per bin) standard errors per pixel. Use the original pair with `map_counts` whenever available.

For pre-normalized transmission, Python emits a warning for a spectrum
or once per map when the supplied errors resemble counting errors and
the estimated upward bias reaches half a standard error. Read
`fit.low_count_warning` or `mapped.error_summary["low_count_warning"]`.
The map reports the number of affected pixels and their median implied
count. A replayed pixel has its own warning. The GUI and MCP use the
same text. The separate region warning concerns averaging transmissions.

The estimate uses included bins with supplied errors, the measured
transmission T and its fitted value Y. The fitted baseline B retains
the normalization, background and fixed matrix with free densities
set to zero. At equal exposures, independent Poisson counts give
s² ≈ T(1+T)/N, where N is the expected open count per bin. Unknown
exposures and data processing can change this relationship. The implied
count describes precision under that assumption.
The fit cannot tell how the errors were obtained. If raw counts are
unavailable, use errors from a smooth or independent estimate.

For at least three included bins with T > 0 and 0 < Y < B, approximate
the density response by d = Y log(B/Y). A factor a = min(1, 10d) reduces the influence of
nearly transparent and saturated bins. With weights a d² / [T(1+T)],
the log errors must fit the counting curve with a fitted offset better
than a constant. The weighted mean implied count is
Σ a(d/s)² divided by the sum of the weights. The estimated bias in
standard errors is Σ a d(1+2T)/[T(1+T)] divided by √Σ a(d/s)².

The half-error threshold comes from synthetic 64-bin lines with a
single free density. More informative bins can trigger a warning at
higher counts. An independent error floor or a subtracted background
can flatten the counting curve enough to hide a bias larger than half
an error. Flat spectra, fewer than three contributing bins and a
baseline that cannot be evaluated are also outside this check.
Independent errors can follow the same counting curve and trigger the
conditional warning. Line shapes, nuisance terms and correlations can
change the bias. Silence gives no guarantee. No fit weights, values or
errors are changed by this check.

Mean density pull (sample SD) across 256 pixels, with 240 bins, seed 1947 and both densities free. Each pair of fits uses the same ratios. Pull is fitted minus true density, divided by the reported standard error.

| Open counts per pixel per bin | Fe-56, observed variance | Fe-56, expected variance | F-19, observed variance | F-19, expected variance |
|---:|---:|---:|---:|---:|
| 4,000 | +0.230 (0.973) | −0.161 (0.972) | +0.325 (1.049) | +0.011 (1.047) |
| 16,000 | +0.121 (1.083) | −0.075 (1.086) | +0.202 (0.986) | +0.048 (0.983) |
| 64,000 | +0.066 (0.959) | −0.030 (0.957) | +0.052 (1.064) | −0.026 (1.065) |

### Pre-Normalized Transmission Cubes

```python
result = nereids.map_transmission(times_us, transmission_cube, sigma_cube, [(isotope, 0.001)],
                                 family="none", temperature_k=293.6, t0_us=0., flight_path_m=25., dead_pixels=dead)
```

### Raw Count Cubes

```python
result = nereids.map_counts(
    sample_counts_3d, open_beam_counts_3d, bin_edges_us,
    [(u238, 0.0005)], family="none", temperature_k=293.6, flight_path_m=flight_path_m, t0_us=t0_us, c=charge_ratio,
)
```

`CountsMap` holds `half_deviance_map`, `degrees_of_freedom_map` and a fit or error for each live pixel. Each pixel profiles its own beam. Response weights use the summed open counts from included pixels at each time, divided by bin width. A single fit or calibration uses its own open counts by default. The rate is interpolated linearly between included bin midpoints on the detector clock and held constant at the ends. The observed beam is already broadened. This weighting is exact when the beam is smooth across a resolution width.

Fits and maps expose `extensions`. Each entry gives the table, start,
end and unit of an interval using a nearest endpoint. Reports,
calibration statistics and binned predictions carry the same list in
`provenance`. For rates derived from the open beam, the first and last
included bin centres supply the rates out to their respective outer edges.

`flux_weighting` reports `open`, `pooled_open`, `explicit` or `uniform`. A bin with zero integrated weight uses a uniform response average and stays in the likelihood. See `uniform_fallback_bins` or `uniform_fallback_bins_map`. Each included bin contributes one signed square root of deviance to `residuals`. Degrees of freedom count included bins with positive combined counts or a positive detector template with a potentially positive scale minus all free parameters after profiling. At a few counts per bin, deviance per degree of freedom need not be near one.

Grid refinement checks both parameter shifts in standard errors and the largest
change of a predicted bin in units of noise. Unweighted fits estimate this
noise from residuals. Counts use twice the change in square root of expected
counts. A bin passes at 0.1 noise standard deviations or an absolute change
of 0.00001 in transmission (the equivalent fraction of the open beam for
counts). The absolute threshold prevents roundoff and interpolation error
from driving refinement of nearly noiseless spectra.

`max_grid_shift` reports the larger normalized change, or `None` when no
parameter is interior. If every varied parameter reaches a bound, the fit
runs on at least one finer grid. Map replay without observations returns predicted transmission. Supply the dataset to recover expected counts and residuals.

Single fits and calibrations accept `max_iter` and `progress(done, total, statistic)`. The [defaults table](defaults.md) gives the iteration limits. The budget covers all grid levels. At the initial estimate, `done` is zero. Each subsequent report gives the cumulative iteration count, the iteration limit and the current chi-square or Poisson deviance. Returning true cancels the fit. Callback exceptions propagate to the caller.

Catch `FitDidNotConverge` to inspect a stopped fit. Its subclasses `CountsDidNotConverge` and `TransmissionDidNotConverge` inherit `summary` and `detail` from `AnalysisError`. Its `parameters`, `parameter_names`, and `active_bounds` use the same parameter order. The exception also carries `statistic`, `iterations`, `moving` (names of parameters that changed in the last accepted step), and `cancelled`. A true `no_progress` means the solver exhausted its feasible descent steps. The `refinement_level` identifies the quadrature at the returned point. Transmission stops also list parameters with zero sensitivity in `insensitive` when descent fails. A counts error involving an invalid bin carries `arm`, `bin` (zero-based), `time_us` (measured midpoint), `quantity`, and `value`.

For an iteration budget $M$ and $p$ free parameters, the following bounds include grid checks and evaluations at the starting and final estimates.

| Path | Predictions | Jacobians |
|---|---:|---:|
| Transmission | $(42+p)(M+6)+30$ | $(1+p)(M+6)+12$ |
| Counts fitting | $224(M+4)+13$ | $112(M+4)+8$ |
| Counts calibration | $128(M+4)+13$ | $113(M+4)+8$ |

Transmission can refine through six grid levels and counts through four. Counts calibration tries up to sixteen trust-region predictions before the line search. For $g$ free instrument parameters, a transmission Jacobian adds at most $3g$ prediction sweeps per included segment and a counts calibration Jacobian adds at most $4g$. The cost of each sweep depends on the material and grid.

For maps and counts calibration, `threads` (`settings.threads` in `nereids.analysis`) overrides `RAYON_NUM_THREADS`. With both unset, the worker limit is one fewer than the available logical CPUs, clamped to 1–4. Numerical results are identical for any worker count.

Maps use at most one worker per selected pixel and per available logical CPU. Counts calibration uses one worker below 1,024 bins. Larger spectra use up to four workers, limited by the number of free geometry and pulse parameters. Read `threads_used` on map and calibration reports or in the statistics dictionary returned by `calibrate_counts`.

In `nereids.analysis`, set `settings.max_iterations` on the fit settings and pass the callback to `fit` or `calibrate`. Maps apply the budget to each fit. For a failed pixel, `map_counts` and `map_transmission` provide a message in `errors[row, column]`. Read `error_details[row, column]` for both failure reasons when two starts fail. The message numbers bins from one. Array indices start at zero. Call `report.pixel(row, column)` on an analysis map to inspect the exception. For a saved map without the last iterate, a convergence failure raises `FitDidNotConverge` with `statistic=None`.

Map fits have empty predicted spectra by default. Pass `keep_map_spectra=True` to retain `expected_open` and `expected_sample` per pixel.
For maps, `progress(done, total, statistic)` receives completed and total pixels with `statistic=None`. Returning true cancels before the next pixel. The convenience map functions also accept two-argument callbacks. Partial maps have `complete=False` and retain completed pixels.

Shape contract:

- `sample_counts_3d`, `open_beam_counts_3d`, `transmission_3d`, and
  `uncertainty_3d` use shape `(n_energy, height, width)`.
- `times_us` has one entry per transmission plane. Counts require one more time-bin edge than the number of count planes.
- `dead_pixels`, when supplied, uses shape `(height, width)` with `True`
  marking pixels to skip.

## Pixel Masks

Pixel masks exist **only to exclude pipeline-corrupting pixels** (dead or
hot/railed detector defects).  They are not a data-quality or coverage
filter: low-count pixels are alive and must be kept (the KL-domain fitters
handle them), and coverage/thickness inhomogeneity is a model concern, not a
masking concern.  Downstream, a masked pixel is hard-excluded — never
fitted, `NaN` in the result maps.  Masks are `(height, width)` boolean
arrays, `True` = exclude, and feed directly into
`map_transmission(dead_pixels=...)` or `map_counts(dead_pixels=...)`.

```python
# Recommended entry point: dead ∪ hot over sample AND open beam.
mask = nereids.detect_bad_pixels(sample, open_beam=open_beam)

# Individual criteria:
dead = nereids.detect_dead_pixels(sample)             # exactly zero in every TOF bin
hot  = nereids.detect_hot_pixels(sample, k_mad=6.0)   # railed/hot point defects
gone = nereids.detect_dead_pixels_chunked([chunk_a, chunk_b])  # intermittent deadness

result = nereids.map_counts(sample, open_beam, bin_edges_us, isotopes,
                            temperature_k=293.6, c=charge_ratio, calibration=calibration, dead_pixels=mask)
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
`bindings/python/src/` change, both the auto-generated `python/`
reference and any affected sections of this curated page should be reviewed
in the same PR.

This page does not execute notebooks or compile-test Python snippets.

### Thickness variation across a fitted map

`thickness.density_sd` reports the weighted mean and population standard
deviation of pixel densities. Weights w sum to one and follow the retained
open counts or the number of contributing transmission bins. The excess
variance subtracts the sum of w(1−w) times each pixel error variance.
`excess_sd` uses the nonnegative part and `variance_se` estimates the sampling
error of the variance difference.

The uniformity test uses all free pixels with positive error variances.
It compares the inverse-variance sum of squared deviations from their
precision-weighted mean with a chi-square distribution on N−1 degrees
of freedom, where N counts those pixels. Fewer than two cannot reject
uniformity. The test also requires positive excess variance.
Fixed and bound pixels contribute to the descriptive spread with zero
estimated noise, set `limited` and stay out of the chi-square test.

For independent Gaussian errors with known variances the union bound
over components limits false alarms to 1% per uniform map. With estimated
variances this is an asymptotic approximation as the degrees of freedom
per pixel grow. Few degrees of freedom can inflate the false-alarm rate.
The rate need not hold with active bounds or correlated pixels. A shared
open beam can hide real steps. Spatial blur can raise the false-alarm rate.

`thickness.shifts` uses pixel deviations scaled by the ratio of excess
to observed spread separately for each density. This scaling can smooth
rare outliers such as pinholes. Fixed and bound pixels still enter this
mixture. Check `limited` before interpreting the shift. Zero excess needs no mixture fit. Each pixel contributes its predicted spectrum at the
pooled nuisance parameters. The fit of their average is compared with
the contributing mean density. Counts use open-beam weights per bin
and total exposure weights for the mean. Synthetic count means are rounded
to 1/65536 count at common exposure scaling.

A significant excess in any density and a shift larger than half the
pooled statistical error set `flagged`. A missing pooled fit, incompatible
masks, rank loss, pooled or mixture bounds or count background templates can prevent the
estimate. Check `status`. Only pixel fits contribute to solver warning counts.


### Elastic first collisions

`fit.provenance.first_collision` lists retained detector bin centres and
the maxima of three fractions for a homogeneous sample. With total and
elastic optical depths τ and τₑ, the elastic share of removals is τₑ/τ
and the incident fraction is (1 − exp(−τ)) τₑ/τ. The third quantity
divides that incident fraction by exp(−τ). A transparent bin has no
defined share. Inspect `scope` for unavailable or inconsistent inputs.

These are incident-energy inventories before instrument averaging.
The calculation excludes angular acceptance, rescattering, inelastic
feed, detector efficiency and migration between bins. Neither solid
angle alone nor this inventory bounds the signal scattered into a
detector bin. Replay a pixel with its observations for its inventory.

### Count dependence

If the deviance is high, look first at the fit residuals. Structure at
the resonance lines suggests that the model misses part of the spectrum.
Dependence between counts can also raise the deviance of a summed
spectrum. Test for it on a registered flat field or a locally homogeneous
patch. In Analyze,
draw the patch, open **Count dependence**, and enter any bin windows
as start and exclusive end pairs. Save each result as a separate JSON
file. For line-free repeats, enter each preselected window separately.

`analysis.count_correlations(dataset, selection, windows, mask)` accepts
raw paired counts independently of fitting. Use an empty window list
for the entire acquisition. True mask entries exclude time positions.
Window pairs can be tuples or lists read from JSON. Supply strictly
increasing time edges and nonempty rectangles inside the detector.
Gaps retain their original positions. A correlation needs measurable
residual variation in both series. Its error also needs that variation
in every leave-one-group-out estimate. The difference reports the
smaller of the two pair counts.
For example, select the first eight rows and columns with
`analysis.Selection.region([(0, 8, 0, 8)])`. The MCP tool
`count_correlations` takes the two count cubes, time edges, rectangles,
windows and optional time and pixel masks. The MCP fit summary includes
both regional errors and their availability.

Inspect sample and open separately. Compare edge pairs with pairs four
pixels apart, their difference and its grouped standard error. The
diagnostic includes same-pixel and complete subregion controls. The
saved record identifies selected pixels, axis, exclusions, windows,
gain folds, pair definitions and jackknife method. A single summed
spectrum cannot establish spatial correlation. Fitted score products
are available in its sensitivity record.

A coherent excess relative to controls and uncertainty gives evidence
against independent counts. No resolved excess does not establish
independence. Registration, gradients, drift, finite-field centering
and model discrepancy can change the estimates. These checks do not
identify a detector mechanism or choose the robust error window.
