# Read temperatures from a series of counts

Keep material, detector, beam and pulse response the same. Pair each run
with its measured open beam. Put the known temperature first. Supply `(sample,
open_beam, sample_edges, open_edges, exposure_ratio, empty_mask, foil_mask)`
with full images of whole counts in (time bin, row, column) order, matching
increasing time edges in µs and sample exposure divided by open exposure.
Choose a window within the response with several resolved dips and clear bins
on both sides. All dips enter the fit. Bin midpoints at the starting geometry
select the window. For tantalum use JENDL-5.

```python
import nereids as nr
from nereids import analysis as a, thermometry as th

foil = nr.load_endf(Z, A, library="jendl5")
pulse = a.measured_response(nr.load_resolution(file, flight_path_m=distance_m))
ref, *runs = th.spectra(pairs, block=b, pixel_pitch_mm=pitch, margin=margins,
    depth_mm=depth, energy_exponent=exponent, flight_path_m=path, t0_us=origin, window_ev=window)
bg = ref.background
print(bg.empty_counts, bg.strengths, bg.level, bg.strength)
density = a.Param.free(nominal, lower_density, upper_density)
cal = th.calibrate(ref, foil, density, instrument=pulse, debye_k=theta,
    reference_k=known_k, reference_error_k=sensor_error_k)
for d in cal.report.reference_densities:
    print(d.value, d.standard_error)
print(cal.report.statistic / cal.report.degrees_of_freedom)
for run in runs:
    r = th.read(run, cal, temperature=a.Param.free(start_k, lower_k, upper_k))
    print(r.sample_k, r.error_k, r.interval_k, r.note, r.effective_errors_k)
    print(r.fit.statistic / r.fit.degrees_of_freedom)
```

For a free flight path or time origin, `spectra` takes the starting value and
readings use the value fitted by `calibrate`. Readings keep the material supplied
to `calibrate` even if you later edit the returned records.

- Set `path` (m) and `origin` (µs) with `a.Param.free(start, lower, upper)`
  or `a.Param.fixed(value)`. Match the resolution file to the flight distance.
  Vary at least one geometry or pulse parameter.
- Fit reference areal density (atoms/barn) within wide physical bounds and
  inspect the estimate. For an independently known value use
  `density = a.Param.fixed(value)`. Only fitted densities appear in the report.
  Each run fits its own density and normalization. Use kelvin for the Debye
  and reference temperatures and sensor error, effective kelvin for fit bounds.
- Supply the pixel pitch in mm before summing square blocks of side `b`.
  For already summed images use `block=1` and the pitch of a summed block.
  In each mask, `True` selects a block after summing. Leave a gap between
  masks and redraw them when the foil moves. A stale mask can shift temperature
  by far more than its stated error. Overlapping masks or any block with
  no open counts over the run raise an error. Empty areas need contrast
  and at least four bins in the window with counts in both arms. Check clear
  block counts and individual strengths. Even with matching grids, a changed
  setup needs a new `spectra` call and reference.
- Supply the [detector return](python-api.md#estimate-detector-background-from-images)
  depth in mm, energy exponent and extra (rows, columns) in blocks per side.
  The delayed inverse-square model repeats the edge through the margins.
  Only bins in the window enter the fit of the shared strength and each
  pair's level and drift. Keep earlier frames for interpolation of delayed
  returns at the window edge. The returned templates cover the window.
  The model omits scattering in the foil and capture gamma rays, which can
  matter a few centimetres from the detector. Check the separation yourself.

## Map one run

Pass the original pair and block size. Each square spans `side` blocks in
each direction, so `block=8` and `side=4` give 32 × 32 pixels. Squares start at
the detector origin. Only complete squares entirely inside the foil are fitted.

```python
m = th.map(runs[0], pairs[1], cal, block=b, side=4,
           temperature=a.Param.free(start_k, lower_k, upper_k))
print(m.spread_between_squares_k, m.rms_counting_error_k, m.ratio)
print(m.whole.effective_errors_k, m.whole.note)
```

Each square uses its own measured open beam and projected background.
`sample_k`, `counting_error_k` and `scatter_error_k` are in sample kelvin.
The two local errors use the slope of the Debye conversion. The second
includes excess dip disagreement when available. The whole-foil reading
`whole` supplies the shared calibration, reference and strength errors once.

Spread between squares is the sample standard deviation of their temperatures.
The ratio divides this spread by the root mean square (RMS) of their counting
errors. For independent, equally hot squares, the mean squared counting error
is the expected sample variance, even when errors differ. The summaries omit
masked, failed and unvisited squares. An undefined summary is `None`.

For `n` such squares with similar errors, the ratio fluctuates around 1 by
about `1/sqrt(2(n-1))` from chance alone. The ratio cannot locate a gradient,
so compare separate readings for the two halves of the foil.

Excess spread can reflect a real temperature gradient or model error that
varies with position. On one tantalum foil, the spread between 32 × 32 pixel
squares was about twice the RMS counting error at both room temperature and
800 °C, with no resolved gradient.

Check `status` for `stationary`, `masked`, `unvisited` or a failure message.
Unavailable array values are NaN. Return true from `progress(done, total, statistic)`
to cancel. During the whole-foil reading this stops with an error. During
the square fits it returns the visited results with `complete=False`.

## If the moderator pulse is unknown

Replace the `pulse` assignment above with this [moderator model](resolution-calibration.md).
Use the example values as starts only. The synthetic resolution file illustrates
the format. Check the held intercept, burst and channel widths for your setup.

```python
from nereids import analysis as a

def moderator(alpha_sqrt, beta, storage_fraction):
    grid = a.defaults.moderator_grid
    free, held = a.Param.free, a.Param.fixed
    return {"Moderator": {"energy_bounds": grid[:2], "grid_shape": grid[2:],
        "shape": [free(alpha_sqrt, .02, 4.), held(.27), free(beta, .02, 5.),
                  free(storage_fraction, 0., 1.), held(0.), held(0.)]}}

pulse = moderator(.48, .1, .13)
```

Repeat calibration and reading with `pulse = moderator(.15, 1.5, .65)`.
Agreement across starts does not prove the pulse shape is correct.

## What the error covers

The counts model assumes independent Poisson pairs, known exposures,
Beer–Lambert attenuation, free-gas Doppler broadening and incident rates
from the measured open beam that vary slowly across a response width.
Cross sections stay at their evaluated values. Check
`r.conversion.weak_binding_ratios` and `r.conversion.caution` for the
[Debye conversion](physics.md#sample-temperature-of-a-debye-solid).
Each ratio divides natural plus Doppler width by twice the Debye energy.
A ratio of 4 means four times that scale. Weak binding requires every
ratio well above 1. Near 1 the inferred temperature may be unreliable.

`read` notes nonstationary fits and flags run deviance per degree of freedom
above twice the reference's as a rule of thumb. Check the masks and setup.
`r.fit.counts.sensitivity.dip_temperatures` gives each minimum's `energy_ev`,
linearized effective temperature and error. Like `r.effective_errors_k`,
these temperatures and errors are in effective kelvin.

- `scatter` uses counting noise or a larger robust error plus excess dip
  disagreement modeled as independent offsets of equal variance.
- `calibration` refits along correlated directions of the covariance scaled
  by the reference deviance per degree of freedom or 1, whichever is larger.
- `reference` and `strength` repeat calibration and reading at ±1 standard
  error of each input and take half the difference.

We combine these local shifts in quadrature assuming independent sources.
The strength term is approximate because the same counts supply the templates.
Shared calibration errors correlate readings. The estimate omits template
noise, cross-section uncertainties, count losses and uncertainty in held
inputs such as the pulse, Debye temperature, depth and exponent. In one
test about half a reference temperature bias passed into each reading
without a clear sign in the fit.
`interval_k` converts both endpoints to sample kelvin. `error_k` is half its
width. An interval reaching the Debye floor has no positive lower endpoint.
With one usable dip, singular contrast, a calibration on a bound, missing
covariance or a strength at or below its standard error, see `note` for why
the interval is unavailable. A failed or nonstationary probe also leaves
only `scatter`. A sample fit on a bound raises an error.

In one tantalum series calibrated at room temperature, readings from 390 to
902 K were within 10 K, but at 1096 K the reading was 26 K low with a stated
error of 25 K. One room-temperature pair was 12 K off with a stated error of
7 K, and dip agreement cannot reveal an offset shared by all dips.
