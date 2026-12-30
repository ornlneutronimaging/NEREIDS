# Read temperatures from a series of counts

Use one run of known temperature to calibrate the flight path and time origin.
Keep the material, detector, beam and pulse response the same throughout.
A series needs a measured open beam for each sample, including the reference.

For each pair supply `(sample, open_beam, sample_edges, open_edges, exposure_ratio,
empty_mask, foil_mask)`. Put the reference first. Use whole counts in
(time bin, row, column) order, matching increasing time edges in µs across
the series and the sample exposure divided by the open exposure. Keep the
full images for the detector return. The energy window selects bins by
their midpoint at the starting geometry. Choose a window within the measured
response with several separated, resolved dips and clear bins on either side.
Every dip in those bins contributes. For tantalum use JENDL-5.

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
d, = cal.report.reference_densities
print(d.value, d.standard_error, cal.report.statistic / cal.report.degrees_of_freedom)
for run in runs:
    r = th.read(run, cal, temperature=a.Param.free(start_k, lower_k, upper_k))
    print(r.sample_k, r.error_k, r.interval_k, r.note, r.effective_errors_k)
    print(r.fit.statistic / r.fit.degrees_of_freedom)
```

- Set `path` (m) and `origin` (µs) with `a.Param.free(start, lower, upper)`
  or `a.Param.fixed(value)`. Match the resolution file to the flight distance.
  The [resolution examples](resolution-calibration.md) and synthetic
  table illustrate the API. Use your own response for data. Vary at least
  one geometry or pulse parameter. For an unknown moderator pulse try
  freeing entries 1, 3 and 4 of `shape` together. Wide trial bounds are
  0.02–4 µs⁻¹ eV⁻½ for `alpha_sqrt`, 0.02–5 µs⁻¹ for `beta` and 0–1 for
  `storage_fraction`. Check that different starts give the same fit.
- Leave reference areal density (atoms/barn) free within wide physical
  bounds unless known independently. Inspect the fitted value and error.
  Sample density and normalization are fitted afresh. Supply the solid's
  Debye temperature, the reference temperature and its standard error in
  kelvin. The reading fit uses bounds in free-gas effective kelvin.
- Supply the pixel pitch in mm before summing square blocks of side `b`.
  For already summed images use `block=1` and the pitch of a summed block.
  Draw two boolean masks per pair with a gap clear of the metal edge.
  Redraw them when the foil moves. A stale mask can shift the temperature
  by far more than its stated error. Overlapping masks or any block with
  no open counts over the run raise an error. Empty areas need contrast
  and at least four bins with counts in both arms. Check the counts of
  clear blocks and the individual strengths for changes between runs.
  Matching grids alone cannot establish a common setup. Use another
  `spectra` call and a new reference for a different setup.
- Supply the [detector return](python-api.md#estimate-detector-background-from-images)
  depth in mm, energy exponent and extra (rows, columns) in blocks per side.
  The delayed inverse-square model repeats the edge through the margins.
  It fits one strength with separate levels and drifts. It omits scattering
  in the foil and capture gamma rays, which can matter a few centimetres
  from the detector. Check the separation yourself.

## What the error covers

The counts model assumes independent Poisson pairs, known exposures,
Beer–Lambert attenuation, free-gas Doppler broadening and incident rates
from the measured open beam that vary slowly across a response width.
Cross sections stay at their evaluated values. Check
`r.conversion.weak_binding_ratios` and `r.conversion.caution` for the
[Debye conversion](physics.md#sample-temperature-of-a-debye-solid).
The line energies, natural widths and mass ratios come from the evaluation.
Each ratio divides natural plus Doppler width by twice the Debye energy.
A ratio of 4 means four times that scale. Weak binding needs every ratio
much larger than 1. Near 1 the inferred temperature may be unreliable.

Inspect `cal.report` and `r.fit` for fit quality and termination. As a rule
of thumb, `read` flags a deviance per degree of freedom more than twice
the reference's. Check the masks and setup. This flag leaves the result intact.
Each entry in `r.fit.counts.sensitivity.dip_temperatures` gives a linear
effective temperature and error in kelvin and the energy of its minimum
in eV (`energy_ev`). The four parts in `r.effective_errors_k` are in
effective kelvin.

- `scatter` includes counting noise, the larger robust error when available
  and excess disagreement between dips modeled as independent offsets
  of equal variance.
- `calibration` uses refits in correlated directions of the calibration
  covariance, scaled in variance by at least one and otherwise by the
  reference deviance per degree of freedom.
- `reference` and `strength` each use half the difference after moving the
  input by one standard error in either direction and repeating calibration
  and reading together.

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
