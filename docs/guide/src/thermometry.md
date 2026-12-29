# Tantalum foil thermometry

Measure the foil once at a known temperature and again at each unknown temperature
with the same instrument settings. Pair each exposure with an open beam. Leave
enough of the image clear of **both foil and metal** to estimate the detector
background. Include clear areas on several sides, even far from the foil.

## Run the example

Use NEREIDS 0.4.0, NumPy and SciPy. Obtain the JENDL-5 neutron evaluation for
Ta-181 in ENDF-6 text format. Save one NumPy archive per pair, for example

```python
np.savez("reference.npz", sample=sample, open=beam, edges_us=edges,
         exposure_ratio=sample_exposure / open_exposure, foil=foil, empty=empty)
```

Use raw integer counts in increasing time order, shaped `(bins, 512, 512)`.
Use matching time bins in both arms, with one more edge than bins in microseconds.
Cover at least 9.6–51 eV for a nominal 25 m path. Mask out bad pixels by zeroing
them in both arms. Supply two disjoint boolean masks shaped `(512, 512)` and
move the foil mask with the foil. Only complete 8 × 8 blocks count as empty.
Keep at least one block with 58 or more foil pixels inside the foil mask.

From the repository root, give the reference temperature in kelvin and list its
file first. This example uses a 300 K reference.

```sh
python examples/thermometry/thermo_recipe.py Ta-181.endf 300 reference.npz hot.npz
```

The CSV gives the filename, corrected sample temperature in kelvin and
`fit_error_K`. This is the fit error only. The reference thermocouple
uncertainty enters separately at 1 K per kelvin of reference error.

## One-point correction

The script fits the reference again with temperature free and prints its
misreading (reading minus known temperature) to standard error. Check the
reference temperature and foil mask if the difference exceeds 15 K.
The script subtracts that same misreading from every sample temperature.
The first row therefore reproduces the input exactly and cannot verify it.

This removes an error shared by all temperatures. If the error changes sign,
the correction makes it worse. The cause of the low uncorrected reference
reading is unknown. The correction cannot compensate for incorrect line widths.
With the original JENDL-5 widths and a room-temperature reference, the corrected
800 °C reading was still about 20 K low.

## What the fit assumes

- The detector background is spatially uniform. The script pools empty areas
  across the series to fit a size and one delay to the detector-wide spectrum.
  The delay scales as 1/√E, with candidates from 0 to 1.2 µs at 20 eV in 0.2 µs
  steps. Source reconstruction assumes a 10% return for three iterations.
  The sample template uses a nominal relative normalization of 0.985.
- A temporary copy of JENDL-5 uses the final published capture and neutron
  widths for 15 levels from Endo et al., *Nuclear Science and Engineering*
  **198** (2024), 786, Table V. All other levels stay unchanged.
  Room-temperature data alone cannot distinguish the two sets of widths.
- The reference determines flight path, time origin and an Ikeda–Carpenter
  pulse with zero prompt intercept, constant storage rate and constant storage
  fraction. The reference density must agree between calibration and a fit
  at the known temperature.
- The source proton pulse is a triangle with a known 0.35 µs full width at
  half maximum. This was not measured at the beamline. The moderator model
  uses a Gaussian with the same variance (0.0204 µs²), holding its standard
  deviation at 0.35/√6 µs.
- With that instrument held, each 10–50 eV fit varies temperature, areal density,
  normalization and a smooth background under the foil, `a₀ + a₁/√E`.
  NEREIDS converts free-gas Doppler temperatures to sample temperatures with
  `analysis.sample_temperature` for a Debye solid (about 224 K for Ta).
  This assumes weak binding, meaning that the natural and Doppler widths
  together must greatly exceed twice the Debye energy for every line.

## Interpreting the error

The script adds the run and reference count errors in quadrature, each scaled
by the square root of reduced deviance when it exceeds one. It also adds the
background uncertainty of their difference in quadrature. To estimate this
term it recalibrates after leaving out each of eight spatial and eight time
blocks from the background fit. Too little empty area or a background
uncertainty above 5 K stops the fit. The reference cancels itself, so its
fit error is zero. Model and resonance uncertainties are excluded.

On one heated tantalum foil, corrected readings were within 8 K of attached
thermocouples whichever of seven runs served as the reference. Checks with
other energy windows and free pulse shapes stayed within 10 K. We chose the
correction and widths after seeing these runs. An independent heated foil
has yet to confirm the result. The example has not been tested above 820 °C,
on other elements or without an empty area.
