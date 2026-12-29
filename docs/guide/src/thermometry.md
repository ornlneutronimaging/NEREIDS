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

The CSV gives the filename, sample temperature and estimated error in kelvin.
The first reading is a check with the reference temperature freed.

## What the fit assumes

- The detector background is spatially uniform. The script pools empty areas
  across the series to fit a size and one delay to the detector-wide spectrum.
  The delay scales as 1/√E, with candidates from 0 to 0.6 µs at 20 eV in 0.2 µs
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
- With that instrument held, each 10–50 eV fit varies temperature, areal density,
  normalization and a smooth background under the foil, `a₀ + a₁/√E`.
  NEREIDS converts free-gas Doppler temperatures to sample temperatures with
  `analysis.sample_temperature` for a Debye solid (about 224 K for Ta).

## Interpreting the error

The script scales the count error by the square root of reduced deviance
when it exceeds one. It adds the background uncertainty in quadrature,
recalibrating after leaving out each of eight spatial and eight time blocks
from the background fit. It withholds the table if too little empty area
remains or this uncertainty exceeds 5 K. The error excludes uncertainty in
the instrument model, resonance data and reference temperature.

Tests on one heated tantalum foil with attached thermocouples gave readings
2–10 K low. Using two free pulse shapes or omitting the 10.3 eV line can
change readings by more than 10 K. The example has not been tested above
820 °C, on other elements or without an empty area.
