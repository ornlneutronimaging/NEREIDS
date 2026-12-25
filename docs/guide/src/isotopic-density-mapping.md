# Mapping isotopic areal densities

Use paired sample and open-beam histograms with measured detector time-bin edges. The worked example also has a reference of known areal density, equal exposures, a flat incident spectrum and negligible instrument broadening. Start in a working directory containing copies of `beam.h5`, `reference.h5` and `sample.h5` from `examples/density_mapping/`. The accompanying generator records the independently integrated bin means.

```python
from pathlib import Path
import json

import numpy as np
import nereids as nr
from nereids import analysis as a

beam = nr.load_nexus_histogram("beam.h5")
ref = nr.load_nexus_histogram("reference.h5")
sample = nr.load_nexus_histogram("sample.h5")
def excluded(run):
    mask = np.zeros(run.counts.shape[1:], dtype=bool)
    for source in (run, beam):
        if source.dead_pixels is not None:
            mask |= source.dead_pixels
    return mask

edges = beam.tof_edges_us
for run in [ref, sample]:
    nr.require_matching_edges(edges, run.tof_edges_us)
```

Every fit, map and calibration needs a response. This synthetic iron example explicitly chooses no broadening for the reference and uses the resulting calibration for both maps. For measured data, load the material evaluation with `nr.load_endf_file` or `nr.load_endf`. Supply each reference density in atoms/barn and the reference temperature in kelvin. Both are required and held fixed during calibration. Sample fit starting values are independent.

```python
iron = nr.create_resonance_data(26, 56, 55., 1e-5, [(50., .5, .15, .8)], formalism="slbw")
reference = [(iron, .00015)]
valid = ~excluded(ref)
data = a.Dataset.counts(ref.counts[:, valid].sum(1), beam.counts[:, valid].sum(1), edges,
                        flight_path_m=beam.flight_path_m, t0_us=.02, exposure_ratio=1.)
settings = a.defaults.calibration(data, reference)
settings.reference.temperature_k = 0.
settings.spectrum.temperature = a.Param.fixed(0.)
settings.instrument = "None"
settings.time_zero_us = a.Param.free(.02, -.25, .25)
settings.flight_path_m = a.Param.fixed(beam.flight_path_m)
cal = a.calibrate(data, a.Selection.pixel(0, 0), reference, settings).calibration
Path("calibration.json").write_text(json.dumps(cal.as_dict(), allow_nan=False))
geometry = nr.Calibration.from_dict(json.loads(Path("calibration.json").read_text()))
```

Both fitting paths accept this calibration. Supply the free-gas effective temperature in kelvin for each map, even when using a calibration. Each pixel has its own incident count in every bin. The response average uses open rates summed across the mapped pixels. Use `settings.background` for beam that bypasses the sample. Raw counts remain in increasing detector-time order with shape (bin, row, column). Supply the sample-to-beam exposure ratio `exposure_ratio` for each pair, here `1.` for equal exposures, or pass `proton_charges=(sample_charge, beam_charge)`. A region can be fitted as one spectrum by summing each count arm over the same pixels before calling `a.fit`.

```python
material = [(iron, .00012)]
def density_map(data):
    settings = a.defaults.fit(data, material)
    settings.spectrum.temperature = a.Param.fixed(0.)
    return a.map(data, a.Selection.region([]), material, settings, calibration=geometry)

axis = dict(flight_path_m=geometry.flight_path_m, t0_us=geometry.t0_us, pixel_mask=excluded(sample))
counts_map = density_map(a.Dataset.counts(sample.counts, beam.counts, edges, exposure_ratio=1., **axis))
```

`counts_map.estimates` is a dictionary. Each of the five background coefficients has a named entry. For example, `first = counts_map.estimates["background coefficient 1"]` gives five arrays of shape (row, column) — `first.value`, `first.standard_error`, `first.bound`, `first.at_limit` and `first.determined`.

The desktop and Markdown report show how many pixels reached each limit. The temperature mean and standard deviation use only converged, determined, free temperatures away from limits. Both are absent if none qualify. Zero densities still count in the density mean. Desktop exports include `limit_counts` in `fit-settings.json`. HDF5 also stores `temperature_standard_error` and an `at_limit_<parameter>` mask for each affected parameter.

For the transmission path, normalize with the two exposure values and pass the measured standard deviations. Use time centres for point samples and edges for counts summed over bins. Supply times in microseconds and keep both arrays in detector order. A transmission reference with known density and uncertainties can also be calibrated with `a.calibrate`.

```python
transmission, sigma = nr.normalize(sample.counts, beam.counts, 1., 1.)
transmission_map = density_map(a.Dataset.transmission(transmission, sigma, bin_edges_us=edges, **axis))

for result in [counts_map, transmission_map]:
    density = result.estimates["density of Fe-56"]
    for y, x in np.ndindex(result.status.shape):
        if result.fitted[y, x]:
            print(y, x, density.value[y, x], density.standard_error[y, x])
        else:
            print(y, x, result.status[y, x])
```

Both maps should give 0.0001 and 0.0002 atoms/barn.
