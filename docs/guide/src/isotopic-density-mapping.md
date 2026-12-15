# Mapping isotopic areal densities

Use paired sample and open-beam histograms with measured detector time-bin edges. The worked example also has a reference of known areal density, equal exposures, a flat incident spectrum and negligible instrument broadening. Start in a working directory containing copies of `beam.h5`, `reference.h5`, `sample.h5` and `make_example.py` from `examples/density_mapping/`. The accompanying generator records the independently integrated bin means.

```python
from pathlib import Path
import json

import numpy as np
import nereids as nr

beam = nr.load_nexus_histogram("beam.h5")
ref = nr.load_nexus_histogram("reference.h5")
sample = nr.load_nexus_histogram("sample.h5")
edges = beam.tof_edges_us
for run in [ref, sample]:
    nr.require_matching_edges(edges, run.tof_edges_us)
```

Every fit, map and calibration needs a response. This synthetic iron example explicitly chooses no broadening for the reference and uses the resulting calibration for both maps. For measured data, load the material evaluation with `nr.load_endf_file` or `nr.load_endf`. Supply each reference density in atoms/barn and the reference temperature in kelvin. Both are required and held fixed during calibration. Sample fit starting values are independent. Scalar geometry starts a calibration with the [shared bounds](defaults.md). An explicit triple sets a start, lower bound and upper bound and holds companion scalars constant.

```python
iron = nr.create_resonance_data(26, 56, 55., 1e-5, [(50., .5, .15, .8)], formalism="slbw")
reference = [(iron, .00015)]
cal, statistics = nr.calibrate_counts(
    ref.counts.sum(axis=(1, 2)), beam.counts.sum(axis=(1, 2)), edges, reference,
    flight_path_m=beam.flight_path_m, t0_us=(.02, -.25, .25), temperature_k=0., c=1., family="none",
)
Path("calibration.json").write_text(json.dumps(cal.as_dict(), allow_nan=False))
geometry = nr.Calibration.from_dict(json.loads(Path("calibration.json").read_text()))
```

Fit the paired histograms with the counts likelihood. Normalizing them for plotting leaves the fit inputs unchanged. Supply the free-gas effective temperature in kelvin for each map, even when using a calibration. Each pixel has its own incident count in every bin. The response average uses open rates summed across the mapped pixels. Use `background` for beam that bypasses the sample. The five coefficient planes in `counts_map.background_maps` have shape (5, row, column). Raw counts remain in increasing detector-time order with shape (bin, row, column). Supply the sample-to-beam exposure ratio `c` for each pair, here `1.` for equal exposures, or pass `proton_charges=(sample_charge, beam_charge)`. A region can be fitted as one spectrum by summing each count arm over the same pixels before calling `fit_counts`.

```python
material = [(iron, .00012)]
counts_map = nr.map_counts(sample.counts, beam.counts, edges, material, calibration=geometry,
                           temperature_k=0., c=1.)
```

For a separate example with supplied transmission and no counts, generate
bin averages directly from the line shape. Use a stated standard deviation
of 0.001 in each bin. The fit cannot check these weights against counts.
Keep the supplied values and time edges in the same order.

```python
from make_example import iron_transmission

time_edges, values = iron_transmission([.0001, .0002])
transmission = values[:, None, :]
sigma = np.full_like(transmission, .001)
transmission_map = nr.map_transmission(None, transmission, sigma, material,
                                       bin_edges_us=time_edges, calibration=geometry, temperature_k=0.)

for result in [counts_map, transmission_map]:
    for y, x in np.ndindex(result.converged_map.shape):
        if result.converged_map[y, x]:
            print(y, x, result.density_maps[0, y, x], result.uncertainty_maps[0, y, x])
        else:
            print(y, x, result.errors[y, x])
```

The first map index selects the isotope or group. Densities and their one-standard-deviation uncertainties are in atoms/barn. Inspect the convergence mask before using either value. Masked pixels have no fit.
