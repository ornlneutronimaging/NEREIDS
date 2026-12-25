# Quickstart: Python

This example uses the NEREIDS Python bindings to load ENDF data, compute a
forward model, and fit a transmission spectrum.

## Setup

```bash
pip install nereids numpy matplotlib
```

## Load ENDF Data and Compute Transmission

```python
import nereids
import numpy as np

# Load ENDF/B-VIII.1 resonance data for U-238
u238 = nereids.load_endf(92, 238)
print(f"U-238: {u238.n_resonances} resonances, AWR = {u238.awr:.1f}")

# Energy grid: 1 to 30 eV
energies = np.linspace(1.0, 30.0, 2000)

# Compute transmission for 0.001 atoms/barn at 300 K
transmission = nereids.forward_model(
    energies,
    [(u238, 0.001)],
    temperature_k=300.0,
    flight_path_m=25.0,
    delta_t_us=5.0,
    delta_l_m=0.005,
)
```

## Plot the Spectrum

```python
import matplotlib.pyplot as plt

plt.figure(figsize=(10, 4))
plt.plot(energies, transmission, linewidth=0.8)
plt.xlabel("Energy (eV)")
plt.ylabel("Transmission")
plt.title("U-238 Forward Model (0.001 at/barn, 300 K)")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
```

## Spectrum fitting and mapping

Match the response and geometry to the instrument that produced the spectrum.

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
fit = a.fit(data, a.Selection.pixel(0, 0), materials, settings)
print(fit.estimates[0].value, fit.estimates[0].standard_error)
```

The fitted density should be 0.001 atoms/barn.

For detector cubes, pass an inclusion mask to `a.map`. The [density mapping example](isotopic-density-mapping.md) shows how to calibrate a reference and map both paired counts and transmission. See the [analysis API](python-api.md#shared-analysis) for selection, uncertainty and replay.

## TIFF and NeXus Data

TIFF and NeXus loaders put the spectral axis first. Energy conversion here
requires measured `tof_edges_us` and a known `flight_path_m`. Either can be
`None` in NeXus.

```python
stack = nereids.load_tiff_stack("transmission_stack.tif", pixel_policy="allow")

sample = nereids.load_nexus_histogram("sample.nxs")
open_beam = nereids.load_nexus_histogram("open_beam.nxs")
energy_centers = nereids.tof_to_energy_centers(
    sample.tof_edges_us,
    sample.flight_path_m, delay_us=0.,
)
```

Keep counts and edges in ascending time order for fitting. For a plot against
ascending `energy_centers`, reverse axis 0 of the counts.
The [Data I/O and NeXus/TOF](./data-io.md) chapter covers the full workflow.

## Detectability Analysis

Check whether a trace isotope is detectable in a given matrix:

```python
fe56 = nereids.load_endf(26, 56)  # matrix: Fe-56
ag107 = nereids.load_endf(47, 107)  # trace: Ag-107

report = nereids.trace_detectability(
    matrix=fe56,
    matrix_density=0.01,
    trace=ag107,
    trace_ppm=100.0,
    energies=energies,
    i0=1e6,
    resolution="none",
)

print(f"Detectable: {report.detectable}")
print(f"Peak SNR: {report.peak_snr:.1f} at {report.peak_energy_ev:.2f} eV")
```

## Next Steps

- See the [GUI walkthrough](./gui-walkthrough.md) for interactive analysis
- Use the [MCP server](./mcp-server.md) for local AI-agent assisted workflows
- Browse the [Python API reference](./python-api.md)
- Read [Data I/O and NeXus/TOF](./data-io.md) for TIFF, NeXus, and TOF data handling
- Explore the [Architecture](./architecture.md) chapter for the crate structure
- Browse the [API Reference](api/nereids_transmission/) for the full Rust docs
