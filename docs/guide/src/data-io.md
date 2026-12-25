# Data I/O and NeXus/TOF

This page documents the Python-facing TIFF, NeXus, normalization, and TOF
energy-grid behavior outside the MCP-specific workflow page.

## Axis Convention

NEREIDS uses the spectral axis first:

```text
(n_energy_or_tof, height, width)
```

This applies to TIFF stacks, NeXus counts, normalized transmission cubes,
uncertainty cubes and the inputs of `nereids.analysis.map`.

For single spectra, use 1D arrays with shape `(n_energy,)`.

## TIFF Stacks

Use `load_tiff_stack(...)` for a multi-frame TIFF:

```python
import nereids

transmission = nereids.load_tiff_stack("transmission_stack.tif", pixel_policy="allow")
# transmission.shape == (n_frames, height, width)
```

Use `load_tiff_folder(...)` for a directory of single-frame TIFF files:

```python
counts = nereids.load_tiff_folder("frames", pattern="frame_*.tif")
```

For multiple TIFFs, select one series with a common prefix and distinct
numeric frame indices. `frame_2.tif` precedes `frame_10.tif`. Different prefixes,
unnumbered files and mixtures of plain and chunked names raise `ValueError`.
Use `pattern` to select filenames with `*` and `?` (case-insensitive).

### Chunked VENUS folders

For `<prefix>_<chunk>_<frame>.tif` (such as `scan_2_00042.tif`), the loader
sums corresponding frames across chunks in numeric frame order. Each chunk
must contain the same frame indices, each exactly once.

To inspect individual frames, pass `sum_chunks=False`. This reads in numeric
chunk order, then numeric frame order. Inconsistent frame sets then give a
`UserWarning` and `info["chunk_inconsistent"]` instead of a `ValueError`.

The loader warns when it sums chunks or clips pixels. Request the details
with `return_info=True`.

```python
counts, info = nereids.load_tiff_folder("scan", return_info=True)
# info == {"n_files": ..., "n_chunks": ..., "chunk_ids": [...],
#          "chunks_summed": ..., "n_clipped_pixels": ...,
#          "n_unrecognized_files": ..., "unrecognized_examples": [...],
#          "chunk_inconsistent": ...}
```

**One acquisition per folder.** The chunk heuristic assumes the folder
holds a single acquisition — the VENUS autoreduce layout, where each run
gets its own directory (the `<chunk>`
field in real names is a run-ish id, e.g. `..._ob_0_116_00000.tif`). It
cannot distinguish same-prefix sibling *runs* co-located in one folder
from DAQ chunks — such siblings would be summed. When a folder may hold
multiple runs, select one with `pattern` or pass `sum_chunks=False`.

### Pixel-value policy

Raw detector counts are non-negative by construction, so a negative or
non-finite pixel signals file corruption or a signed-type readout bug. Both
TIFF loaders take a `pixel_policy` keyword:

- `"reject"` (default): raise `ValueError` naming the file, frame, flat
  index, and value. For corrupt readout pixels, mask them per acquisition
  with `detect_bad_pixels(...)` instead of relaxing the policy.
- `"clip"`: clamp negative values to `0.0`; NaN still raises (clipping a
  NaN would invent data).
- `"allow"`: accept all values verbatim — required for pre-normalized
  transmission stacks, where noise around zero legitimately produces small
  negative values.

### TOF sidecar (`*_Spectra.txt`)

Autoreduced VENUS folders ship a `<run>_Spectra.txt` sidecar whose first
CSV column is each frame's start time in seconds (one row per TOF frame).
`read_tof_sidecar(...)` converts it to the N+1 ascending microsecond bin
edges that `tof_to_energy_centers(...)` expects, synthesizing the closing
edge from the last frame width. Bin uniformity is not required — MCP
shutter segments change the frame width mid-run.

The start-time = left-bin-edge semantics is established from measured
VENUS autoreduce output: the sidecar holds
exactly one row per TIFF frame, starts at 1.12 µs — not zero; the
autoreduce already drops the pre-trigger bins — in uniform 160 ns steps,
and every time value is an exact integer multiple of the 160 ns bin
width (1.12 µs = 7 × 0.16 µs). Bin *centers* would sit at
half-multiples, so `shutter_time` is definitively the frame start (left
bin edge). Note that PLEIADES's sidecar helper uses these values
directly as frame TOFs, which differs from the true bin centers by half
a bin width. `tof_to_energy_centers` evaluates energies at those midpoints. A constant
offset of this kind is absorbed by the fitted t₀ in the energy-scale
fit.

A sidecar can start at zero. Before energy conversion, drop leading frames
and the same number of leading edges until the first remaining edge is
strictly later than t₀ + L/c. At 25 m and t₀ = 0, even 0.05 µs is too early.

A complete VENUS run folder loads to a stack plus energy axis in three
calls:

```python
counts = nereids.load_tiff_folder("scan")                # chunk-aware
edges_us = nereids.read_tof_sidecar(
    "scan/scan_Spectra.txt",
    n_frames=counts.shape[0],                               # validated
)
energies = nereids.tof_to_energy_centers(edges_us, flight_path_m=25.0, delay_us=0.)
```

## Normalization

Raw sample and open-beam arrays can be normalized to transmission:

```python
transmission, uncertainty = nereids.normalize(
    sample_counts,
    open_beam_counts,
    pc_sample=sample_proton_charge,
    pc_ob=open_beam_proton_charge,
)
```

The formula is:

```text
T = (C_sample / C_open_beam) * (PC_open_beam / PC_sample)
```

`sample_counts` and `open_beam_counts` must have identical shape. Optional
`dark_current` is a 2D `(height, width)` array.

Use `analysis.fit` for one spectrum and `analysis.map` for cubes. Raw counts require measured time-bin edges in microseconds.

## NeXus Histogram Loading

For agent-orchestrated NeXus workflows driven by a manifest, see
[MCP Server](./mcp-server.md). This section covers the raw-Python loader.

Use `probe_nexus(...)` to inspect a file without loading full data:

```python
meta = nereids.probe_nexus("sample.nxs")
print(meta.has_histogram, meta.has_events, meta.flight_path_m)
```

This example uses paired histograms with measured time-bin edges.

```python
sample = nereids.load_nexus_histogram("sample.nxs")
open_beam = nereids.load_nexus_histogram("open_beam.nxs")

assert sample.counts.shape[0] == sample.tof_edges_us.shape[0] - 1
```

The loader reads VENUS/rustpix-style histogram data from
`/entry/histogram/counts` and returns:

- `counts`: `float64` array with shape `(n_tof, height, width)`.
- `tof_edges_us`: ascending time edges in microseconds, or `None` if only centres are recorded in `tof_centers_us`.
- `flight_path_m`: optional file metadata.
- `dead_pixels`: optional `(height, width)` mask.

Histogram files may contain multiple rotation angles. The default
`multi_angle_mode="error"` rejects those files because silently summing
projection angles loses information. Choose explicitly:

```python
summed = nereids.load_nexus_histogram("scan.nxs", multi_angle_mode="sum")
angle0 = nereids.load_nexus_histogram(
    "scan.nxs",
    multi_angle_mode="select",
    angle_index=0,
)
```

## NeXus Event Loading

Use `load_nexus_events(...)` when event data must be histogrammed at load
time:

```python
events = nereids.load_nexus_events(
    "events.nxs",
    n_bins=2000,
    tof_min_us=10.0,
    tof_max_us=50000.0,
    height=512,
    width=512,
)
```

The event loader reads `/entry/neutrons/event_time_offset`, `/x`, and `/y`,
bins events into a linear TOF grid, and returns the same `NexusData` shape
contract as the histogram loader.

## Run Health (DASlogs)

A run can be paused mid-acquisition or suffer accelerator beam dips; both
silently reduce the effective exposure of the summed stack.
`run_health(...)` summarizes the slow-control logs under `/entry/DASlogs`:

```python
health = nereids.run_health("sample.nxs")
print(health.pause_fraction)     # time-weighted fraction spent paused
print(health.beam_dip_fraction)  # fraction with power < 0.5 * median
print(health.median_power, health.duration_s)
```

DASlogs PVs log *transitions*, not regular samples — a run paused for 90%
of its duration may contain just two pause entries, so entry means are
wrong. All fractions use last-value-held time-weighted integration over
the run window (`/entry/duration` when present, else the latest log
timestamp, a lower bound).

The PV-name defaults are the SNS ones (`pause`, `proton_charge`); other
facilities pass their own names, and the dip threshold is adjustable:

```python
health = nereids.run_health(
    "sample.nxs",
    pause_pv="pause",
    power_pv="proton_charge",
    power_dip_fraction=0.5,
)
```

Absent PVs (or a missing `DASlogs` group) yield `None` fields — absence is
not an error. A PV that is present but malformed (length mismatch,
non-finite entries, decreasing timestamps) raises `ValueError`.

## TOF Edges to Energy Centers

These examples require measured `tof_edges_us` and a known `flight_path_m`.
Either can be `None` in NeXus. Counts are in ascending time order. For a plot against ascending
energy centers, reverse axis 0 of the counts.

```python
flight_path_m = sample.flight_path_m
energies = nereids.tof_to_energy_centers(
    sample.tof_edges_us,
    flight_path_m,
    delay_us=0.0,
)
```

Fit raw NeXus counts on their measured edges, excluding pixels flagged in either file. This example assumes equal exposures and negligible instrument broadening.

```python
import numpy as np
from nereids import analysis as a

nereids.require_matching_edges(sample.tof_edges_us, open_beam.tof_edges_us)
mask = np.zeros(sample.counts.shape[1:], dtype=bool)
for run in (sample, open_beam):
    if run.dead_pixels is not None:
        mask |= run.dead_pixels
u238 = nereids.load_endf(92, 238)
data = a.Dataset.counts(sample.counts, open_beam.counts, sample.tof_edges_us,
                        t0_us=0., flight_path_m=flight_path_m, exposure_ratio=1.,
                        pixel_mask=mask)
materials = [(u238, .0005)]
settings = a.defaults.fit(data, materials)
settings.instrument = "None"
settings.spectrum.temperature = a.Param.fixed(293.6)
result = a.map(data, a.Selection.region([]), materials, settings)
```

If you construct an energy grid yourself, make sure the grid and every
spectral array use the same order and that `energies.shape[0]` matches the
first array dimension.

## Counts vs Transmission Fitting

See the [worked mapping example](isotopic-density-mapping.md) for fits on raw counts and normalized transmission.
