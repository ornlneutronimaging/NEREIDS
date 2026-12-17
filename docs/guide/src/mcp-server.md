# MCP Server

NEREIDS can run as a local Model Context Protocol (MCP) server so an AI
agent can inspect neutron-resonance inputs, validate a dataset manifest, and
launch spectrum or density-map fitting through the Python bindings. The MCP
server is intended for local agent orchestration, for example a user prompt
such as "help me process the data here" in a directory that contains a NEREIDS
manifest.

The MCP interface is experimental. It is useful for demos and agent-assisted
workflows, but the Python and Rust APIs remain the stable interfaces for
scripted analysis.

See also: [Data I/O and NeXus/TOF](./data-io.md) for the raw-Python NeXus,
TIFF, normalization, and TOF energy-grid flow that the MCP workflow wraps.

## Installation

Install the optional MCP dependency and run the stdio server:

```bash
pip install "nereids[mcp]"
nereids-mcp
```

From a source checkout, build the Python extension first:

```bash
pip install maturin
maturin develop --release -m bindings/python/Cargo.toml
pip install "fastmcp>=3.0"
python -m nereids.mcp
```

In the repository Pixi environment, `fastmcp` is intentionally not a default
dependency because it can conflict with conda metadata packages. Install it
manually in the environment when MCP support is needed.

### Behavior when `fastmcp` is not installed

The two entry points differ on purpose:

| Entry point | Without `fastmcp` |
|-------------|-------------------|
| `nereids.mcp.main()` (called by the `nereids-mcp` console script) | Raises `ImportError("fastmcp is required for the MCP server. Install it with: pip install nereids[mcp]")`. |
| `nereids.mcp.mcp` (lazy attribute) | Raises `AttributeError` with the same install instruction embedded in the message. |

The attribute path raises `AttributeError` rather than `ImportError` so that
attribute-walking tools (pdoc, IDE introspection, `hasattr`) can treat `mcp`
as absent rather than crashing. Callers who explicitly catch `ImportError`
to detect a "MCP not installed" state should switch to either calling
`nereids.mcp.main()` (which still raises `ImportError`) or using
`hasattr(nereids.mcp, "mcp")` as the feature-detection probe.

## Client Configuration

An MCP client can launch the server with the `nereids-mcp` console script:

```json
{
  "mcpServers": {
    "nereids": {
      "command": "nereids-mcp"
    }
  }
}
```

## Tools

Each tool returns an object with a `warnings` list, empty when there
are no warnings. It includes evaluation parser messages, region warnings
and stops at round-off. Tool errors include warnings raised before the
error. Calls run one at a time so warnings from different requests stay
separate. Capture includes Python warnings from dependencies and can
include unrelated work in the same process. In Python, an exception
carries the messages in `warnings` when warnings preceded the error.
Maps report the number of stops at round-off and, where available,
the number of score warnings and their maximum projected bound.
The saved workflow summary includes the same warnings.

Low-level physics tools operate on an in-memory isotope registry:

- `sample_temperature(effective_k, debye_k, lines)` estimates a Debye
  sample temperature and returns the weak-binding ratios in input order.
  Near the zero-point floor of three eighths of the Debye temperature,
  invert both uncertainty interval endpoints. Flag intervals reaching or
  crossing the floor as lacking a positive lower bound.
- `list_isotopes(z)` lists naturally occurring isotopes in `isotopes`.
- `load_endf(isotope, library="endf8.1")` loads resonance data such as
  `"U-238"` or `"Fe-56"` into the registry.
- `get_resonance_parameters(isotope)` returns loaded resonance metadata.
- `compute_cross_sections(...)`, `compute_transmission(...)`,
  `forward_model(...)`, and `detect_isotopes(...)` run direct physics
  calculations. For transmission, forward modeling and detectability, pass
  `resolution="none"` for no broadening or provide a Gaussian or tabulated
  response object. Read the detectability survey from `results`.

Direct calculations report `energy_grid` with the spacing, energy endpoints
in eV and point count. The default is 2000 linearly spaced points from
1 to 100 eV. Detectability also reports `trace_ppm` (100 by default for
each trace), incident counts, temperature and the signal threshold.

Workflow tools operate on a dataset directory or a manifest path:

- `extract_resonance_manifest(dataset_path)` reads the manifest and returns
  parsed metadata.
- `validate_resonance_dataset(dataset_path, details=False)` loads the data and runs the configured fit without writing results.
- `process_resonance_dataset(dataset_path, output_dir=None, max_pixels=None,
  dry_run=False, crop_to_max_pixels=False, details=False)` runs the analysis and writes compact result artifacts.
  The `max_pixels` limit applies to maps and to regions pooled into a
  single spectrum, including the full detector if no region is specified.
  Set `detect_pixels` to a Boolean when supplied.
  Oversized selections raise an error. Set
  `crop_to_max_pixels=True` to keep a rectangle starting at the region origin.
  The result records the original and cropped shapes.

Transmission predictions report `temperature_k` and instrument provenance.
Detection requires a peak SNR strictly above `snr_threshold`.

For a failed map pixel, `fit_failures` lists the zero-based detector row and
column, a short summary and the full reason for each start. The NPZ stores
these messages in `fit_errors` and `fit_error_details`. Bin numbers in
messages start at one.

Validation returns `inputs_used` and execution returns `results.inputs_used`.
Both include `initial_densities` with
each component's starting density in atoms/barn and whether it is fixed.
A missing starting density uses 0.001 atoms/barn. For a dry run, read
`validation.inputs_used`. The fields `uncertainty_key` and `mask_key` identify
arrays used from the archive. Explicit keys, including `edges_key`, must
exist. A text table uses `uncertainty_column` (zero-based, default 2).

Choose one of `data.mask_key`, `data.dead_pixels`, `data.pixel_mask` or
`fit.dead_pixels`. An explicit null inline mask disables the archive mask.
Omit all four to use the archive mask automatically. Use Boolean values
for pixel masks and excluded bins. In JSON, write `false` and `true`
without quotes. Array indices in validation errors start at zero.

A charge in `data` overrides the archive for that arm alone.
To override both, supply `fit.proton_charges` as two positive finite numbers
in a list, sample first and open beam second. Check
`proton_charge_sample_source` and `proton_charge_ob_source` in
`inputs_used` for the source of each charge. An explicit exposure ratio
takes precedence over the charges.

A supplied uncertainty
array takes precedence over a scalar. When the scalar is used,
`uncertainty_per_pixel_per_bin` gives that input standard error. For a weighted
single spectrum, `pixels_averaged` and `spectrum_uncertainty` give the contributing
pixel count and effective standard error in each bin. Four valid pixels with
individual errors of 0.02 give a standard error of 0.01 for their mean.

The loader returns the source format in `inputs_used.data_kind` and
`validation.data_kind`. Use `transmission_text` for a text spectrum, with
energy, transmission and an optional standard error column. A text spectrum
without a declared kind uses that format. Counts use Poisson statistics.
Remove `uncertainty` and `unweighted` from counts inputs and calibration.
Data fields that do not apply to the selected source raise an error.

Dry runs execute the fit without writing artifacts. Compare `validation` in a
dry run with `results` after writing. Both include the energy range, bin count
and any crop. `inputs_used` records the detector selection, mask and detection
counts, exposure source, weighting choice and map spectrum retention.
Use a Boolean for `keep_map_spectra`. Only count maps store expected spectra.
For each NeXus arm, `*_tof_unit` gives the unit read, `*_offset_us` the
subtracted offset and `*_tof_unit_override` the requested unit, if any.
The map archive stores `pixel_exclusions` in original bin, row, column order.
The summary gives the full detector shape, number excluded and SHA-256
of those Boolean bytes in C order. Common exclusions remain in `spectrum`.
`provenance` records the axis, geometry, exposure and calibration.
`provenance.settings` includes the response, solver settings, background
and integration policy. Its `spectrum` section gives temperature, normalization,
energy limits, excluded bins and group densities with their bounds.
The resolved output directory is `validation.output_dir` for a dry run
and `output_dir` for a completed run.

For completed runs, `validation_warnings` is an alias for `warnings` in both
the response and saved summary. If writing the summary fails, the tool
returns `success: false`, `dataset_path`, the warnings and an error naming
the working folder that holds the archive.

## Dataset Manifests

The workflow tools look for one of these files in the dataset directory:

- `manifest_intermediate.md`
- `smcp_manifest.md`
- `nereids_manifest.md`
- `nereids_mcp.json`
- `analysis.json`

Markdown manifests must contain JSON-compatible frontmatter between `---`
delimiters. Pure JSON manifests must contain the frontmatter object directly.
The workflow configuration may be placed under `analysis`, `workflow`, or
`processing`; otherwise the root object is treated as the workflow.

Set `fit.temperature_k` to the free-gas effective temperature in kelvin for all fits and maps. With `fit.fit_temperature` enabled, the value is the starting temperature.

Minimal single-spectrum manifest:

```markdown
---
{
  "name": "u238-spectrum-demo",
  "tool": "nereids",
  "physics": "neutron-resonance",
  "analysis": {
    "mode": "single_spectrum",
    "data": {
      "kind": "transmission_npz",
      "path": "spectrum.npz",
      "delay_us": 0.0
    },
    "isotopes": [
      {
        "isotope": "U-238",
        "initial_density": 0.001,
        "library": "endf8.1"
      }
    ],
    "fit": {"temperature_k": 293.6},
    "resolution": {
      "kind": "gaussian",
      "flight_path_m": 25.0,
      "delta_t_us": 0.5,
      "delta_l_m": 0.005
    },
    "output": {
      "directory": "output"
    }
  }
}
---
```

Single-spectrum and map results include `results.provenance.endf_library` in the response and the saved JSON summary. Library-loaded isotopes carry their source. For local or hand-built evaluations, set `analysis.endf_library` to the known source. The field is `null` when no source is known.

Fits, maps and calibrations require an instrument response. To choose no broadening explicitly, use this manifest setting.

```json
"resolution": {"kind": "none"}
```

For real instrument data, use Gaussian resolution parameters or a tabulated
resolution file. Synthetic data often does not need an instrument resolution
file; real experiments normally do.

## Supported Workflow Inputs

Counts fits report `flux_weighting`, `uniform_fallback_bins` and a nullable `max_grid_shift`. Transmission fits report
`undetermined` parameter roles and `dropped_infinite_sigma`. Map archives store per-pixel diagnostics
under the corresponding `_map` names and encode each list in `undetermined_map` as JSON.
With `fit.keep_map_spectra` enabled, counts archives include `expected_open` and `expected_sample` in frame order.

An NPZ with declared or recognized paired counts uses the counts likelihood,
even if it also contains
transmission arrays. For nonstandard names, set `sample_key` and
`open_beam_key` to distinct count arrays. A missing arm, a conflicting
`kind` or transmission options on paired data stop validation and execution.
Two other nonnegative integer arrays shaped like the transmission trigger
a warning about possible paired counts. Transmission values that are all
nonnegative integers and reach 10 also trigger a warning. These checks
leave the selected estimator unchanged.
Text spectra contain supplied transmissions. The two NeXus paths select a
count pair.

Both validation and results identify the estimator input as `input_kind`.
A count spectrum export retains both summed arms, measured edges, exposure
and its source for every bin in acquisition order. True in `fit_excluded`
marks a bin omitted from this fit. Reopening uses the full measurements.
Supply the geometry and choose the range and exclusions for the new fit.
The displayed ratio is missing where open counts are zero. A map export contains estimates
and provenance. Keep the original cube for refitting.

Counts manifests accept `open_beam_background_shape` and `sample_background_shape` in
`fit`, with one background count per measured bin per pixel. Summing a region multiplies each template by the number of live pixels in that region. Set `open_beam_background_scale`
and `sample_background_scale` to fixed multipliers or `[initial, lower, upper]` triples.

`single_spectrum` fits one spectrum. It supports:

- `counts_npz` or `counts`: a `.npz` file with `sample_counts`,
  `open_beam_counts`, and measured `tof_edges_us` by default. Arrays may be 1D spectra
  or 3D cubes; 3D cubes are summed over pixels before fitting one spectrum.
- Use `transmission_npz` for a NumPy archive and `transmission_text` for a
  text table. The older spelling `transmission_npz` for a text table also
  works with a warning. Choose distinct, zero-based integer columns.
  The aliases `transmission` and `spectrum` accept either format.
  Supply an energy grid, transmission and uncertainty or explicit unweighted fitting.

`density_map` and `spatial_map` fit every pixel in a 3D cube. They support:

- `transmission_npz` or `transmission`: a `.npz` file with 3D
  `transmission` and 3D `uncertainty` arrays or explicit unweighted fitting.
- `transmission_tiff` or `tiff`: a multi-frame TIFF transmission stack plus
  an `energy_grid` in frame order. Set `start_ev` to the first frame’s energy,
  `stop_ev` to the last frame’s lower energy, and `n_points` to the frame count.
  Times and any measured time-bin edges must increase along the stack.
- `counts_npz` or `counts`: a `.npz` file with 3D `sample_counts` and
  `open_beam_counts` arrays and their measured `tof_edges_us`.
- `nexus_histogram` or `nexus`: sample and open-beam NeXus histogram files,
  configured with `sample_path` and `open_beam_path`. For missing time
  units, set `sample_tof_unit` or `open_beam_tof_unit` in `data` to
  `ns`, `us`, `ms` or `s` for each affected file. A supplied unit must agree
  with the unit in that file when present. The two files can use different units.

Supply transmission uncertainties or choose `"unweighted": true` in `data` for errors scaled by residual variance. Supply `delay_us` and `flight_path_m` for measured times or resolution unless a calibration provides them. NPZ masks `dead_pixels` and `detected_dead_pixels` combine with detection on raw count cubes. True excludes the pixel. Set `data.detect_pixels=false` to disable automatic detection. Summaries include `detected_count` and `exposure_source` (`explicit` or `charges`). For counts, supply `proton_charge_sample` and `proton_charge_ob` or an explicit `pc_ratio` in `data` or the NPZ file. The ratio takes precedence. Use `pc_ratio=1` for equal exposures. When used, both charges must be positive and finite.

NPZ file extensions are case insensitive. Use an inline mask or a mask array in the archive. Separate mask files (`mask_path`) are unsupported. Use distinct map labels after punctuation and spaces are replaced by underscores.

For NeXus pairs, both file masks always apply. An inline mask can exclude additional pixels. A null mask adds none. Turning off detection leaves the file masks active.

Use separate keys or files for the two count measurements. Explicit ratios
in the archive, `data.pc_ratio` and `fit.c` must agree. A ratio takes priority
over proton charges. An archive energy array takes priority over a generated
grid. Use a specific energy key to select another array.

Paired arrays must have matching shapes. A transmission spectrum has one energy or time coordinate per plane. Raw counts require one more detector time-bin edge than planes. NeXus histograms retain their acquisition order. The sample and open-beam edges must agree.

The `calibrate_counts` and `calibrate_transmission` tools require the free-gas effective temperature `temperature_k` in kelvin in `config` and `density` or `initial_density` on each reference component. Calibration holds these values fixed. A resolution object or `family="fixed"` holds the kernel. Choose a parametric family for free widths. Explicit instrument triples hold companion scalar settings constant. Each tool returns a `calibration` record and `fit_statistics` containing the fit quality. Set `fit.calibration` to the calibration record or to its JSON filename relative to the manifest. Both sample fitting paths accept a calibration from either reference path. Without a calibration, provide the instrument geometry. NeXus files can supply the nominal flight path in their metadata.

Example NeXus density-map manifest:

```markdown
---
{
  "name": "venus-nexus-density-map",
  "tool": "nereids",
  "analysis": {
    "mode": "density_map",
    "data": {
      "kind": "nexus",
      "sample_path": "sample.nxs",
      "open_beam_path": "open_beam.nxs",
      "pc_ratio": 1.0,
      "flight_path_m": 25.0,
      "delay_us": 0.0
    },
    "isotopes": [
      {"isotope": "U-238", "initial_density": 0.001}
    ],
    "fit": {
      "temperature_k": 293.6,
      "max_iter": 100
    },
    "resolution": {
      "kind": "gaussian",
      "flight_path_m": 25.0,
      "delta_t_us": 0.5,
      "delta_l_m": 0.005
    }
  }
}
---
```

## Result Files

Each successful `process_resonance_dataset(...)` call creates a new
`nereids_fit_N` folder in the configured output directory, which defaults to
`<dataset>/output`. This changes the former fixed paths. Nothing is overwritten.
Delete old fit folders yourself when you no longer need them.

Clients should use the absolute paths returned in `fit_dir`, `summary_json`
and `results.output_npz`. In the saved JSON, `results.output_npz` is a filename
relative to that JSON, so you can move the folder as a unit.

For `single_spectrum`, it writes:

- `nereids_spectrum_fit.npz`
- `nereids_mcp_result.json`

For `density_map` or `spatial_map`, it writes:

- `nereids_density_map.npz`
- `nereids_mcp_result.json`

The summary and archive list regional terms fixed across the map separately.
`held_bound_parameters` names those at a limit and `held_default_bound_parameters`
names those at a default limit. Neither list changes the pixel flags.

The summary names estimates held by a default limit in `default_bound_parameters`.
The map archive includes a Boolean `default_bound_<parameter>` plane for each
such name, with spaces replaced by underscores. Its `errors_conditional` plane
marks pixels with at least one usable error conditional on an active user or policy bound.
Means use finite values where `converged_map` is true. Pixels stopped at
round-off retain their fitted values in the archive and do not enter means.
`pixels_with_conditional_errors` counts those pixels.
`error_summary.counts` gives each parameter’s error classes, terms that
caused withholding, and mean contributors without a usable error.
`error_summary.lines` gives the same text as the map report.

Use `statistic_map` for the raw per-pixel chi-square (transmission) or Poisson deviance (counts).
Divide by `degrees_of_freedom_map` where it is positive to obtain the reduced statistic.

The JSON summary is strict JSON: non-finite fit values are represented as
`null`, not `NaN` or `Infinity`.

For validation and dry runs, set `details=true` to include long numeric arrays.
By default, `omitted_arrays` lists the paths and lengths of numeric arrays with
more than 128 entries in `inputs_used` and `provenance`. Their values appear as
`null` in the compact reply. Execution keeps the complete arrays.

The workflow writes both files in a hidden working folder before publishing
them together. If a write fails, the error names any remaining folder.
A failed summary write leaves the archive there. An interrupted archive
write can leave a partial file. If publication fails, check the working
folder and the newest `nereids_fit_N` folder for the completed fit.
Leave hidden `.nereids-*` folders alone while a fit is running.
