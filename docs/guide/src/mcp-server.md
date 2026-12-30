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
pip install --only-binary :all: "nereids[mcp]"  # Avoid compiling caio on RHEL 8
nereids-mcp
```

From a source checkout, build the Python extension first:

```bash
pip install maturin
maturin develop --release -m bindings/python/Cargo.toml
pip install --only-binary :all: "fastmcp>=3.0"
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

The server exposes two groups of tools.

Low-level physics tools operate on an in-memory isotope registry:

- `sample_temperature(effective_k, debye_k, lines)` estimates a Debye
  sample temperature and returns the weak-binding ratios in input order.
  Near the zero-point floor of three eighths of the Debye temperature,
  invert both uncertainty interval endpoints. Flag intervals reaching or
  crossing the floor as lacking a positive lower bound.
- `list_isotopes(z)` lists naturally occurring isotopes.
- `load_endf(isotope, library="jendl5")` loads resonance data such as
  `"U-238"` or `"Fe-56"` into the registry.
- `get_resonance_parameters(isotope)` returns loaded resonance metadata.
- `compute_cross_sections(...)`, `compute_transmission(...)`,
  `forward_model(...)`, and `detect_isotopes(...)` run direct physics
  calculations. For transmission, forward modeling and detectability, pass
  `resolution="none"` for no broadening or provide a Gaussian or tabulated
  response object.

Workflow tools operate on a dataset directory or a manifest path:

- `extract_resonance_manifest(dataset_path)` reads the manifest and returns
  parsed metadata.
- `validate_resonance_dataset(dataset_path)` loads the data and runs the configured fit without writing results.
- `process_resonance_dataset(dataset_path, output_dir=None, max_pixels=None,
  dry_run=False)` runs the analysis and writes compact result artifacts.

## Dataset Manifests

Give the exact path to a JSON (`.json`) or Markdown (`.md`) manifest, or a dataset directory. Relative input and output paths start in the manifest’s directory, even when the manifest is a symbolic link. Only a directory triggers a search. The first file found in this order wins.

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

The isotope’s `library` overrides `analysis.library`. If neither is set,
the workflow uses JENDL-5. The example explicitly selects ENDF/B-VIII.1.

Single-spectrum and map results include `results.provenance.endf_library` in the response and the saved JSON summary. Library-loaded isotopes carry their source. Only hand-built or unknown sources fall back to `analysis.endf_library`. A local file ignores that label and, alone, reports `null`.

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
Both arrays use NaN for excluded bins, leaving gaps in the predicted spectra.

Fits and calibrations give `standard_errors` and `missing_error_reasons`. Map summaries give `limit_counts` by parameter. The archive indexes `standard_errors`, `at_limit` and `error_status` by `parameter_names`, then row and column. Read the status codes with `error_status_labels`.

In `fit_param_stats.temperature_k`, `mean_count` counts the temperatures used. The mean and standard deviation are null when none qualify. See `excluded_at_limit` and `excluded_undetermined` for the two exclusion counts. Fixed and regional temperatures have a single `value`, `source` and `state` with no spread.

Counts manifests accept `open_beam_background_shape` and `sample_background_shape` in
`fit`, with one background count per measured bin per pixel. Summing a region multiplies each template by the number of live pixels in that region. Set `open_beam_background_scale`
and `sample_background_scale` to fixed multipliers or `[initial, lower, upper]` triples.

`single_spectrum` fits one spectrum. It supports:

- `counts_npz` or `counts`: a `.npz` file with `sample_counts`,
  `open_beam_counts`, and measured `tof_edges_us` by default. Arrays may be 1D spectra
  or 3D cubes; 3D cubes are summed over pixels before fitting one spectrum.
- `transmission_npz`, `transmission`, or `spectrum`: a `.npz` or text file
  with `transmission` and either `uncertainty` or explicit unweighted fitting.

`density_map` and `spatial_map` fit every pixel in a 3D cube. They support:

- `transmission_npz` or `transmission`: a `.npz` file with 3D
  `transmission` and 3D `uncertainty` arrays or explicit unweighted fitting.
- `transmission_tiff` or `tiff`: a multi-frame TIFF transmission stack in
  increasing time order (decreasing energy).
- `counts_npz` or `counts`: a `.npz` file with 3D `sample_counts` and
  `open_beam_counts` arrays and their measured `tof_edges_us`.
- `nexus_histogram` or `nexus`: sample and open-beam NeXus histogram files,
  configured with `sample_path` and `open_beam_path`.

Supply transmission uncertainties or choose `"unweighted": true` in `data` for errors scaled by residual standard deviation. Supply `delay_us` and `flight_path_m` for measured times or resolution unless a calibration provides them. Both NeXus file masks combine with any user mask. Supply `data.dead_pixels` as a grid or `data.mask_path` as a NumPy (.npy) file. Use booleans or integers 0 and 1. For NPZ files, each manifest mask replaces its archive counterpart (`dead_pixels` or `detected_dead_pixels`). An all-false mask clears it. True excludes the pixel. Set `data.detect_pixels=false` to disable automatic detection. Summaries include `detected_count` and `exposure_source` (`explicit` or `charges`). For counts, supply `proton_charge_sample` and `proton_charge_ob` or an explicit `pc_ratio` in `data` or the NPZ file. The ratio takes precedence. Use `pc_ratio=1` for equal exposures. When used, both charges must be positive and finite.

For N transmission planes, supply N energies in frame order for point samples
or N+1 increasing detector time edges in `data.bin_edges_us` for bin means.
An `energy_grid` with `start_ev`, `stop_ev` and `n_points` is linear in energy.
Bare `energy_min_ev` and `energy_max_ev` apply only without a measured axis.
An explicit grid or `energies_ev` list can correct an energy column in the same order, with a warning.
For evenly spaced flight times, supply the actual energies or measured edges.

Paired counts need matching shapes and N+1 increasing time edges. NeXus histograms retain their acquisition order. The sample and open-beam edges must agree before a correction. Use `data.bin_edges_us` to correct them. A different `fit.bin_edges_us` leaves the measured edges in use and gives a warning.

`calibrate_counts` and `calibrate_transmission` hold `config.temperature_k` (free-gas effective temperature in kelvin) and each reference `density` or `initial_density` fixed. Gaussian timing (µs) and path (m) widths use W = √2 σ in exp(−x²/W²). With scalar inputs, calibration fits geometry and the timing width. To hold the widths fixed, bound the time origin alone, e.g. `"t0_us": [0, -0.2, 0.2]` in `config`. A measured table stays fixed by default.

Supply a finite reference density for each isotope or group. A component can be zero. The total density must be positive. If both `nominal_time` and `t0_us` are supplied, their starting values must agree. Both tools return `calibration` and `fit_statistics`. Set `fit.calibration` to the record or its JSON filename relative to the manifest for either sample fit. A calibration file must contain a JSON object. An inline `null` leaves the calibration unset. For measured times, the calibration replaces the nominal flight path and time origin (`data.delay_us`) with its fitted values.

Use `data.flight_path_m` or a scalar `fit.flight_path_m` to correct the nominal length in NPZ or NeXus files. Validation and processing warn with the file and chosen lengths. Otherwise the files must agree, including both NeXus arms. Repeated lengths agree when they differ by less than one part per million (25 µm at 25 m). Time origins, switches and integer settings must match exactly. The length rule includes the starting length of a free parameter. An enabled response can repeat the correction. On its own its length must match the files. A disabled response contributes no length. With a calibration, put any correction in `data`.

Use booleans (`true` or `false`) for switches. Quoted strings such as `"false"` are errors. Give each JSON or YAML key once. Set `fit.normalization` directly or use the individual baseline controls (`baseline`, `fit_b0`, `b0_init`, `b0_bounds` and their counterparts for b1 and b2). Combining the two forms is an error. With measured counts, time edges define the fit bins. Any centres in `fit.energies_ev` are checked against those bins but do not set the fit axis.

Check `Not used` warnings for misspelled or misplaced manifest settings, including entries such as `isotopes[0].densty`. Direct tool arguments reject unknown fields. Put density on the group and fractions on its members. Give each setting once. Repeated sections or values must agree, including `data.delay_us` and the start of `fit.t0_us`, component lists, densities, exposure, detection, weighting and bin edges. Choose a synthetic resonance or an evaluation file. A grid file and an archive energy column must agree. To correct file metadata, give the value in the manifest. Check the warnings for overrides, including masks and a `pc_ratio` that differs from the ratio of the charges.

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
and `results.output_npz`. The saved JSON keeps only filenames for the manifest,
input data and output archive. If the run used a directory or read the sample
and beam separately without a data file, the saved `data_path` is `null`.
Only the archive is relative to that JSON, so you can move the result folder as a unit.

For `single_spectrum`, it writes:

- `nereids_spectrum_fit.npz`
- `nereids_mcp_result.json`

For `density_map` or `spatial_map`, it writes:

- `nereids_density_map.npz`
- `nereids_mcp_result.json`

The NPZ array `energies_ev` follows acquisition order. A single spectrum
uses the fitted time origin and flight path. A map uses the shared starting
scale from the calibration or measurement. Fitted geometry can vary by pixel.
Excluded bins have NaN energy in single spectra, counts maps and transmission
maps. In transmission maps, a bin used by any selected
pixel keeps its energy. The JSON field `results.energy_range_ev` spans
retained bins. In single-spectrum exports, excluded observations also have
NaN `transmission` and infinite `uncertainty`.

For a single spectrum, validation and dry runs include `termination` and any `region_warning`. For maps, validation, dry runs and processing count each pixel in the crop once in `status_counts` as fitted, masked, unvisited or by failure cause. Missing counts are zero. The total number of failures is `n_failed`. Check warnings even on success. Read `first_failure.message` and its zero-based row and column in `detector` and `archive`. The archive keeps individual messages in `fit_errors`.

For density and uncertainty array names, each run of characters other than ASCII letters, digits and underscores becomes one underscore. Leading and trailing underscores disappear. An empty result becomes `isotope`. Choose labels that remain distinct.

Use `statistic_map` for the raw per-pixel chi-square (transmission) or Poisson deviance (counts).
Divide by `degrees_of_freedom_map` where it is positive to obtain the reduced statistic.

The JSON summary is strict JSON: non-finite fit values are represented as
`null`, not `NaN` or `Infinity`.

The workflow writes both files in a hidden working folder before publishing
them together. If a write fails, the error names any remaining folder.
A failed summary write leaves the archive there. An interrupted archive
write can leave a partial file. If publication fails, check the working
folder and the newest `nereids_fit_N` folder for the completed fit.
Leave hidden `.nereids-*` folders alone while a fit is running.
