# Architecture

NEREIDS is organized as a Rust workspace with seven library crates, a GUI
application, Python bindings, and an unpublished test reference crate.

## Crate Dependency Graph

| Public library | Direct workspace dependencies |
|---|---|
| `endf-mat` | None |
| `nereids-core` | `endf-mat` |
| `nereids-endf` | `nereids-core` |
| `nereids-physics` | `nereids-core`, `nereids-endf` |
| `nereids-io` | `endf-mat`, `nereids-core`, `nereids-endf` |
| `nereids-counts`, `nereids-transmission` | `nereids-core`, `nereids-endf`, `nereids-physics` |

The Python binding and GUI use all seven libraries. The MCP server uses the Python binding.

## Crate Overview

| Crate | Purpose |
|-------|---------|
| [`endf-mat`](api/endf_mat/) | Zero-dependency lookup tables: element symbols, MAT numbers, natural abundances, ZA encoding |
| [`nereids-core`](api/nereids_core/) | Core types (`Isotope`, `Resonance`), physical constants, element data, error types |
| [`nereids-endf`](api/nereids_endf/) | File 2 resonance parameters and File 3 cross sections |
| [`nereids-physics`](api/nereids_physics/) | Cross-section calculation (Reich-Moore, SLBW, RML, URR), Doppler broadening, resolution and calibration |
| [`nereids-io`](api/nereids_io/) | ENDF retrieval and caching, TIFF stack and NeXus/HDF5 loading, TOF-to-energy conversion, normalization, export |
| `nereids-testref` | SAMMY reference readers and fixtures for tests only |
| [`nereids-transmission`](api/nereids_transmission/) | Weighted transmission fits, calibration, maps and trace detectability |
| [`nereids-counts`](api/nereids_counts/) | Joint Poisson counts fits, calibration and maps |
| `nereids-python` | PyO3 Python bindings (not published to crates.io) |
| `nereids-gui` | egui desktop application (not published to crates.io) |

The parser retains File 3 cross sections by reaction MT. For a Breit-Wigner range with LRX=1, the evaluator includes the resonances below the lowest competitive threshold. At or above that threshold, `CrossSectionPlan` returns `CrossSectionError::UnsupportedRange` with the energy and range index.

## Data Flow

The standard analysis pipeline processes data through these stages:

```text
Raw TOF data (TIFF/NeXus)
    │
    ▼
Normalization (sample / open_beam → transmission)     [nereids-io]
    │
    ▼
Energy conversion (TOF bin edges → energy centers)    [nereids-io]
    │
    ▼
ENDF text retrieval and caching                       [nereids-io]
File 2 parameters and File 3 cross sections           [nereids-endf]
    │
    ▼
Forward model (cross-sections → broadening → T(E))    [nereids-transmission]
    │
    ▼
Fitting (minimize |T_measured - T_model|)              [nereids-transmission]
    │
    ▼
Spatial mapping (fit each live pixel)                 [nereids-transmission]
    │
    ▼
Density maps, chi² maps, convergence maps              [output]
```

## Key Design Decisions

### Exact SAMMY Physics

All physics modules implement the exact formalisms from the SAMMY Fortran code,
with no ad-hoc approximations. Every module references specific SAMMY source
files and equation numbers. See the [Physics Reference](./physics.md) for
details.

### Workspace Architecture

The workspace is structured so that each crate has a single responsibility
and minimal dependencies. `endf-mat` supplies isotope and element data to
`nereids-core`. The counts and transmission fits share the physics library.

See [ADR 0001](https://github.com/ornlneutronimaging/NEREIDS/blob/main/docs/adr/0001-workspace-layout.md)
for the full rationale.

### Spatial Mapping

The GUI fits live pixels on a background thread. The transmission progress callback receives the number of completed pixels and can request cancellation between pixels.

### Python Bindings and MCP

The Python bindings expose a high-level API (`load_endf`, `load_endf_file`,
`forward_model`, `fit_transmission`, `map_transmission`). Raw detector
histograms use `fit_counts` and `map_counts` from `nereids-counts`.
TIFF/NeXus I/O helpers (`load_tiff_stack`,
`load_tiff_folder`, `probe_nexus`, `load_nexus_histogram`,
`load_nexus_events`, `tof_to_energy_centers`) expose the same spectral-axis
conventions as `nereids-io`. NumPy arrays are zero-copy where possible via the
`numpy` crate integration.

The MCP server is a thin Python package layer over these bindings. It exposes
low-level physics tools and manifest-driven workflow tools for local AI-agent
orchestration; it does not add a separate fitting engine.
