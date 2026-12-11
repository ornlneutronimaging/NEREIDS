# Architecture

NEREIDS is organized as a Rust workspace with seven library crates, a GUI
application, and Python bindings.

## Crate Dependency Graph

```text
                    endf-mat (standalone lookup tables)
                        |
                   nereids-core (types, constants)
                   /    |    \
          nereids-endf  |  nereids-io
            (ENDF)      |    (TIFF, NeXus)
               \        |
           nereids-physics
            (cross-sections)
                 \
              nereids-fitting
               (LM, Poisson)
                      |
              nereids-pipeline ── nereids-io
              (orchestration)
                /         \
       nereids-python    nereids-gui
        (PyO3 bindings)  (egui desktop)
```

## Crate Overview

| Crate | Purpose |
|-------|---------|
| [`endf-mat`](api/endf_mat/) | Zero-dependency lookup tables: element symbols, MAT numbers, natural abundances, ZA encoding |
| [`nereids-core`](api/nereids_core/) | Core types (`Isotope`, `Resonance`), physical constants, element data, error types |
| [`nereids-endf`](api/nereids_endf/) | File 2 resonance parameters and File 3 cross sections |
| [`nereids-physics`](api/nereids_physics/) | Cross-section calculation (Reich-Moore, SLBW, RML, URR), Doppler/resolution broadening, Beer-Lambert transmission |
| [`nereids-io`](api/nereids_io/) | ENDF retrieval and caching, TIFF stack and NeXus/HDF5 loading, TOF-to-energy conversion, normalization, export |
| `nereids-testref` | SAMMY reference readers and fixtures for tests only |
| [`nereids-fitting`](api/nereids_fitting/) | Levenberg-Marquardt transmission fits and joint-Poisson counts fits |
| [`nereids-pipeline`](api/nereids_pipeline/) | Single-spectrum fitting, per-pixel spatial mapping (rayon), trace detectability |
| `nereids-python` | PyO3 Python bindings (not published to crates.io) |
| `nereids-gui` | egui desktop application (not published to crates.io) |

The parser retains File 3 cross sections by reaction MT. For a Breit-Wigner range with LRX=1, the evaluator includes the resonances below the lowest competitive threshold. At and above that threshold it omits the range. A nonzero `CrossSections::skipped_ranges` marks a partial result at that energy.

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
Forward model (cross-sections → broadening → T(E))    [nereids-physics]
    │
    ▼
Fitting (minimize |T_measured - T_model|)              [nereids-fitting]
    │
    ▼
Spatial mapping (fit each pixel in parallel)           [nereids-pipeline]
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
and minimal dependencies. `nereids-core` is the foundation with zero internal
dependencies. Higher-level crates compose lower-level ones.

See [ADR 0001](https://github.com/ornlneutronimaging/NEREIDS/blob/main/docs/adr/0001-workspace-layout.md)
for the full rationale.

### Parallel Spatial Mapping

Per-pixel fitting uses [rayon](https://docs.rs/rayon) for data parallelism.
The outer pixel loop runs on a dedicated thread pool to avoid deadlocking
with inner parallel operations (cross-section calculation, broadening).

### Python Bindings and MCP

The Python bindings expose a high-level API (`load_endf`, `load_endf_file`,
`forward_model`, `fit_spectrum_typed`, `fit_counts_spectrum_typed`,
`spatial_map_typed`) that maps directly to the Rust pipeline. Typed input
constructors (`from_transmission`, `from_counts`) select the fitting dispatch
for spatial maps. TIFF/NeXus I/O helpers (`load_tiff_stack`,
`load_tiff_folder`, `probe_nexus`, `load_nexus_histogram`,
`load_nexus_events`, `tof_to_energy_centers`) expose the same spectral-axis
conventions as `nereids-io`. NumPy arrays are zero-copy where possible via the
`numpy` crate integration.

The MCP server is a thin Python package layer over these bindings. It exposes
low-level physics tools and manifest-driven workflow tools for local AI-agent
orchestration; it does not add a separate fitting engine.
