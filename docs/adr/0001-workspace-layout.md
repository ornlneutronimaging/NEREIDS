# ADR 0001: Rust Workspace and Crate Layout

## Status

Accepted

## Context

NEREIDS is a Rust-based neutron resonance imaging library for the VENUS beamline
at SNS, ORNL. It replaces the previous approach of wrapping the legacy Fortran
SAMMY code via PLEIADES (Python/LANL). We need an architecture that:

- Separates concerns cleanly (physics, I/O, fitting, orchestration)
- Allows independent testing and validation of each physics module
- Supports three delivery targets: Rust library, PyO3 Python bindings, egui GUI
- Is maintainable by AI agents with clear module boundaries and documentation

A previous attempt (Codex) failed due to lack of structure, ad-hoc approximations,
temp file litter, and monolithic commits.

## Decision

We use a Cargo workspace with seven public library crates, a private reference crate for tests,
a Python binding crate, and a GUI application crate.

```
endf-mat           ENDF MAT numbers, element symbols and natural isotopic abundances
nereids-core       Core types, physical constants, error types, traits
nereids-endf       ENDF File 2 resonance parameters and File 3 cross sections
nereids-physics    Cross sections, broadening, instrument resolution and calibration
nereids-io         ENDF retrieval and caching, TIFF/NeXus data loading, VENUS normalization
nereids-transmission    Transmission fitting, calibration and mapping
nereids-counts          Joint sample and open-beam counts fitting, calibration and mapping
nereids-testref    SAMMY readers and resonance fixtures for tests only
nereids-python     PyO3 thin wrapper (bindings/python)
nereids-gui        egui desktop application (apps/gui)
```

`nereids-core` depends on `endf-mat`. The parser depends on core, and both
physics and I/O use the parser. The two fitting crates share physics and
expose independent APIs to the Python bindings and GUI.

## Physics Reference

All physics implementations reference SAMMY (ORNL/TM-9179) with:
- Exact formalism (no approximations)
- In-code comments citing SAMMY manual sections and source files
- Validation against SAMMY's own test cases at each phase

## Consequences

- Each crate can be built and tested independently
- Physics validation is traceable to SAMMY reference
- Python users get a thin, performant wrapper via PyO3
- GUI can be developed independently of the core library
- Worklog directory (gitignored) prevents temp file pollution
- Atomic commits at each phase enable early detection of issues

Normalized spectra and raw counts use separate fitting crates. Both accept
the same instrument calibration. The SAMMY reference is ORNL/TM-9179/R8.
