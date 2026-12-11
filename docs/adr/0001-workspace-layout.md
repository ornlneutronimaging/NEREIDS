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

We adopt a Cargo workspace with six library crates, a private reference crate for tests,
a Python binding crate, and a GUI application crate.

```
nereids-core       Core types, physical constants, error types, traits
nereids-endf       ENDF File 2 resonance parameters and File 3 cross sections
nereids-physics    Cross-section (Reich-Moore), broadening, transmission model
nereids-io         ENDF retrieval and caching, TIFF/NeXus data loading, VENUS normalization
nereids-fitting    Optimization (LM least-squares, Poisson/KL)
nereids-pipeline   End-to-end orchestration, spatial mapping, sparsity handling
nereids-testref    SAMMY readers and resonance fixtures for tests only
nereids-python     PyO3 thin wrapper (bindings/python)
nereids-gui        egui desktop application (apps/gui)
```

Dependency flow is strictly acyclic: core ← endf ← physics, endf ← io,
physics ← fitting, all ← pipeline ← bindings/apps.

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

## Addendum (2026-06)

The decision above stands; two details have evolved since it was written:

- A seventh core library crate, `endf-mat` (ENDF MAT-number lookup, element
  symbols, and natural isotopic abundances), was created as a standalone,
  zero-dependency crate — consolidating `nereids-core::elements` and
  `nereids-endf`'s MAT-number table, with newly added natural-abundance
  data.
- The fitting stack listed under `nereids-fitting` has evolved: the
  standalone L-BFGS-B solver path (internal to `poisson.rs`) was deleted
  (an L-BFGS-history fallback remains inside the transmission-domain
  Poisson/KL optimizer); the current engines are Levenberg-Marquardt, the
  Poisson/KL optimizer, and a counts-domain joint-Poisson (conditional
  binomial deviance) solver.

The SAMMY reference document is ORNL/TM-9179/R8.
