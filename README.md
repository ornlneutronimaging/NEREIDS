# NEREIDS

**N**eutron r**E**sonance **RE**solved **I**maging **D**ata Analysis **S**ystem

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.18972185.svg)](https://doi.org/10.5281/zenodo.18972185)
[![CI](https://github.com/ornlneutronimaging/NEREIDS/actions/workflows/ci.yml/badge.svg)](https://github.com/ornlneutronimaging/NEREIDS/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/nereids)](https://pypi.org/project/nereids/)
[![crates.io](https://img.shields.io/crates/v/nereids-core)](https://crates.io/crates/nereids-core)
[![License](https://img.shields.io/badge/license-MIT-blue)](https://github.com/ornlneutronimaging/NEREIDS/blob/main/LICENSE)
[![Docs](https://img.shields.io/badge/docs-guide-blue)](https://ornlneutronimaging.github.io/NEREIDS/)
[![API](https://img.shields.io/badge/docs-rustdoc-orange)](https://ornlneutronimaging.github.io/NEREIDS/api/nereids_transmission/)

NEREIDS is a Rust-based library for neutron resonance imaging at the
[VENUS beamline](https://neutrons.ornl.gov/venus), Spallation Neutron Source
(SNS), Oak Ridge National Laboratory. It provides end-to-end analysis for
time-of-flight neutron transmission imaging: input hyperspectral TOF data,
output spatially resolved isotopic composition maps.

## Features

- **R-matrix cross-sections** -- Reich-Moore, Breit-Wigner (single- and
  multi-level), R-Matrix Limited (LRF=7), Coulomb channels
- **Unresolved Resonance Region** -- infinitely dilute cross sections
  with χ² width fluctuations
- **Doppler broadening** -- Free Gas Model (crystal-lattice model planned, not yet implemented)
- **Instrument calibration** -- fit time origin, flight path and pulse shape
  together using Gaussian, tabulated or moderator pulse models
- **ENDF nuclear data** -- automatic retrieval and caching (ENDF/B-VIII.0
  and VIII.1 from NNDC with IAEA fallback; JEFF-3.3, JENDL-5, TENDL-2023,
  and CENDL-3.2 from IAEA)
- **Spectrum fitting** -- weighted least squares for transmission or a joint
  Poisson fit to sample and open-beam counts
- **Spatial mapping** -- parallel per-pixel fitting for 2D isotopic density maps
- **Detectability analysis** -- energy-window optimization for trace
  element sensitivity
- **Python bindings** -- full API via PyO3, pip-installable
- **Desktop GUI** -- guided setup, spectrum fitting and interactive map inspection

## Installation

### Python (recommended)

```bash
pip install nereids
```

Requires Python 3.10 or later and NumPy. Check the release files for
wheel availability on Linux (x86_64), macOS (arm64) and Windows (x86_64).

### Rust

Use `nereids-analysis` for datasets, fits, calibrations and maps on both paths.

```sh
cargo add nereids-analysis@0.4.0
```

### GUI application

**macOS (Homebrew):**

```bash
brew tap ornlneutronimaging/nereids
brew install --cask nereids
```

**macOS/Linux (pip):**

```bash
pip install nereids-gui
nereids-gui
```

### MCP server for AI agents

NEREIDS can run as a local [Model Context Protocol](https://modelcontextprotocol.io/)
server so AI agents can inspect neutron-resonance data, fit spectra, and run
spatial density-map workflows through the Python bindings.

```bash
pip install --only-binary :all: "nereids[mcp]"  # Avoid compiling caio on RHEL 8
nereids-mcp
```

Example MCP client configuration:

```json
{
  "mcpServers": {
    "nereids": {
      "command": "nereids-mcp"
    }
  }
}
```

The server exposes low-level physics tools (`load_endf`,
`compute_cross_sections`, `compute_transmission`, `detect_isotopes`, `sample_temperature`) and
workflow tools for agent-driven processing:

- `extract_resonance_manifest(dataset_path)` reads an sMCP-style manifest.
- `validate_resonance_dataset(dataset_path)` checks data, isotope, and
  resolution configuration.
- `process_resonance_dataset(dataset_path)` runs a `single_spectrum` or
  `density_map` workflow and writes compact `.npz` result artifacts.

Datasets can include `manifest_intermediate.md`, `smcp_manifest.md`,
`nereids_manifest.md`, `nereids_mcp.json`, or `analysis.json`. Markdown
manifests use frontmatter between `---` delimiters; JSON frontmatter is
supported without extra YAML dependencies.

See the [MCP server guide](https://github.com/ornlneutronimaging/NEREIDS/blob/main/docs/guide/src/mcp-server.md) for supported data
kinds, manifest fields, NeXus histogram handling, and output artifacts.

Minimal spectrum manifest:

```markdown
---
{
  "name": "venus-hf-spectrum",
  "tool": "nereids",
  "physics": "neutron-resonance",
  "analysis": {
    "mode": "single_spectrum",
    "data": {
      "kind": "counts_npz",
      "path": "aggregated_hf_120min.npz",
      "pc_ratio": 5.98,
      "delay_us": 0.0
    },
    "isotopes": [
      {"isotope": "Hf-177", "endf_file": "Hf-177.endf", "initial_density": 1e-5}
    ],
    "fit": {"temperature_k": 293.6, "max_iter": 100},
    "resolution": {
      "kind": "gaussian",
      "flight_path_m": 25.0,
      "delta_t_us": 0.5,
      "delta_l_m": 0.005
    },
    "output": {"directory": "output"}
  }
}
---
```

### From source

```bash
git clone https://github.com/ornlneutronimaging/NEREIDS.git
cd NEREIDS
cargo build --workspace --release
cargo test --workspace --exclude nereids-python
```

Python bindings require [maturin](https://www.maturin.rs/):

```bash
pip install maturin
maturin develop --release -m bindings/python/Cargo.toml
```

## Quick Start (Python)

Use the free-gas effective temperature in kelvin for Doppler broadening.
For a solid, a thermometer reading can differ from this value.

```python
import numpy as np
import nereids

# Load ENDF resonance data
u238 = nereids.load_endf(92, 238)
fe56 = nereids.load_endf(26, 56)

# Energy grid (1-200 eV covers the strong U-238 resonances)
energies = np.linspace(1.0, 200.0, 5000)

# Forward model: transmission through a mixed sample
transmission = nereids.forward_model(
    energies,
    isotopes=[(u238, 0.005), (fe56, 0.01)],  # (data, areal density in at/barn)
    temperature_k=293.6,
    resolution="none",
)

# Spatial mapping with typed API
trans_3d = transmission[:, None, None] * np.ones((1, 4, 4))  # (n_e, ny, nx)
sigma_3d = np.full_like(trans_3d, 0.01)
times_us = [nereids.energy_to_tof(e, 25.) for e in energies]
from nereids import analysis as a

data = a.Dataset.transmission(trans_3d, sigma_3d, times_us=times_us, t0_us=0., flight_path_m=25.)
materials = [(u238, 0.004), (fe56, 0.008)]
settings = a.defaults.fit(data, materials)
settings.instrument = "None"
settings.spectrum.temperature = a.Param.fixed(293.6)
result = a.map(data, a.Selection.region([]), materials, settings)
print(result.status_counts.as_dict())
for name in ("density of U-238", "density of Fe-56"):
    print(name, result.estimates[name].value)
```

All 16 pixels should give 0.005 atoms/barn for U-238 and 0.01 for Fe-56.

See the [examples/notebooks/](https://github.com/ornlneutronimaging/NEREIDS/tree/main/examples/notebooks/) directory for 19 tutorial
notebooks covering foundations, building blocks, workflows, and applications.

## Architecture

The GUI and Python bindings use `nereids-analysis` for both fitting paths.
The MCP server calls the Python bindings. Transmission and counts share
cross sections, Doppler broadening and instrument response.

| Crate | Description |
|-------|-------------|
| `endf-mat` | ENDF MAT number lookup, element symbols, natural isotopic abundances |
| `nereids-core` | Core types, physical constants, traits |
| `nereids-endf` | ENDF File 2 resonance parameters and File 3 cross sections |
| `nereids-physics` | Cross-section calculation, broadening, resolution and calibration |
| `nereids-testref` | SAMMY readers and fixtures for tests only |
| `nereids-io` | ENDF retrieval and caching, TIFF/NeXus data I/O, VENUS normalization |
| `nereids-transmission` | Weighted transmission fits, spatial maps, reference calibration and trace detectability |
| `nereids-counts` | Paired counts fits, spatial maps and reference calibration |
| `nereids-analysis` | Dataset selection, settings, fits, calibrations, maps and reports for both paths |
| `nereids-python` | PyO3 Python bindings for Jupyter |
| `nereids-gui` | egui desktop application |

## Documentation

- **[User Guide](https://ornlneutronimaging.github.io/NEREIDS/)** -- Installation, quickstart, architecture
- **[API Reference](https://ornlneutronimaging.github.io/NEREIDS/api/nereids_transmission/)** -- Rustdoc for all crates
- **[Jupyter Notebooks](https://github.com/ornlneutronimaging/NEREIDS/tree/main/examples/notebooks/)** -- 19 tutorials organized by complexity

## Troubleshooting

### Log files

The NEREIDS desktop GUI (`nereids-gui`) writes daily-rotated log files
to a platform-specific data directory, retaining the last 7 days. Each
day's file is named `nereids-gui.YYYY-MM-DD.log` (UTC date):

| Platform | Log directory |
|----------|---------------|
| macOS    | `~/Library/Application Support/NEREIDS/logs/` |
| Linux    | `~/.local/share/NEREIDS/logs/` (honours `$XDG_DATA_HOME`) |
| Windows  | `%APPDATA%\NEREIDS\logs\` |

From the running app, use **Help → Open log folder** (reveals today's
log file in your platform's file manager) or **Help → Copy log path**
to copy the full path to the clipboard.

The default log level is `info`. Override with the `NEREIDS_LOG`
environment variable (or the standard `RUST_LOG`), e.g.:

```bash
NEREIDS_LOG=debug nereids-gui
NEREIDS_LOG="nereids_gui=trace,info" nereids-gui
```

`NEREIDS_LOG` takes precedence over `RUST_LOG`. Panics are captured to
the log file with a backtrace before the process exits — please attach
the relevant log file when reporting bugs.

## Citation

If you use NEREIDS in your research, please cite:

```bibtex
@software{nereids2026,
  author    = {Zhang, Chen and Bilheux, Jean-Christophe and Tang, Shiming and Bilheux, Hassina},
  title     = {{NEREIDS}: Neutron Resonance Resolved Imaging Data Analysis System},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.18972185},
  url       = {https://doi.org/10.5281/zenodo.18972185}
}
```

## Contributing

See [CONTRIBUTING.md](https://github.com/ornlneutronimaging/NEREIDS/blob/main/CONTRIBUTING.md) for development setup, coding standards,
and the PR process.

## License

MIT. See [LICENSE](https://github.com/ornlneutronimaging/NEREIDS/blob/main/LICENSE) for details.

Copyright (c) 2025-2026, UT-Battelle, LLC (Oak Ridge National Laboratory).
