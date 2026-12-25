# Introduction

**NEREIDS** (**N**eutron r**E**sonance **RE**solved **I**maging **D**ata Analysis
**S**ystem) is a Rust-based library for neutron resonance imaging at the
[VENUS beamline](https://neutrons.ornl.gov/venus), Spallation Neutron Source (SNS),
Oak Ridge National Laboratory (ORNL).

## What It Does

NEREIDS provides end-to-end analysis for time-of-flight (TOF) neutron resonance
imaging: input hyperspectral TOF data, output spatially resolved isotopic and
elemental composition maps.

The analysis pipeline:

1. **Load** raw TOF imaging data (TIFF stacks, NeXus/HDF5, or pre-normalized transmission)
2. **Normalize** sample and open-beam measurements for display and transmission fits
3. **Configure** isotopes of interest using ENDF nuclear data
4. **Fit** paired whole counts on increasing time-bin edges directly, or fit transmission otherwise
5. **Map** fitted parameters (areal density, free-gas effective temperature) across each pixel

## Interfaces

NEREIDS ships in several interfaces:

| Deliverable | Use case |
|-------------|----------|
| **Rust library** (`nereids-*` crates) | Embed in Rust applications, maximum performance |
| **Python bindings** (`pip install nereids`) | Jupyter notebooks, scripting, integration with NumPy/SciPy |
| **Desktop GUI** (`nereids-gui`) | Interactive analysis with visual feedback |
| **MCP server** (`nereids-mcp`) | Local AI-agent assisted analysis through manifest-driven workflows |

![NEREIDS Home](images/counts-home-light-1440.png)

## Relationship to SAMMY

NEREIDS supports these resonance formalisms also used by SAMMY
(ORNL/TM-9179/R8).

- Reich-Moore R-matrix (LRF=3)
- Breit-Wigner, single- and multi-level (LRF=1/2)
- R-Matrix Limited (LRF=7)
- Unresolved resonance region (LRU=2, LRF=1/2)

The [physics library](./physics.md) also models free-gas Doppler broadening
and instrument resolution.

## Next Steps

- [Install NEREIDS](./installation.md) for your platform
- Try the [Python quickstart](./quickstart-python.md)
- Explore the [GUI walkthrough](./gui-walkthrough.md) for interactive analysis
