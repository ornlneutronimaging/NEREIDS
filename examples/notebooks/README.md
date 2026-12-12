# NEREIDS Jupyter Notebooks

Tutorials organized into four tiers of increasing complexity.
Work through them in order, or jump to whichever tier matches your
experience level.

## Prerequisites

```bash
pixi run build
pixi run jupyter lab examples/notebooks
```

Run the notebooks inside the checkout so relative paths to bundled data resolve.
The ENDF loading, element utilities and unresolved resonance examples request
uncached evaluations. If a download fails to connect, they use bundled data or
skip the affected plots. No other notebook needs network access.

## Server commands

Run these checks from the repository root before release. They run outside CI.
Use the Python environment with the matching NEREIDS build, NumPy 2 or later,
Matplotlib, nbclient, nbformat, ipykernel and markdown-it-py.

```bash
python scripts/run_notebooks.py
pixi run doc-build
python scripts/run_notebooks.py --check-links
```

The runner starts a fresh headless kernel per notebook and stops on the first
failure or after ten minutes per notebook. Use `--write` to refresh the stored
outputs and figures, then inspect the diff before committing.

## Tier 1: Foundations

Core physics validation -- understand what NEREIDS computes and verify
it against analytical formulas and SAMMY reference values.

| # | Notebook | Description |
|---|----------|-------------|
| 1 | [Cross-Sections](foundations/01_cross_sections.ipynb) | Compute resonance cross-sections from known parameters, validate against SAMMY |
| 2 | [SLBW Validation](foundations/02_slbw_validation.ipynb) | Compare Single-Level Breit-Wigner and Reich-Moore formalisms |
| 3 | [Doppler Broadening](foundations/03_doppler_broadening.ipynb) | Validate Free Gas Model Doppler broadening across temperatures |
| 4 | [Resolution Broadening](foundations/04_resolution_broadening.ipynb) | Explore timing width and flight path effects on resolution |
| 5 | [URR Cross-Sections](foundations/05_urr_cross_sections.ipynb) | Unresolved Resonance Region via Hauser-Feshbach |
| 6 | [Transmission Model](foundations/06_transmission_model.ipynb) | Full forward model: cross-sections through broadening to transmission |

## Tier 2: Building Blocks

Individual API features -- learn each piece before combining them.

| # | Notebook | Description |
|---|----------|-------------|
| 1 | [ENDF Loading](building_blocks/01_endf_loading.ipynb) | Fetch and cache evaluated nuclear data from NNDC and the IAEA |
| 2 | [Element Utilities](building_blocks/02_element_utilities.ipynb) | Element/isotope lookup functions (symbol, name, Z, natural abundances) |
| 3 | [Spectrum Fitting](building_blocks/03_spectrum_fitting.ipynb) | Fit density and normalization to one transmission spectrum |
| 4 | [Multi-Isotope Fitting](building_blocks/04_multi_isotope_fitting.ipynb) | Fit a mixed-sample spectrum to recover multiple isotope densities |
| 5 | [Tabulated Resolution](building_blocks/05_custom_resolution.ipynb) | Load and apply tabulated instrument resolution kernels |
| 6 | [TIFF I/O](building_blocks/06_tiff_io_normalization.ipynb) | Load TIFF stacks and normalize raw detector images |

## Tier 3: Workflows

End-to-end analysis recipes combining multiple building blocks.

| # | Notebook | Description |
|---|----------|-------------|
| 1 | [Enrichment Analysis](workflows/01_enrichment_analysis.ipynb) | Estimate the Fe-57 fraction and propagate density covariance |
| 2 | [Trace Analysis](workflows/02_trace_analysis.ipynb) | Compute Fe-57 contrast and fit a trace density |
| 3 | [Forward Model](workflows/03_forward_model_demo.ipynb) | Check a synthetic spectrum against Beer–Lambert attenuation |
| 4 | [Spatial Mapping (Synthetic)](workflows/04_spatial_mapping_synthetic.ipynb) | Per-pixel isotopic composition mapping on a synthetic phantom |
| 5 | [Group Fitting](workflows/05_group_fitting.ipynb) | Fit a group density with known isotope fractions |
| 6 | [Resolution Calibration](workflows/06_resolution_calibration.ipynb) | Estimate timing width and time origin, then recover the reference density |

## Tier 4: Applications

Use the bundled NeXus data to compare two fitting paths.

| # | Notebook | Description |
|---|----------|-------------|
| 1 | [Spatial Mapping Demo](applications/01_spatial_mapping_demo.ipynb) | Map paired counts and normalized transmission on a two-region detector |

## Suggested Learning Path

**New to NEREIDS:** Foundations 1-3, then Building Blocks 1 and 3, then
Workflows 3 (forward model). This covers the core physics and the most
common API pattern.

**Ready for fitting:** Building Blocks 3-4, then Workflows 1-2.

**Spatial imaging:** Workflows 4 and 5, then Applications 1.
