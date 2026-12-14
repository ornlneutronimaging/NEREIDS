# Notebook examples

The notebooks under `examples/notebooks/` use the Python package built from this repository. Open them with the repository on disk so that relative fixture paths resolve.

| Directory | Topics | Data |
| --- | --- | --- |
| `foundations/` | Resonance cross sections, Doppler and instrument broadening, and transmission | Some examples retrieve ENDF evaluations on their first run. |
| `building_blocks/` | Element lookup, ENDF loading, single- and multi-isotope fits, resolution kernels, and TIFF normalization | The fitting, kernel and TIFF examples use bundled or synthetic inputs. |
| `workflows/` | Stable iron isotope fractions, trace contrast, forward prediction, spatial maps, grouped densities and reference calibration | Small synthetic spectra. |
| `applications/` | Counts and transmission maps of the same detector acquisition | A generated two-region NeXus example with recorded edges. |

The [density mapping guide](./isotopic-density-mapping.md) shows how to load paired histograms, calibrate the instrument, and read both maps. The example files use a known density and line shape so their results can be checked offline.

## Server commands

From the repository root, use the Python environment with the matching NEREIDS
build, NumPy 2 or later, Matplotlib, nbclient, nbformat and ipykernel.
Run the notebook checks before release, outside CI.

```bash
python scripts/run_notebooks.py
```

Each example gets a fresh headless kernel and ten minutes to finish.
The first failure reports a one-based cell number including Markdown cells.
Use `--write` to regenerate stored outputs with inline figures.

ENDF loading, element utilities and unresolved resonances can request uncached
evaluations. If the download is unavailable they print a message and continue
with bundled evaluations or omit the affected curves.

To check the guide links and images against the generated API pages, install
`markdown-it-py` in the checking environment and run

```bash
pixi run doc-build
python scripts/run_notebooks.py --check-links
```
