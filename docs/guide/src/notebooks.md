# Notebook examples

The notebooks under `examples/notebooks/` use the Python package built from this repository. Open them with the repository on disk so that relative fixture paths resolve.

| Directory | Topics | Data |
| --- | --- | --- |
| `foundations/` | Resonance cross sections, Doppler and instrument broadening, and transmission | Some examples retrieve ENDF evaluations on their first run. |
| `building_blocks/` | Element lookup, ENDF loading, single- and multi-isotope fits, resolution kernels, and TIFF normalization | The fitting, kernel and TIFF examples use bundled or synthetic inputs. |
| `workflows/` | Stable iron isotope fractions, trace contrast, forward prediction, spatial maps, grouped densities and reference calibration | Small synthetic spectra. |
| `applications/` | Counts and transmission maps of the same detector acquisition | A generated two-region NeXus example with recorded edges. |

The [density mapping guide](./isotopic-density-mapping.md) shows how to load paired histograms, calibrate the instrument, and read both maps. The example files use a known density and line shape so their results can be checked offline.
