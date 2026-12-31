# ENDF test fixtures

Public-domain ENDF/B-VIII.0 / VIII.1 nuclear data files, committed for
regression tests that depend on real-world resonance structure.

## Files

| File          | Formalism | Source                                  | Why committed |
|---------------|-----------|-----------------------------------------|---------------|
| `Eu-151-urr.endf` | URR (LRF=2) | NNDC ENDF/B-VIII.1, MAT 6325, MF2 MT151 | The 90 and 100 keV rows for l=0, J=3 have AMUX=1.0135. Bounds and counts describe this excerpt. |
| `Ge-76-urr.endf` | URR (LRF=2) | NNDC ENDF/B-VIII.1, MAT 3243, MF2 MT151 | The 50 and 150 keV rows span a factor of three for all five spin groups. Bounds and counts describe this excerpt. |
| `Hf-177.endf` | MLBW (LRF=2) | NNDC ENDF/B-VIII.1 (2023), NIST PML | Supplies resolved and unresolved parameters for the thermal capture and File 3 boundary tests. |
| `Ta-181.endf` | MLBW (LRF=2) + URR (LRU=2) | NNDC ENDF/B-VIII.0 (73-Ta-181 LLNL EVAL-Jan11), MAT 7328 | Supplies the VIII.0 resolved and unresolved parameters for the thermal capture and File 3 boundary tests. |

The excerpts in `sections/` contain the File 1 header, File 2 records and
three adjacent MT1 points around thermal energy for K-40, S-36 and N-14
from ENDF/B-VIII.1. The MT1 record counts and boundaries cover the excerpt.

## License

ENDF/B-VIII.0 and VIII.1 are distributed by the National Nuclear Data
Center (NNDC) at Brookhaven National Laboratory under a public-domain
policy (US Government work, no copyright restriction; see
[https://www.nndc.bnl.gov](https://www.nndc.bnl.gov)). Redistribution for
testing purposes is permitted.

## Sizing

Fixtures here are intentionally small (one isotope per formalism). If
you need more comprehensive ENDF coverage during development, use
`pixi run python -c "import nereids; nereids.load_endf(72, 177, library='endf8.1')"` which
auto-fetches to `~/Library/Caches/nereids/endf/…`.
