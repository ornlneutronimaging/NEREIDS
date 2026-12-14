# Synthetic ENDF fixtures

This archive contains small ASCII ENDF fragments. Parser tests use a subset of the examples. Most omit tape identification and termination records. Names beginning with `lrf` identify resonance formalisms. Names ending in `rejected` describe invalid records. The evaluated nuclear data and independent parameter tables are in [endf](../endf/).

`mf3_mt91_decreasing.endf` contains one synthetic Hf-178 resonance, a discontinuity at 1.8 MeV in MT4 and a decrease from 1.8 to 1.7 MeV in MT91.
