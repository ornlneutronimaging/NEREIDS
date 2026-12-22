"""Time density, temperature and background fits to paired iron spectra."""

from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
import nereids as nr
from nereids import analysis as a


def main():
    root = Path(__file__).resolve().parents[1]
    table = root / "crates/nereids-counts/src/model_tests/thermal_counts.csv"
    beam, sample = np.rint(np.loadtxt(table, delimiter=",").T).astype(np.uint64)
    edges = np.linspace(98., 106., len(sample) + 1)
    times = (edges[1:] + edges[:-1]) / 2
    value = sample / beam
    sigma = value * np.sqrt(1 / sample + 1 / beam)
    iron = nr.create_resonance_data(26, 56, 55., 1e-5, [(50., .5, .15, .8)], formalism="slbw")
    for path, free_temperature, free_background in product(("transmission", "counts"), (False, True), (False, True)):
        geometry = dict(t0_us=0., flight_path_m=10.)
        if path == "transmission":
            data = a.Dataset.transmission(value, sigma, times_us=times, **geometry)
        else:
            data = a.Dataset.counts(sample, beam, edges, exposure_ratio=1., **geometry)
        isotopes = [(iron, .00014)]
        settings = a.defaults.fit(data, isotopes)
        settings.instrument = "None"
        settings.spectrum.temperature = a.Param.free(390., 200., 600.) if free_temperature else a.Param.fixed(400.)
        if free_background:
            if path == "transmission":
                settings.background[0] = a.Param.free(0., -.05, .05)
            else:
                settings.background_shapes[1] = np.linspace(0., 500., len(sample))
                settings.background_scales[1] = a.Param.free(0., 0., 1.)
        start = perf_counter()
        fit = a.fit(data, a.Selection.pixel(0, 0), isotopes, settings)
        objective = fit.statistic if fit.counts is None else fit.counts.half_deviance
        elapsed = perf_counter() - start
        print(f"{path:12} free_temperature={free_temperature!s:5} free_background={free_background!s:5} "
              f"{elapsed:.3f} s  density={fit.estimates[0].value:.7f}  T={fit.estimates[1].value:.1f} K  objective={objective:.6g}")
        np.testing.assert_allclose(fit.estimates[0].value, .00015, rtol=.05)


if __name__ == "__main__":
    main()
