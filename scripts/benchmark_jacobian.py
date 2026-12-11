"""Time density, temperature and background fits to paired iron spectra."""

from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
import nereids as nr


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
        options = dict(flight_path_m=10., temperature_k=390. if free_temperature else 400.,
                       fit_temperature=free_temperature, temperature_bounds=(200., 600.))
        start = perf_counter()
        if path == "transmission":
            if free_background:
                options["background"] = [(.0, -.05, .05), 0., 0., 0., 0.]
            fit = nr.fit_transmission(times, value, sigma, [(iron, .00014)], **options)
            objective = fit.chi_square
        else:
            if free_background:
                options.update(background_shapes=(None, np.linspace(0., 500., len(sample))),
                               background_scales=((0., 0., 0.), (0., 0., 1.)))
            fit = nr.fit_counts(sample, beam, edges, [(iron, .00014)], fixed_log_beam={"knots_us": [edges[0], edges[-1]], "coefficients": [0.] * 4}, **options)
            objective = fit.half_deviance
        elapsed = perf_counter() - start
        print(f"{path:12} free_temperature={free_temperature!s:5} free_background={free_background!s:5} "
              f"{elapsed:.3f} s  density={fit.densities[0]:.7f}  T={fit.temperature_k:.1f} K  objective={objective:.6g}")
        np.testing.assert_allclose(fit.densities, [.00015], rtol=.05)


if __name__ == "__main__":
    main()
