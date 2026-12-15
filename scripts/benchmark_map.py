"""Time a square synthetic Fe-56 map with a single fitted density."""

import argparse
import hashlib
from time import perf_counter

import numpy as np
import nereids
from nereids import analysis


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("side", type=int)
    parser.add_argument("threads", type=int, nargs="+")
    parser.add_argument("--bins", type=int, default=41)
    args = parser.parse_args()
    isotope = nereids.create_resonance_data(
        26, 56, 55., 1e-5, [(50., .5, .15, .8)], formalism="slbw"
    )
    items = [(isotope, .0001)]
    mask = np.ones((args.side, args.side), dtype=bool)
    times = np.linspace(97., 107., args.bins)
    energies = .5 * 1.67492749804e-27 * (1e7 / times)**2 / 1.602176634e-19
    values = nereids.forward_model(energies[::-1].copy(), [(isotope, .00015)], temperature_k=0., resolution="none")[::-1]
    cube = np.broadcast_to(values[:, None, None], (len(times), *mask.shape))
    dataset = analysis.Dataset.transmission(cube, np.full(cube.shape, .001),
                                            times_us=times, t0_us=0., flight_path_m=10.)
    settings = analysis.defaults.fit(dataset, items)
    settings.instrument = "None"
    settings.spectrum.temperature = analysis.Param.fixed(0.)
    for threads in args.threads:
        settings.threads = threads
        start = perf_counter()
        result = analysis.map(dataset, mask, items, settings)
        elapsed = perf_counter() - start
        assert result.complete and result.status_counts.fitted == mask.size
        digest = hashlib.sha256(result.statistic.tobytes()).hexdigest()
        print(f"{args.side}x{args.side} bins={args.bins} threads={threads} {elapsed:.3f}s statistic SHA256={digest}",
              flush=True)


if __name__ == "__main__":
    main()
