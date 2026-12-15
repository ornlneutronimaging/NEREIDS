"""Generate geometry and thermometry references with CPython scalar quadrature."""

import math
import random
from pathlib import Path

from reference_flight import energy_at, slope_at

ROOT = Path(__file__).parent
TOF = 0.5 * 1.67492749804e-27 * 1e12 / 1.602176634e-19


def integrate(f, low, high, panels):
    width = (high - low) / panels
    return width * sum(f(low + (i + 0.5) * width) for i in range(panels))


def calibration():
    rng = random.Random(979)

    def poisson(mean):
        time = rng.expovariate(1.)
        n = 0
        while time < mean:
            time += rng.expovariate(1.)
            n += 1
        return n

    t0, path, rate = 1.7, 9.75, 12000

    def depth(t):
        return 0.02 * energy_at(t - t0, path)

    def sensitivity(t):
        return -0.02 * slope_at(energy_at(t - t0, path), path) * transmission(t)

    def transmission(t):
        return math.exp(-depth(t))

    def flux(t):
        lines = (62., 78., 98., 114., 138., 158.)
        return rate * math.exp(-sum(2.5 / (1 + ((t - line) / 0.65) ** 2) for line in lines))

    information = [[0.] * 2 for _ in range(2)]
    counts = []
    for a in range(50, 170, 4):
        def integral(f):
            return integrate(lambda t: flux(t)*f(t), a, a + 4, 512)

        sample = integral(transmission)
        beam = integral(lambda t: 1.)
        seeded = integral(lambda t: math.exp(-0.02 * TOF * (path / (t - t0)) ** 2))
        counts.append((poisson(beam), poisson(seeded)))
        gradient = (
            integral(sensitivity),
            integral(lambda t: sensitivity(t) * (t - t0) / path),
        )
        for i in range(2):
            for j in range(2):
                information[i][j] += gradient[i] * gradient[j] / (sample * (1 + sample/beam))

    a, b = information[0]
    c = information[1][1]
    determinant = a * c - b * b
    se_t0 = math.sqrt(c / determinant)
    se_path = math.sqrt(a / determinant)
    with (ROOT / "geometry_counts.csv").open("w") as out:
        print(f"# se_t0_us,se_flight_path_m={se_t0:.15g},{se_path:.15g}", file=out)
        for row in counts:
            print(*row, sep=",", file=out)


def thermometry():
    width = 0.04
    density = 0.00015
    rate = 2e6
    u = math.sqrt(8.617333262e-5 * 400 / 55)

    def sigma(energy):
        k2 = 2 * 939565420.52 * (55 / 56) ** 2 * energy / 197326980.4**2
        gn = 0.15 * math.sqrt(energy / 50)
        total = gn + 0.8
        return math.pi * gn * total / (100 * k2 * ((energy - 50)**2 + (total / 2)**2))

    def sample(t):
        v = math.sqrt(energy_at(t, 10.))

        def integrand(x):
            w = v + u * x
            return math.exp(-x*x) * (w/v)**2 * sigma(w*w) / math.sqrt(math.pi)

        broadened = integrate(integrand, -10, 10, 256)
        mass = (math.erf((102.5-t)/width) - math.erf((102.-t)/width)) / 2
        return math.exp(-density * broadened) * mass

    with (ROOT / "thermal_bin.csv").open("w") as out:
        print(round(rate * 0.5), round(rate * integrate(sample, 101.6, 102.9, 512)),
              sep=",", file=out)


if __name__ == "__main__":
    calibration()
    thermometry()
