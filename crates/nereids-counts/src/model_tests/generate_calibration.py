"""Generate geometry and thermometry references with CPython scalar quadrature."""

import math
import random
from pathlib import Path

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

    def transmission(t):
        energy = TOF * (9.75 / (t - 1.7)) ** 2
        return math.exp(-0.02 * energy)

    with (ROOT / "geometry_counts.csv").open("w") as out:
        for a in range(50, 170, 4):
            mean = 12000 * integrate(transmission, a, a + 4, 512)
            print(poisson(48000), poisson(mean), sep=",", file=out)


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
        v = 10 * math.sqrt(TOF) / t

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
