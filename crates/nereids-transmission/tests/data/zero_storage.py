"""Integrate a prompt Ikeda-Carpenter pulse against a known doublet."""

from math import exp
from pathlib import Path

from scipy.integrate import quad


def transmission(time):
    return 1 - 0.6 * exp(-((time - 106) / 1.7) ** 2) - 0.4 * exp(-((time - 123) / 2.2) ** 2)


def detected(time):
    rate = 1.5
    return quad(lambda delay: rate**3 * delay**2 * exp(-rate * delay)
                * transmission(time - delay) / 2, 0, 55, epsabs=1e-13)[0]


if __name__ == "__main__":
    path = Path(__file__).with_name("zero_storage.csv")
    path.write_text("".join(f"{t:.2f},{detected(t):.16g}\n" for t in (100 + i / 2 for i in range(73))))
