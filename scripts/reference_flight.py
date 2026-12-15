"""Relativistic neutron reference coordinates in eV, metres and microseconds."""

LIGHT = 299_792_458
REST = 1.67492749804e-27 * LIGHT**2 / 1.602176634e-19


def energy_at(time, path=25.):
    b2 = (path * 1e6 / LIGHT / time)**2
    return REST * b2 / (1 - b2 + (1 - b2)**.5)


def slope_at(energy, path=25.):
    x = energy / REST
    return REST * (x * (2 + x))**1.5 * LIGHT / (path * 1e6)


def time_at(energy, path):
    x = energy / REST
    return (1 + x) * path * 1e6 / (LIGHT * (x * (2 + x))**.5)


if __name__ == "__main__":
    from decimal import Decimal, getcontext

    getcontext().prec = 70
    rest = Decimal("1.67492749804e-27") * LIGHT**2 / Decimal("1.602176634e-19")
    for t in map(Decimal, ("0.1", "1", "10", "100", "10000", "240", "140", "350", "250", "150")):
        beta = Decimal(25_000_000) / (t * LIGHT)
        gamma = 1 / (1 - beta**2).sqrt()
        print(t, float(rest * (gamma - 1)), float(-rest * gamma**3 * beta**2 / t))
    for e in (4, 9):
        beta2 = (1 - (1 + e / rest)**-2) * Decimal("1.5")**2
        print(e, float(rest * (1 / (1 - beta2).sqrt() - 1)))
