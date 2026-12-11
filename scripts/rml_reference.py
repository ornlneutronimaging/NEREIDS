"""Generate ENDF sections, radial functions and cold and Doppler-broadened cross sections with mpmath 1.3.0."""

from pathlib import Path

import mpmath as mp


ROOT = Path(__file__).resolve().parents[1] / "tests/data/rml"
mp.mp.dps = 70


def records(rows, mat):
    text = []
    for n, row in enumerate(rows, start=1):
        fields = [str(v) for v in row]
        assert len(fields) == 6 and max(map(len, fields)) <= 11
        text.append("".join(f"{v:>11}" for v in fields) + f"{mat:4} 2151{n:5}")
    return "\n".join(text) + "\n"


def sections(name, mat, za, mass, z, ap, poles):
    head = [(za, mass, 0, 0, 1, 0), (za, 1, 0, 0, 1, 0)]
    interval = (0.00001, 90000, 1)
    rm = [*head, (*interval, 3, 0, 1), (0, ap, 0, 0, 1, 1),
          (mass, ap, 0, 0, 12, 2), *[(e, 0.5, gn, gg, 0, 0) for e, gn, gg in poles]]
    rml = [*head, (*interval, 7, 0, 1), (0, 0, 0, 3, 1, 0), (0, 0, 2, 0, 24, 4),
           (0, mass + 1, 0, z, 1, 0), (0, -1, 0, 102, 0, 0),
           (1, mass, 0, z, 0.5, 0), (0, 0, 0, 2, 0, 1),
           (0.5, 0, 0, 0, 12, 2), (2, 0, 0.5, 0, ap, ap), (1, 0, 0, 0, 0, 0),
           (0, 0, 0, 2, 12, 2), *[(e, gn, gg, 0, 0, 0) for e, gn, gg in poles]]
    for flag, rows in [(3, rm), (7, rml)]:
        (ROOT / f"{name}-lrf{flag}.endf").write_text(records(rows, mat))
    rows = []
    m = mp.mpf(str(mass))
    k = lambda e: mp.sqrt(2 * mp.mpf("939565420.52") * e) * m / (m+1) / (mp.mpf("6.582119569e-16") * 299792458 * 10**15)
    for energy in (poles[0][0]*0.9, poles[0][0], poles[1][0]):
        e = mp.mpf(str(energy))
        r = sum(mp.mpf(str(gn)) / (2*k(mp.mpf(str(er)))) /
                (mp.mpf(str(er))-e-mp.j*mp.mpf(str(gg))/2) for er, gn, gg in poles)
        u = mp.exp(-2*mp.j*k(e)*mp.mpf(str(ap))*10) * (1+mp.j*k(e)*r)/(1-mp.j*k(e)*r)
        factor = mp.pi / (100*k(e)**2)
        rows.append((e, 2*factor*(1-u.real), factor*abs(1-u)**2, factor*(1-abs(u)**2)))
    table(name+".csv",rows)


def table(name, rows):
    (ROOT / name).write_text("".join(",".join(mp.nstr(x, 18) for x in row)+"\n" for row in rows))


def charged_values(energy):
    mass = mp.mpf("939565420.52")
    hc = mp.mpf("6.582119569e-16") * 299792458 * 10**15
    ratio = mp.mpf("180.3852") / mp.mpf("181.3852")
    kinetic = ratio*energy - 200000
    k = mp.sqrt(2*mass*ratio**2*energy)/hc
    rho = 6*mp.sqrt(2*mass*3*abs(kinetic))/hc
    eta = 12/mp.mpf("137.035999084")*mp.sqrt(3*mass/(2*abs(kinetic)))
    if kinetic > 0:
        wave = lambda x: mp.coulombg(1, eta, x) + mp.j*mp.coulombf(1, eta, x)
    else:
        wave = lambda x: mp.whitw(-eta, mp.mpf("1.5"), 2*x)
    derivative = rho*mp.diff(wave, rho)/wave(rho)
    gn = 2*100**2*k*mp.mpf("7.64")
    gx = 2*20**2*derivative.imag
    gg = mp.mpf("0.125")
    detuning = 900000-energy-20**2*derivative.real
    denominator = detuning-mp.j*(gn+gx+gg)/2
    u = mp.exp(-2*mp.j*k*mp.mpf("7.64")) * (1+mp.j*gn/denominator)
    area = mp.pi/(100*k*k)
    return (area*abs(1-u)**2, area*gn*gg/abs(denominator)**2,
            area*gn*gx/abs(denominator)**2), (gn, gx)


def charged_level():
    rows = []
    for energy in (100000, 230000, 900000):
        values, widths = charged_values(energy)
        rows.append((energy, *values))
    table("charged-level.csv", rows)
    table("charged-widths.csv", [widths])


def charged_doppler(order=16):
    energy = 230000
    nodes, weights = mp.gauss_quadrature(order, "hermite")
    v = mp.sqrt(energy)
    thermal = mp.mpf("8.617333262e-5")/mp.mpf("180.3852")
    def weighted(w):
        return (w/v)**2 * charged_values(w*w)[0][2]

    rows = [(energy, 0, weighted(v), thermal*mp.diff(weighted, v, 2)/4)]
    for temperature in (300, 60000):
        u = mp.sqrt(thermal*temperature)
        value, slope = 0, 0
        for x, weight in zip(nodes, weights):
            w = v+u*x
            term = weight/mp.sqrt(mp.pi)*weighted(w)
            value += term
            slope += term*(x*x-mp.mpf("0.5"))/temperature
        rows.append((energy, temperature, value, slope))
    return rows


def neutral_threshold():
    awr = mp.mpf("180.3852")
    ratio = awr/(awr+1)
    threshold = 8/ratio
    thermal = mp.mpf("8.617333262e-5")/awr
    k0 = mp.sqrt(2*mp.mpf("939565420.52"))/(mp.mpf("6.582119569e-16")*299792458*10**15)
    radius = mp.mpf("7.64")
    temperature = 300

    def exit_xs(w):
        k = k0*ratio*w
        k_exit = k0*ratio*mp.sqrt(max(0, w*w-threshold))
        gn = 2*mp.mpf("0.5")**2*k*radius
        gx = 2*mp.mpf("0.00625")**2*k_exit*radius
        denominator = (12-w*w)**2 + ((gn+gx+mp.mpf("0.125"))/2)**2
        return mp.pi/(100*k*k)*gn*gx/denominator

    rows = []
    for delta in ("-0.02", "0", "0.02"):
        energy = threshold+mp.mpf(delta)
        v = mp.sqrt(energy)

        def convolution(t):
            u = mp.sqrt(thermal*t)
            def integrand(x):
                w = mp.sqrt(threshold)+u*x*x
                kernel = mp.exp(-((w-v)/u)**2)-mp.exp(-((w+v)/u)**2)
                return 2*x*kernel*(w/v)**2*exit_xs(w)/mp.sqrt(mp.pi)

            return mp.quad(integrand, [0, 1, 2, 4, mp.inf])

        rows.append((energy, temperature, convolution(temperature),
                     mp.diff(convolution, temperature)))
    return rows


if __name__ == "__main__":
    assert mp.__version__ == "1.3.0"
    table("neutral-threshold.csv", neutral_threshold())
    charged_level()
    table("charged-doppler.csv", charged_doppler())
    sections("Fe-56", 2631, 26056, 55.4545, 26, 0.5437,
             [(27791, 1409.3, 1.28866), (74029, 611.5, 0.69561)])
    sections("W-182", 7431, 74182, 180.3852, 74, 0.764,
             [(4.150017, 0.001566199, 0.04507779), (21.05962, 0.03921942, 0.06145)])
    rows = []
    for l, eta, rho in [(0, 0, 1), (1, 2, 8), (3, 4, 2), (0, 12, 0.5), (2, 36, 0.1)]:
        h = lambda x: mp.coulombg(l, eta, x) + mp.j*mp.coulombf(l, eta, x)
        log_derivative = rho * mp.diff(h, rho)/h(rho)
        rows.append((l, eta, rho, log_derivative.imag, log_derivative.real))
    table("coulomb.csv", rows)
    rows = []
    for l, beta, rho in [(0, 1, 0), (2, 3, 0), (0, 2, 0.5), (2, 5, 1)]:
        if rho:
            w = lambda x: mp.whitw(-beta/rho, l+mp.mpf("0.5"), 2*x)
            shift = rho*mp.diff(w, rho)/w(rho)
        else:
            f = lambda x: mp.sqrt(x)*mp.besselk(2*l+1, mp.sqrt(8*beta*x))
            shift = mp.diff(f, 1)/f(1)
        rows.append((l, beta, rho, shift))
    table("whittaker.csv", rows)
