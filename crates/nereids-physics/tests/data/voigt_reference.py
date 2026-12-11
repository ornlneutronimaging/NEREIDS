"""Generate point and bin integrals of Lorentzian lines with SciPy 1.18.1."""

from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.special import erfcx, voigt_profile
from scipy.optimize import brentq

time_scale = 25e6 * np.sqrt(0.5 * 1.67492749804e-27 / 1.602176634e-19)
rows = []
for energy in (9.92, 10., 10.08):
    sigma = 2.5 * 2 * energy**1.5 / time_scale / np.sqrt(2.)
    rows.append(np.pi * .08 * voigt_profile(energy - 10., sigma, .08))
edges = [97., 98.5, 99.7, 100.4, 102.7]
for a, b in zip(edges, edges[1:]):
    rows.append(quad(lambda t: np.pi * .37 * voigt_profile(t-100., .8/np.sqrt(2.), .37),
                     a, b, epsabs=1.e-13)[0])
width, decay = 1.2, .85
mode = brentq(lambda t: erfcx(width/(2*decay)-t/width) - 2*decay/(width*np.sqrt(np.pi)), 0., 3.)
for energy in (9.92, 10., 10.08):
    slope = 2*energy**1.5 / time_scale
    rows.append((energy-10.+slope*(decay-mode))**2 + slope**2*(width**2/2+decay**2))
from scipy.stats import exponnorm

def flat_bin_mass(t, a, b):
    width, tau = np.hypot(1., .1*t/25.), 3.
    mode = brentq(lambda z: erfcx(width/(2*tau)-z/width) - 2*tau/(width*np.sqrt(np.pi)), 0., tau)
    kernel = exponnorm(tau*np.sqrt(2)/width, scale=width/np.sqrt(2))
    return kernel.sf(a-t+mode) - kernel.sf(b-t+mode) if t < a else kernel.cdf(b-t+mode) - kernel.cdf(a-t+mode)

cut = brentq(lambda c: quad(flat_bin_mass, -100., c, args=(83., 84.), epsabs=1e-16)[0] - 1e-8, 0., 50.)
for a in (83., 84.):
    rows.append(quad(flat_bin_mass, cut, 120., args=(a, a+1.), points=[a], epsabs=1e-13, epsrel=1e-13)[0])
np.savetxt(Path(__file__).with_name("voigt_reference.csv"), rows, fmt="%.17g")
