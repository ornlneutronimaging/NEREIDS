# Independent Ta-181 temperature counts

This fixture supports joint density and temperature recovery through the GUI
request and result API. It isolates the 4.280 eV Ta-181 line from
`tests/data/endf/Ta-181.endf` (ENDF/B-VIII.0). `isotope.json` retains its
isotope and L-group mass ratios, target spin, scattering radius, and resonance
parameters. Other resonances and smooth File-3 terms are absent.

`oracle.py` generates the counts without NEREIDS. It uses the single-level
s-wave Breit-Wigner S-matrix, including potential-scattering interference,
and a Maxwellian velocity integral for the gas. Its Doppler width satisfies
`Delta² = 4 E k_B T / AWR`, with `k_B = 8.617333262e-5 eV/K`.
The lattice uses the compound-Poisson form of Lamb's harmonic incoherent law
with recoil `E/AWR`; see Courcelle and Rowlands (2007), equations 8–10,
<https://arxiv.org/abs/0709.2767>. The declared synthetic Debye temperature
is 225 K. This is not a material recommendation or a post-fit correction.
The lattice cases use R = E/AWR, the same convention as the current code, so they do not validate the recoil term.

The incident beam is flat at 1e6 counts/us. Transmission is
`exp(-N sigma)`, with `N = 0.0005 atoms/barn`. The oracle convolves the
transmitted beam in flight time with the analytical Ikeda–Carpenter CDF,
then integrates over the detector-bin edges. The pulse has alpha = 0.7/us,
beta = 0.25/us, and R = 0.15. The flight path is 25 m; t0 is zero.
The 130 bins have edges from 810 to 940 us at 1 us intervals.
Both runs have equal charge, no background, and no random noise.
Expected counts are rounded to integers (at most 0.5 count per bin).

Run `python3 apps/gui/tests/data/temperature/oracle.py` with NumPy and SciPy
to regenerate `counts.json`. The original calculation used NumPy 2.5.5
and SciPy 1.18.1. These are offline fixtures; CI does not run Python.

The 0.1 K temperature tolerance was set in the diagnosis before this fix.
Refinement from 0.025 to 0.0125 us integration steps and from 0.001 to
0.0005 eV gas interpolation spacing left all rounded gas counts unchanged.
For the lattice, halving the phonon step from 0.0000625 to 0.00003125 eV,
interpolation spacing from 0.002 to 0.001 eV, and time step from 0.025 to
0.0125 us changed recovered temperature by at most 0.00438 K.
The supplied fixtures use the refined grids. The test also requires
relative density error below 0.1% and finite positive covariance uncertainty.

This checks numerical recovery within the specified physical model.
It does not establish experimental accuracy or uncertainty coverage.
Calibration, resonance parameters, and Debye temperature are held exact.
