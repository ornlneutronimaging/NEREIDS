# Physics Reference

Use one cross-section plan per material for a single energy or an energy grid.
Energies are in eV and cross sections are in barns. See the [cross-section API](api/nereids_physics/xs/).

## Cross-Section Formalisms

| Formalism | ENDF flag | SAMMY manual |
|-----------|-----------|--------------|
| Single- and multi-level Breit-Wigner | LRF=1, 2 | Section II |
| Reich-Moore | LRF=3 | Section II |
| R-matrix limited | LRF=7 | Section II |
| Unresolved average | LRU=2 | Section VIII.A |

The limited R-matrix calculation accepts one real logarithmic background
per spin group (KBK=1, LBK=2, ENDF-102 D.76–D.77). Its channel must be
a particle channel. Plan construction requires finite coefficients and
finite limits strictly enclosing the resonance interval. Other background options and
tabulated phase shifts are unsupported.

The plan adds File 3 backgrounds to resolved and unresolved cross sections.
In an unresolved range with LSSF=1, File 3 supplies the full cross section.
With LSSF=0, the plan evaluates the infinitely dilute averages in ENDF-102
D.86–D.90 and D.99. GX enters the total width in File 2. File 3 alone
supplies the competitive cross section (D.3.3). The grid refinement
test includes the competitive partial and the sum of all four partials.

Each independent fluctuating width uses 48-point Gauss–Legendre quadrature
over the width divided by its mean, transformed as 100t⁴ for 0 ≤ t ≤ 1.
Zero radiation, fission or competitive degrees of freedom give a constant
width. Neutron widths require one or two degrees of freedom. Fluctuating
competitive widths accept 1–2 degrees of freedom, including fractional
values. Fission and radiation widths accept fractional values throughout 1–4. The quadrature
agrees with the analytic one-channel neutron average to within 10⁻¹²
relative error on the W-182 and W-184 samples at 10–100 keV.

At the upper end of the last resonance range, a File 3 table that extends beyond the boundary supplies its right-hand value.

File 2 lookups require a finite energy within the table, including its endpoints.
The plan checks AP(E) at every incident energy and absolute pole energy that uses it
(ENDF-102 §2.1). For resolved SLBW, MLBW and Reich–Moore ranges with NRO=1
and NAPS=2, the phase uses AP(E) while the
penetrability and shift use constant AP, including at poles outside the table.
With NAPS=1 the table also supplies the channel radius. A nonzero Reich–Moore APL
sets the phase for that orbital. NEREIDS also uses APL as the channel radius
for NAPS=0 and NAPS=1. This is an implementation convention. ENDF-102
§2.2.1.2 defines APL without specifying how it combines with NAPS.
For NAPS=2 the channel radius remains AP.
Resolved levels require a positive channel radius. In active unresolved groups
with l > 0 the channel radius must be positive. NAPS=0 uses D.14,
NAPS=1 uses AP(E) or the constant AP if no table is present, and NAPS=2 uses
constant AP for the channel and AP(E) for the phase. For l = 0 the width
factor is independent of radius (D.95, D.99). For positive GN0 and D,
the plan checks the selected channel at both ends of the covered interval
and each interior knot. It uses the right-hand value at a step. Uncovered
energies fail when sampled, including when the table and range do not overlap.
The plan checks tabulated GF for LRF=1 and D, GN0, GG, GF and GX
for LRF=2. Energy-independent parameters apply throughout the range (§§2.3.1, 2.4.2).
A coverage error identifies the isotope, File 2 interval, table bounds and energy.
Direct lookups report the requested energy alone, including at 0 K.
A thermal integration node outside the table also reports the requested energy
and temperature. A derivative sample must also be covered. At a table end inside
a range, direct cold lookups remain valid. Broadening and the temperature derivative
are refused if a sample falls outside the table, including at 0 K. The error names
the sample, requested energy and temperature. File 2 radii must be nonnegative, including every AP(E) entry. In Rust, `Tab1::evaluate` and
`ResonanceRange::scattering_radius_at` return a `Result`.

A File 3 reaction contributes only inside its tabulated interval. The contribution
below its threshold is zero (§3.3.1). Outside all evaluated ranges a returned
zero does not establish that the physical cross section vanishes.

For LSSF=0 the plan interpolates the File 2 partial cross sections on a
common grid before adding File 3. LRF=1 uses linear interpolation. LRF=2
requires a shared interpolation law across spin groups. The plan samples
constant parameters and fills energy gaps wider than a factor of three
with about ten logarithmic intervals per decade (ENDF-102 §2.4.2).
Radius knots split the grid. At a radius jump the left limit uses the
preceding representable energy and the knot takes the right-hand value.
The plan bisects each interval until interpolation at the midpoint agrees with
direct evaluation of every partial cross section and their sum to within
0.25% of the direct value plus 10⁻¹² b. The midpoint check does not
bound the error at every interior energy. Failure to converge after 48
bisections along one path returns an error.

## Low-energy scattering

The free-atom model omits bound-atom and coherent scattering in solids, including
Bragg edges. ENDF-102 §7.1 places thermal scattering data for moderators below
5 eV. NEREIDS uses that energy as a warning threshold for every sample because
it does not know the material phase. The stronger warning at or below 1 eV
is a NEREIDS policy choice.

Fit, calibration, map and prediction reports record the lowest retained energy
and a warning in `provenance.scattering_limit` below 5 eV. The check includes
response beyond the selected points or bins. A map uses the lowest energy
across successful pixels. A replay uses only the selected pixel's support.
The warning leaves data and calculations unchanged. Python warning filters
can suppress repeats. If a filter promotes the warning to an exception,
the `nereids` logger reports it and the result remains available. A shorter
array slice drops the original energy range and provenance. MCP spectrum
and map archives include `scattering_warning` when the limit applies.

## Broadening Models

### Doppler Broadening

**Free-gas effective temperature (K)** sets the Doppler width. The same
definition applies to an entered value, a reference held for calibration,
a fitted value and its uncertainty. At 0 K Doppler broadening is off.
For a solid, lattice motion can make this temperature higher than a
thermometer reading. A fit alone cannot infer the sample temperature.

A project retains its recorded temperature model across saves. New fits
record their own model. Map exports use the map's model when available
and the project's label for maps without a report.

The free-gas kernel integrates the isotope cross section over relative velocity.
The requested energies determine where the spectrum is reported. The adaptive
quadrature evaluates the resonance formula at its own nodes.

Rust callers use `doppler::broaden` for cross sections and their temperature
derivatives. Python callers use `doppler_broaden(energies, data, temperature_k,
channel="total")` for one channel in barns. The kernel is given in the SAMMY
manual, Eq. III B1.7.

Near a resonance or table knot a narrow velocity stencil can lose the slope
to round-off. With speed coordinate v = √E and spacing h, each channel must
pass at least one check. The round-off allowance 32 ε |σ| / h² must be at most
10⁻⁵ of the largest absolute slope seen during refinement before thermal scaling,
or 32 ε v² / h² must be at most 10⁻⁵. Here ε is binary64 machine epsilon.
This estimate assumes sufficiently accurate cross sections at the stencil
points. At positive temperature an unresolved narrow stencil falls back
to quadrature. In this fallback, the derivative of the constant part
σ(E) is kσ(E)/(2AE) to binary64 precision, where A is the target-to-neutron
mass ratio. With u² = kT/A, the integration interval in speed runs from
v − 12u to v + 12u.

The narrow fallback estimates the residual slope error by summing absolute
differences between the 7-point and 15-point residual integrals and dividing
by T. The estimate must be at most 10⁻¹² b/K plus 10⁻⁸ times the absolute
channel slope. Separate refinement to depth 16 leaves the value panels
unchanged. The final test includes the error from every panel.

This estimate assumes that the sampled differences survive rounding. When
32 ε E / u² exceeds 10⁻⁵, the fallback can compute increments from local
linear or histogram segments, including jumps, before combining reaction
channels. Each contributing table must cover the interval with these laws
and no resonance range may overlap it. Laws outside the interval do not
matter. Other cases use differences of sampled cross sections.

For u² < 32 ε E the fallback requires the local segments above and a
constant value throughout each table’s support in the interval. Equal
rounded samples alone cannot establish constancy. A thermal increment
too small to change v also fails.

If the slope is unresolved, including at 0 K, `broaden` returns an error
without cross-section values. Use `CrossSectionPlan::evaluate` for cold
values alone. Fixed 0 K fits do not need the temperature derivative.

### Sample temperature of a Debye solid

A separate conversion requires a material-specific Debye temperature and the
energy, total natural width and target-to-neutron mass ratio of each line.
Use one Debye temperature only for sites it represents. A common fitted
temperature across different materials need not have one physical inverse.

With $x$ the phonon energy divided by the Debye energy, solve

$$T_{eff} = \frac{3\Theta_D}{2} \int_0^1 x^3 \coth(\Theta_D x/(2T))\,dx.$$

The positive-temperature inverse exists above $3\Theta_D/8$ and becomes
ill-conditioned close to that limit. The calculation integrates the thermal
part with 48 Gauss–Legendre nodes up to the smaller of the Debye energy and
$64 k_B T$, and bisects between zero and the effective temperature.

Near the zero-point floor of three eighths of the Debye temperature,
invert both uncertainty interval endpoints. Flag intervals reaching or
crossing the floor as lacking a positive lower bound.

**Keep the caution with the estimate.** Weak binding requires
$(\Gamma/2 + \sqrt{E k_B T_{eff}/\mathrm{AWR}})/(k_B\Theta_D)$
much greater than one for *every* contributing line. The source gives no
numeric pass threshold. A returned temperature does not establish validity.

S. C. Vogel et al., *Neutron Resonance Spectroscopy Applications for Nuclear
Fuel Characterization*, M3NT-18LA020201016 (2018), §2.1, p. 22, Eqs. 18–21.

### Resolution Broadening

Instrument resolution broadening from flight-path uncertainty, timing jitter,
and moderator pulse width.

- Module: [`resolution`](api/nereids_physics/resolution/)
- SAMMY reference: `convolution/` module, manual Sec. III.C
- Supports: Gaussian convolution, Gaussian + exponential tail, tabulated resolution functions and the Ikeda–Carpenter moderator model

## Transmission Model

Beer-Lambert transmission: T(E) = exp(-sum_i n_i sigma_i(E))

Where n_i is the areal density (atoms/barn) and sigma_i(E) is the broadened
total cross-section for isotope i.

- Module: [`transmission`](api/nereids_transmission/fit/)
- SAMMY reference: `cro/`, `xxx/` modules, manual Sec. II; transmission
  experiments Sec. III.E.1
- Handles multi-isotope samples with shared Doppler temperature
  (one global temperature parameter, optionally fitted jointly with densities)

## Fitting Engines

### Levenberg-Marquardt

Standard nonlinear least-squares minimization for Gaussian-distributed data.

- Module: [`fit_transmission`](api/nereids_transmission/fit/)
- SAMMY reference: `fit/` module, manual Sec. IV
- Parameters: areal densities with optional bounds, optional temperature fitting

### Poisson KL Divergence

Maximum-likelihood fitting for low-count data where Gaussian statistics break down.

[Counts fitting](api/nereids_counts/) profiles an independent incident count
\(b\geq0\) in each time bin of each spectrum. Open and sample counts are
independent Poisson observations with means \(b+\beta_o\) and
\(rb+\beta_s\), where \(r=c\langle AT+B\rangle\) and \(c\) is the exposure ratio.
The response averages the normalized transmission \(AT\) and the additive
floor \(B(E)=a_0+a_1/\sqrt E+a_2\sqrt E+a_3\exp(-a_4/\sqrt E)\) together.
Use the floor for beam that bypasses the sample and the count templates
\(\beta_o,\beta_s\) for detector backgrounds independent of the beam.

With zero count templates, \(\hat b=(S+O)/(1+r)\) and \(S\mid S+O\)
is binomial with probability \(r/(1+r)\). With count templates the beam
estimate is the larger root of the likelihood score equation or zero at the boundary.

The response average uses the observed, already broadened open-beam rate.
This approximation assumes a smooth beam across each resolution width.
Each bin contributes one signed square root of the paired Poisson deviance.
Degrees of freedom equal the number of supported bins minus the number of
free fit parameters after profiling. An included bin has support if either
arm has counts or a positive detector template with a scale that can be
positive. The minimum is zero degrees of freedom, in which case there is no
reduced statistic. At a few counts per bin, deviance per degree of freedom
need not be close to one.

## ENDF Nuclear Data

Read `provenance.evaluations` for each group member. The library is the
selection at load time. Compare it with the material number (MAT), library
number (NLIB), version (NVER), release (LREL), format (NFOR), state (LIS
and LISO) and revision (NMOD) from File 1, MT 451. A local file or a table
without a full header can lack some of these fields. Negative identifiers
in material records are rejected (ENDF-102 §§0.3.1, 0.4.1 and 1.1).
The cache name identifies the selected slot. An imported evaluation can
declare a different library in its header. An unreadable optional identifier
is omitted with a warning. A missing source or an unrecognized source name
reads as unknown, and a missing embedded flag defaults to false. The reported
library list uses the named evaluations. A dataset label applies only when
all member sources are synthetic or unknown.

The SHA-256 digest covers the input text, including line endings, after any
archive extraction. It identifies the source text even if a parameter is
later edited. Embedded project records retain this information when present.
Older caches with no source record have unknown origin. Synthetic inputs
have no evaluation text. `library_spread_assessed` is false for a single
fit or prediction. Its parameter uncertainties do not include the spread
between evaluations.

Resonance parameters are sourced from evaluated nuclear data libraries
(ENDF/B from NNDC with IAEA fallback; the other libraries from IAEA):

- [ENDF retrieval](api/nereids_io/endf/) downloads and caches evaluations.
- Module: [`parser`](api/nereids_endf/parser/) -- parse ENDF-6 File 2
- Module: [`resonance`](api/nereids_endf/resonance/) -- data structures

The default is JENDL-5. Other choices are ENDF/B-VIII.0, ENDF/B-VIII.1,
JEFF-3.3, TENDL-2023 and CENDL-3.2.
If IAEA refuses a JENDL-5 download, NEREIDS tries the [NRDC archive on GitHub](https://github.com/IAEA-NRDCNetwork/ENDF-PENDF-File). For JENDL-5, cite [O. Iwamoto et al., J. Nucl. Sci. Technol. 60, 1–60 (2023)](https://doi.org/10.1080/00223131.2022.2141903).

File 2 must describe one isotope with ZAI=ZA and ABN=1.
The parser warns about two exceptions to ENDF-102. A single
radius-only range with LRP=0 can have EL=EH=0 (§2.1).
The MT1 header can give ZA + 0.001 when File 1 and File 2 agree
and the material number matches. File 3 supplies all scattering
for a radius-only material (§3.3.3). The GUI shows the isotope
and section in a warning. Python emits a `UserWarning`.

## Further Reading

- SAMMY User's Guide (ORNL/TM-9179/R8)
- [ENDF-6 Formats Manual](https://www.nndc.bnl.gov/endfdocs/ENDF-102-2018.pdf) (BNL-203218-2018-INRE)
- [ENDF/B-VIII.0](https://doi.org/10.1016/j.nds.2018.02.001) (Nuclear Data Sheets, 2018)
