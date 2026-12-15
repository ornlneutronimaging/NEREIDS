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
Unresolved averages with LSSF=0 omit the width-fluctuation correction.
At the upper end of the last resonance range, a File 3 table that extends beyond the boundary supplies its right-hand value.

## Broadening Models

### Doppler Broadening

The free-gas kernel integrates the isotope cross section over relative velocity.
The requested energies determine where the spectrum is reported. The adaptive
quadrature evaluates the resonance formula at its own nodes.

Rust callers use `doppler::broaden` for cross sections and their temperature
derivatives. Python callers use `doppler_broaden(energies, data, temperature_k,
channel="total")` for one channel in barns. The kernel is given in the SAMMY
manual, Eq. III B1.7.

### Resolution Broadening

Instrument resolution broadening from flight-path uncertainty, timing jitter,
and moderator pulse width.

- Module: [`resolution`](api/nereids_physics/resolution/)
- SAMMY reference: `convolution/` module, manual Sec. III.C
- Supports: Gaussian convolution, Gaussian + exponential tail, tabulated resolution functions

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
This weighting is exact when the beam is smooth across a resolution width.
Each bin contributes one signed square root of the paired Poisson deviance.
Degrees of freedom equal the number of included bins with positive total
counts (all included bins with a count template on either arm) minus the
number of free fit parameters after profiling. At a few counts per bin,
deviance per degree of freedom need not be close to one.

## ENDF Nuclear Data

Resonance parameters are sourced from evaluated nuclear data libraries
(ENDF/B from NNDC with IAEA fallback; the other libraries from IAEA):

- [ENDF retrieval](api/nereids_io/endf/) downloads and caches evaluations.
- Module: [`parser`](api/nereids_endf/parser/) -- parse ENDF-6 File 2
- Module: [`resonance`](api/nereids_endf/resonance/) -- data structures

Supported libraries: ENDF/B-VIII.0, ENDF/B-VIII.1, JEFF-3.3, JENDL-5,
TENDL-2023, CENDL-3.2.

File 2 must describe one isotope with ZAI=ZA and ABN=1.
The parser warns about two exceptions to ENDF-102. A single
radius-only range with LRP=0 can have EL=EH=0 (§2.1).
The MT1 header can give ZA + 0.001 when File 1 and File 2 agree
and the material number matches. File 3 supplies all scattering
for a radius-only material (§3.3.3). The GUI shows the isotope
and section in a warning. Python emits a `UserWarning`.

## Further Reading

- SAMMY User's Guide (ORNL/TM-9179/R8)
- [ENDF-6 Formats Manual](https://www.nndc.bnl.gov/csewg/docs/endf-manual.pdf) (BNL-203218-2018-INRE)
- [ENDF/B-VIII.0](https://doi.org/10.1016/j.nds.2018.02.001) (Nuclear Data Sheets, 2018)
