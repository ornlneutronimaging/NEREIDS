# Joint count reference

Run `PYTHONPATH=tests python -c 'import _joint_oracle as o; o.check_solution()'`
with NumPy. No fitted library values enter the calculation.

The inputs are independent Poisson pairs with a separate free beam rate
per pixel and bin, positive exposure ratio c and positive transmission m.
There is no additive detector count template. The reference requires
both arms to have counts somewhere in each pixel. It assumes a finite
identifiable optimum and does not diagnose general separation.

[Conditioning on the pair total N](https://arxiv.org/pdf/0905.3831)
gives a binomial sample count with probability p = cm/(1+cm).
For the derivative vector u of log m, the score is (sample − Np)u
and its conditional covariance is Np(1−p)uuᵀ. The model callback returns
m and its derivatives in the order of the explicit roles.

The [block inverse](https://web.stanford.edu/~boyd/cvxbook/bv_cvxbook.pdf)
uses local information A, coupling B and summed shared information G.
Each pixel contributes −BᵀA⁻¹B to the correction to G. Inverting the
corrected G gives the shared covariance. The local response to a shared
perturbation is −A⁻¹B. Contracting all responses before squaring preserves
the covariance between pixels in any requested mean or contrast.

The bounded iteration projects each trial onto its box. Outward scores
at a bound remove that coordinate from the current solve. The squared
score in inverse information units must be below 10⁻¹⁶. A bound has no
marginal error and the remaining variances condition on that bound.

In the two-pixel check the exposure ratio is 2. The shared amplitude
equals (80 + 120)/(2 × 200). For unit line depth the densities are
−log(50/100) and −log(25/100). Freeing both amplitudes gives log(80/50)
and log(120/25). The dense check uses the four binomial variances
45, 100/3, 55 and 20 in log-odds coordinates.

## Independent line inputs

Run `PYTHONPATH=tests python -c 'from _joint_lines import check_line; check_line(False); check_line(True)'`.
The target has spin zero, mass ratio 55 and scattering radius 10⁻⁵ fm.
At 50 eV a spin-½ s-wave line has neutron width 0.15 eV and capture
width 0.8 or 0.45 eV. At zero radius and zero temperature the resonance
peak is (4π/k²)Γₙ/(Γₙ + Γγ), or 8524.601940426 and 13497.286405675 barns.
Here k is the center-of-mass wave number in inverse units of 10 fm.
The [single-level equations](https://www.nndc.bnl.gov/endfdocs/ENDF-367.pdf#page=56)
include potential scattering. Times use [CODATA 2018](https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=931443)
and a 10 m path with zero delay.

The [free-gas integral](https://digital.library.unt.edu/ark:/67531/metadc1066152/m1/8/)
uses the incident speed y in target thermal units. For y ≥ 12 the
reflected Gaussian and negative-speed tail are negligible for these lines.
A 1/v law gives the same cross section after averaging. Compare 128 and
204 Hermite nodes and 6 and 12 Legendre nodes per time bin for uniform
flux. The model has no instrumental broadening. The linear and quadratic
coefficients multiply powers of log(E/50 eV) before adding the floor.

The two-pixel fixture uses PCG64 seed 20261215, 30 expected open counts
per bin, exposure ratio 6, density spread ±30%, amplitude spread ±3% and
temperature 300 ±60 K. SHA-256 covers sample then beam and, separately,
transmission rounded in units of 10⁻⁸. The recovery check uses rounded
expectations with two local temperatures and all other nuisance terms
shared except a fixed zero floor on the shallower line. This checks the
optimum. Coverage requires repeated random maps.

## Role and rank checks

Each free group has its own density per pixel. All other free columns
have an explicit pixel or shared role. A fixed column has equal bounds.
After local parameters consume one observation apiece, the remaining
observations across pixels must support the shared terms. This count
is necessary but insufficient. The matrix with rows (1, 2) and (2, 4)
has rank one even when there are two observations.

An absent pixel is masked. Present pixels with insufficient counts
are recorded separately. The two pairs (0, 80) and (100, 0) together
identify one density even though each has only one populated arm.
Masking the second removes the finite maximum for a signed density.

An empty pair supplies no observation even with known detector templates.
For a free density the map requires positive totals in both arms, including
when a finite bound alone could constrain the optimum. Rank failures
identify the dependent columns.

## Detector templates

With open and sample backgrounds a and d, incident mean b and odds r,
the two means are u = b + a and v = rb + d. At an interior maximum
O/u + rS/v = 1 + r. Bisect this monotone equation on [0, O + S],
then difference the resulting loss with respect to density, amplitude
and both template scales. Eliminating b from the expected information
leaves (b dr + dd − r da)²/(v + r²u). At b = 0 with an outward score
the constrained beam is fixed. Density then has zero information.

At zero odds and sample mean, a positive beam absorbs an open template
derivative entirely. Zero means with a nonzero free derivative have
no regular Fisher error. For relative mean change t, compute the loss
reduction as (y − μ)t + y[log(1 + t) − t] through fifth order for
|t| < 0.0001. This retains the 5×10⁻¹⁷ reduction at y = 1, μ = 1 + 10⁻⁸.

## Pixel steps

For a flat reference bin and a unit-depth bin with open counts 100,
sample counts u and v give amplitude u/200 and density log(u/v).
A zero lower bound clips the negative solution for (50, 80). Both
amplitudes and densities are local in this case. With a shared
amplitude a, holding the line odds constant gives dn/da = 1/a.

For local density and temperature the symmetric information with rows
(4, 0.02) and (0.02, 0.0005) sends (0.25, 50) to (2, 0.03). Replacing
0.0005 by 0.0001 makes the determinant vanish.
A projected move snaps to the nearest bound within eight machine
epsilons times the larger magnitude of the initial and final coordinate.
A resolvable inward score releases the bound. At stationarity a coordinate
on the bound has no marginal error.

## Shared rank

For local information A, coupling B and shared information G, sum
S = G − BᵀA⁻¹B across pixels. Require positive pivots on the free
block of S after subtracting a diagonal round-off allowance. Invert
the unshifted block only. With P pixels, d local and m shared terms,
use n = (P + 8)(d + 1) and γ = nε/(1 − nε). Each diagonal allowance
is mγ times the sum of Gᵢᵢ[1 + tr(diag(A) A⁻¹)] over interior local
blocks. Sequential accumulation adds d + 1 terms per pixel.
The trace bounds the inverse norm of the unit-diagonal local block.
The factor m allows coherent entry errors across shared columns.
This is a conservative numerical rank criterion, not a statistical cutoff.

With local correlation 0.99 and unit variances, the sum of the local
columns has diagonal 3.98 and zero residual information. Adding 10⁻⁶
independent information per pixel gives shared variance 10⁶/P.
Compute gain from local and reduced score quadratics separately to
avoid cancellation of opposite pixel contributions to one shared step.

## Joint stopping

The inverse-information score norm must be below 10⁻⁴. The maximum
standardized local score and reduced shared score must each be below
2×10⁻⁹. Compare the reduced score to the square root of its Schur
diagonal. An inward score above that tolerance releases a bound.
A projected step must recover at least 10⁻⁴ of predicted ascent.
The fallback gradient starts at full scale. An unrepresentable full
step or an unresolved change and predicted gain within four machine
epsilons of deviance after backtracking yields a round-off result.
Only a stationary result is eligible for a grid convergence test.
Other stops retain the last evaluated state when available.

## Two-group covariance

Each of two independent local blocks has diagonal (4, 9), coupling
(2, −3) and shared information 4. The full order is the two groups
of pixel one, the two of pixel two and the common term. Multiplying
the dense inverse by 144 gives integer entries. Matrix multiplication
verifies this inverse independently of elimination. For group one,
the pixel variance is 45/144 and the cross covariance is 9/144.
The mean has variance 27/144 and the difference has variance 72/144.

A summary that directly weights an active column has no error.
Remaining variances condition on the active columns.
A marginal variance and a linear combination each carry the same
conditional flag. Nonfinite and negative variances cannot yield errors.

## Pixel eligibility

A template of 1000 in both arms with counts 100 and 80 forces
the incident maximum to zero. Remove that singular start, then
recompute the pooled incident spectrum before solving. A failure
after freezing the roster stops the map. A positive count in each
arm must overlap density sensitivity, possibly in different bins.

A pixel uses its own included bins for response evaluation and the
pooled reference energy. With reference time 100 µs, a slope of
20 gives a positive baseline through 102 µs and a negative baseline
by 103 µs. A pixel using only the first two bins remains admissible.
During setup the progress callback receives an unavailable objective
(NaN) and zero step.

## Map response

Use one reference energy and incident shape on the union of included
bins. A declared mask and a pixel without a finite density contribute
nothing to the pool. Complementary holes leave open rates 100, 100
and 200 per microsecond. A shared zero slope yields transmissions
0.4 and 1.2. With fixed detector templates the corrected pair is
(100 − 2 × 5, 80 − 5 × 4), giving density log(3)/2 for a two-barn
cross section. A normalized response preserves constant attenuation.

Over [100, 101] µs, E/E₀ = (100/t)². The uniform-time average of
log(E/E₀) is 2[1 − 101 log(1.01)]. The linear baseline multiplies
attenuation before detector integration.

Refit each level within one cumulative iteration budget. Round-off
stops immediately with its own label and no successful grid comparison.
For stationary fits use the finer error, or the coarser interior error
when a parameter reaches a bound. Record a change of active set.
A shift over 0.1 error requires refinement through at most level three.
Different bounds with no interior scale require another level. Identical
fully constrained fits have no standardized comparison.

## Resonant pixel reference

Run `PYTHONPATH=tests python tests/_joint_fixtures.py` to produce
`lean.jsonl`. A pair of 64-bin spectra at exposure ratio six uses
PCG64 seed 20261215, 30 open counts per bin and a 3% amplitude spread.
The six roles in order cover density, amplitude, linear and quadratic
baseline, additive floor and temperature. P, S and F mean per pixel,
shared and fixed. Compare fixed, shared and individual amplitudes.
The independent conditional binomial optimum sets the reference.
Require fitted coordinates within 0.01 reference errors, error ratios
within 0.001 and exact fixed terms. The mean and difference of the two
densities must match the reference variances within 0.2%. Each first
case includes a third pixel with 100 and 80 counts under templates
of 1000 per arm. Its beam maximum is zero and it must be excluded.
The retained spectra have zero detector backgrounds.

## Thermal joint fits

Run `PYTHONPATH=tests python tests/_joint_thermal.py` to produce
`thermal.jsonl`. Use rounded expectations at 10⁸ open counts per
bin with the same tolerances. Both capture widths exercise shared and
individual amplitudes, common and per-pixel temperatures, and fully
local fits. The deeper line has a fitted floor. The thermal check requests order one (the detector uses at least four)
and a 10⁻⁶ error comparison to exercise a second refinement. The ordinary
0.1 error tolerance is used for the paired low-count spectra.

## Joint count report

Two pixels each fit density from two bins with complementary masks
and one common slope. The denominator is 4 − 2 − 1 even on a bound.
Masked pixels have no row. Exclusions retain the original index and
reason. Shared terms count retained pixels only. Replay uses the recorded
pixel mask, pooled incident rates and restored calibration and isotope
inputs. Poisson errors assume independent counts. A bound has no error
and the remaining errors carry a conditional flag.

## Portable map records

In a full map report each floating-point plane stores finite entries as
numbers, missing entries as null and signed infinities as "Infinity" or
"-Infinity". Reading a null restores NaN. An absent joint record carries
no sharing or covariance information.

The optional joint field uses the V1 tag in JSON. HDF5 stores this tagged
record as compressed UTF-8 bytes in results/map_report/joint. Pixel rows
follow increasing detector index. Columns within each role keep their
parameter order. Local covariance is square in local terms. Loadings
have one row per local term and one column per shared term. With one
local variance 1, one loading −2 and shared variance 1/4, the marginal
variance is 1 + (−2)²/4 = 2.

## Poisson map intervals

The coverage.jsonl fixture contains sixteen independent maps of eight
pixels at 30 expected open counts per bin. Each map shares amplitude.
The slope, curvature, temperature and floor are fixed at truth. Truth
varies by ±30% about 0.00035 atoms/barn. The last map puts its three
densest pixels in a dim strip. Those pixels have sample counts but
zero open counts and supply no shared information. Only the first
128 estimates enter the interval checks.

Run python tests/_joint_coverage.py to regenerate the rows. The wide
one- and two-error bands and absolute mean standardized bias limit of
0.4 detect large regressions. They do not certify nominal coverage.
For larger samples set NEREIDS_JOINT_DRAWS to newline-delimited arrays
of saturation flag, mode, sample and open planes and run the ignored
joint_grid_recovery test with output capture disabled. Each joint-draw
line carries a report or a failure. D shares amplitude and temperature,
E fits local amplitudes and T fits local temperatures. Each shares both
baseline slopes and a floor on the saturated line.

### Added assumptions

A fitted density requires both arms on sensitive support and identifiable
starting local information. The shared rank margin grows with pixel count
and the scale before elimination. A rejected shared inverse records whether
the unshifted block passed the rank check. This diagnostic cannot establish
identification by itself. Compare those rejections with an independent fit.
Count exclusions by reason and compare shared estimates on paired bright
centres with and without the dim strip.
