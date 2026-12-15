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

## Detector templates

With open and sample backgrounds a and d, incident mean b and odds r,
the two means are u = b + a and v = rb + d. At an interior maximum
O/u + rS/v = 1 + r. Bisect this monotone equation on [0, O + S],
then difference the resulting loss with respect to density, amplitude
and both template scales. Eliminating b from the expected information
leaves (b dr + dd − r da)²/(v + r²u). At b = 0 with an outward score
the constrained beam is fixed. Density then has zero information.

## Pixel steps

For a flat reference bin and a unit-depth bin with open counts 100,
sample counts u and v give amplitude u/200 and density log(u/v).
A zero lower bound clips the negative solution for (50, 80). Both
amplitudes and densities are local in this case. With a shared
amplitude a, holding the line odds constant gives dn/da = 1/a.

For local density and temperature the symmetric information with rows
(4, 0.02) and (0.02, 0.0005) sends (0.25, 50) to (2, 0.03). Replacing
0.0005 by 0.0001 makes the determinant vanish.

## Joint stopping

The score test uses the sum of pixel score products with the joint
Fisher step. The shared step is identical in each product. The norm
must be below 10⁻⁴. The largest absolute interior score divided by
its information diagonal's square root must also be below 2×10⁻⁹
locally and 2×10⁻⁶ for shared terms. A projected trial must recover at least
10⁻⁴ of the predicted first-order gain. A change and predicted gain within four machine
epsilons of the deviance after exhausting the line search has a separate round-off
label. A rejected search without that evidence, cancellation or an
exhausted iteration budget returns no covariance.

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

At each level refit the full map within one cumulative iteration
budget. Accept the finer result only with unchanged active bounds
and every shift at most 0.1 of its finer standard error. Level three
is the last comparison. The sensitivity check concerns individual
density directions at the initial grid. It cannot certify the absence
of separation in arbitrary combinations of columns.

## Joint count report

Two pixels have two usable bins each. Each pixel fits its own density
and the map fits one common baseline slope. The joint deviance sums the
pixel contributions. Its denominator is 4 − 2 − 1 = 1 even with both
densities at their upper bounds. A masked pixel has no entry. An
excluded pixel has a reason and contributes no observations.

The covariance of a pixel equals its local inverse information plus
the shared covariance projected through its loading. An active column
has no error. Errors assume independent Poisson observations, fixed
calibration and incident shape. Pixel replay restores the union grid,
pooled rates and recorded pixel exclusions using the archived calibration,
isotope inputs and count arms. No iteration budget is needed.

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
