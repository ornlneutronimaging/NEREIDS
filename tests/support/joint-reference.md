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
The matrix with rows (1, 2) and (2, 4) has rank one even when there are
two observations. Rank is a property of columns on included bins.

An absent pixel is masked. The pairs (0, 80) and (100, 0) together
identify one density even though each has only one populated arm.
Masking the second removes the finite maximum for a signed density.
Keep one-arm pixels in the joint likelihood. With a fitted detector
scale even a zero pair contributes the negative template to the score.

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

## Working observations

For mean μ greater than zero the Poisson row is the projected derivative
divided by √μ, followed by (y−μ)/√μ. At y = 13, μ = 4 and derivative 3
this gives [1.5, 4.5]. At zero profiled beam with background mean 200
in each arm, each detector column has its own row of length √200.
Only the reference check forms products of derivative columns.

## Orthogonal reduction

For rows (3,0), (4,2), (0,1) with responses 6,6,−1 the solution is
(2,−1). The covariance has diagonal (5,25) and off-diagonal −8,
all divided by 61. A single projected column of norm 10⁻¹³ from
4,000 unit-scaled rows lies below the 4,000 ε rank threshold.
Scale each column before projection so a negligible remainder
cannot supply its own unit of comparison.

## Local and shared rank

At constant cross section 2 and amplitude 1.3 the amplitude derivative
equals −1/2.6 times the density derivative. Additional counts and copies
cannot separate them. A shared column with independent length 0.001
has variance 10⁶ after elimination. Four unit columns orthogonal to the
local span yield variance 1/4096 over 4096 pixels, regardless of correlation
within that span. If two local columns coincide, neither coefficient is
separately determined. Retain the span and the shared residual rows.

## Constrained covariance and mixed summaries

For each of two pixels take local columns (2,0,0), (0,3,0) and
shared column (1,−1,√2). Observations (3,2,√2) put every coefficient
at one and the projected norm at √30. The dense covariance entries
for first local and shared are 5/16, −1/8 and 1/4. Their sum has
variance 5/16 and their difference 13/16. Constraining the first local
coefficient reduces the shared variance from 1/4 to 1/5.

## Active set

Releasing one term with all other face constraints unchanged gives
the predicted move divided by its conditional standard error. Use
10⁻⁶ on this scale both for proximity and inward motion. In 10,000
pixels with local column (1,0), shared column (1,10⁻⁵) and residual
(−1.9×10⁻⁹,1.9×10⁻⁴), the raw shared score is zero. Projection leaves
a standardized shared move of 0.019. For correlation r = 1−10⁻¹⁵
and scores (1.9×10⁻⁹,0), the inward move of the first term is
1.9×10⁻⁹/√(1−r²) standard errors.

## Termination and ascent

In the local quadratic model the Euclidean norm of the projected
working residual is the maximum predicted move of a linear contrast
in units of its error. Stationary requires at most 10⁻⁶. This criterion
alone cannot rule out a stationary saddle of the nonlinear likelihood.

At residual 2×10⁻⁶ and unit slope the full step removes the error.
With slope two the residual changes sign without contracting and a
half step removes the error. A unit step at 10²⁰ leaves the represented
value unchanged. Only the latter condition above tolerance permits
Roundoff.

## Incident rates

The exposure ratio is common across a map. Pool the open counts
per contributing pixel and divide by the time width. For complementary
masks on the first two bins and 100 counts per microsecond in both
pixels the three rates are all 100. A zero-count detector arm with
a template of three counts on each of two included bins contributes
a score of −6 with respect to its scale.

## Grid and mask decisions

For constant cross section 2, exposure ratio 2 and sample-to-open
ratios 0.8 and 2.4 the two densities are −log(0.4)/2 and −log(1.2)/2.
Complementary masks leave both results unchanged. An invalid baseline
in the last bin matters only to pixels that include it. A failed fit
retains the detector index and mask reasons. Grid shifts compare
stationary solutions on successive levels, excluding unidentified
directions from the standardized differences.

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
of 1000 per arm. Its beam maximum is zero and its local columns have no information. Retain its likelihood.
The other spectra have zero detector backgrounds.

## Detector and empty-arm controls

Subtract detector means ten and twenty from counts 100 and 80.
For two identical bins the density is log(3)/2 and its variance
is (100/90² + 80/60²)/8. In a separate two-bin model the cross
sections are zero and two. The bright counts (100,100) and (100,80)
give shared amplitude 0.5. Adding a pixel with samples ten in both
bins and zero open counts puts its density on zero. The common
amplitude is then 120/200 = 0.6 and bright density log(0.6/0.4)/2.

## Thermal joint fits

Generate thermal.jsonl with tests/_joint_thermal.py using rounded
expectations at 10⁸ open counts per bin. Both capture widths exercise
shared and individual amplitudes, common and per-pixel temperatures,
and fully local fits. The deeper line includes an additive floor.
The thermal cases require at least two refinement levels and compare
changes at 10⁻⁶ standard errors. The low-count cases use 0.1.

Generate the masked count pairs with tests/_joint_mask.py. The timing
density is proportional to exp(−Δt²) for Δt in microseconds. Integrate
its exact detector-bin mass against piecewise-linear incident flux and
log-energy baseline using 24-point Gauss–Legendre panels. The two
masks overlap on four bins. Each density must agree with the generating
value to 2×10⁻⁷ atoms/barn.

## Conditional local steps

At the proposed shared settings compare the local gain to the weighted
quadratic prediction. A gain below one quarter doubles the pixel penalty.
A gain above three quarters divides it by four, rounding values at or
below machine epsilon to zero. The initial positive penalty is twice
the gain shortfall divided by the squared displacement scaled by column
norms, limited to [√ε, 1]. Unresolved predictions and invalid intermediate
model rates leave it unchanged.

The extra rows affect the direction only. Bounds, the decrement and the
reported covariance use undamped factors. The final step counts pixels
with a positive penalty on an identifiable free local column and records
the largest penalty used. On two unit-curvature pixels with shared targets
0 and 4, a common displacement to 2 can lower one pixel’s likelihood
even when its local step is exact. Neither pixel needs damping.

## Empty arms

Take the attenuation limit at each positive cross section before
integration. An opaque sample retains the floor and insensitive nodes.
For 100 open counts and no sample counts a finite ratio r contributes
100 ln(1+r) to the half deviance without detector backgrounds. A fixed
sample detector mean adds that mean. With an empty open arm and
unbounded transmission the incident rate tends to zero and the
profiled sample mean is the larger of its count and its detector floor.

Generate edge.jsonl with tests/_joint_coverage.py. The dimmest quarter
has 0.01 expected open counts per bin. With a stated lower density of
zero and no upper bound, empty open arms reach the lower bound and
empty samples have no finite estimate. A contrast including an
unidentified density has no reported variance.

## Joint count record

Each local term records a finite estimate or an explicit reason it cannot
be determined. Record the sum of per-pixel deviances, the number of
informative bins minus every declared free term, the undamped decrement
and the number and maximum penalty of damped pixels on the last step.
A nonpositive degree count does not define a reduced deviance.

## Bound and identification diagnostics

A term whose standard error with all faces released exceeds its entire
allowed range is listed as undetermined by the data. The reported
uncertainties retain the active faces and carry a conditional flag.
The pixel indices and counts distinguish a local bound, either missing
arm and an empty pair. A linear combination needs a determined estimate
for every named pixel. Its variance includes the shared covariance.
For two independent conditional variances of 2, loadings 2 and −1 and
shared variance 4, the average has variance 2 and the difference 40.

## Portable joint record

The versioned record validates roles, indices, masks, geometry, the
termination test and covariance dimensions. Signed degrees of freedom
are the sum of included pixel bins minus all local and shared free
parameters. Replay uses the stored parameters, flux, grid and masks.
A missing local estimate prevents replay of that pixel.

## Stored map planes

The optional versioned joint payload is a compressed UTF-8 JSON byte
dataset. An absent payload leaves the independent result intact.
Portable floating-point planes encode missing values as null and
infinities as signed strings. A missing density retains its explicit
reason in the joint record, independently of the display plane.

## Derivative test for a trial step

For a decrement up to 0.001, the mean of the two directional scores
must reach 0.0001 of the initial directional score and the trial
decrement must decrease. The derivative inequality is the
maximization form of the first inequality in Hager and Zhang,
[SIAM J. Optim. 16 (2005), 170–192, Eq. 4.1](https://people.clas.ufl.edu/hager/files/cg_descent.pdf).
The contraction test is an additional requirement.

At that scale Armijo can still decide if the quadratic gain for the
actual displacement exceeds four times the Euclidean norm of the
per-observation sums of |1 − y/μ| ulp(μ) at both endpoints. A
structural zero contributes zero. Larger decrements use Armijo.
An archive without step history has an unknown acceptance history.

For two observations of 10100, take means 10000 + 1.000003x and
10000 − x. At x = 0.00014999955 the gain from zero is
2.2274933175e−12 by 55-digit evaluation of 10100 ln(μ₁μ₂/10⁸)
− (μ₁ + μ₂ − 20000). Adding and subtracting 2²⁴ around the first
mean reverses its computed sign. An endpoint score of −6e−6 against
an initial 2e−6 fails even if the decrement contracts. With initial
score 2×10⁻⁶ and curvature ¼, changing the information from one to
¼ at the first trial increases the decrement to 3×10⁻⁶ even though
the likelihood rises. Armijo accepts that step.


With score 2×10⁻⁶ − 0.35x and unit information, the decrement falls
by 35% twice, to 8.45×10⁻⁷. A positive mean directional score and
strict decrease suffice even when the likelihood gains round to zero.
If the directional score is unchanged, the decrement does not contract
and the predicted gain cannot be resolved, the fit stops immediately
with NoProgressAtResolution. A reversal of the score permits shortening.

## Paired Poisson coverage

Run `python tests/_joint_coverage.py --coverage` to emit the density
truths and paired count arrays for 16 maps of eight pixels. The generator
uses independent Poisson arms with 30 expected open counts per bin and
seeds 78421 through 78436. It uses a common amplitude, fixed 293.6 K,
reference energy 50 eV and a uniform incident spectrum. Density varies
uniformly within 30% of 0.00035 atoms/barn and has a stated zero lower
bound. Each map is fit with slopes fixed at 0.02 and −0.02, then
estimated within [−0.05, 0.05] on the same draws.

The fixed-slope control checks 64–110 out of 128 within one error,
at least 109 within two, and absolute mean standardized bias below
0.4. The limits allow for the small sample and common amplitude.
The weak case checks identification, at least 12 maps on bounds and
the conditional labels. Neither test establishes calibration.

For larger experiments `NEREIDS_JOINT_DRAWS` names a JSON lines file
of arrays [saturated, role, fit slopes, sample, open]. D shares amplitude,
E fits amplitude locally and T shares amplitude with local temperature.
The saturation case shares a floor. The control role holds temperature
fixed. Each output includes the stop or failure so nonstationary fits
can be tabulated separately.

## Projected rank

For pixel p, the projection uncertainty of shared column j is bounded
numerically by rows × machine epsilon × κ∞(R) × column norm. R is the
independent, equilibrated local triangle. Combine these contributions
in quadrature because pixels occupy disjoint row blocks. Compare each
shared pivot in original units with its own combined uncertainty.
The final QR also applies its triangle-sized rounding test.
A component of a local dependence below the relative projection
uncertainty in equilibrated coordinates carries no evidence of coupling.

The rotated four-row columns span two directions. Projecting the second
direction must leave zero. For the large-map control each pixel supplies
an independent residual of five, hence variance 1/(4096 × 25).

## Nonzero displacements on fixed faces

Each active displacement is subtracted from the working residual
through its Jacobian column. Add it back to the solution before
evaluating the predicted gain on the original rows.
In the two-pixel control the equations are x + a − 2b = 5,
2a + b = 2 and b = 4 in each pixel. Fixing a = 1 gives b = 2
and x = 8. The residual sum of squares falls from 90 to 16.
The shared variance of b is 1/4. The contrast x − 2b uses just
the first observation of that pixel, with variance one.

## Box-constrained scoring

Stark and Parker, Computational Statistics 10 (1995), 129–141,
describe the bounded-variable least-squares active-set method.
The map uses the pixel and shared QR factors on each free set.
Move from the feasible displacement to the first blocking face.
Release a face on an inward multiplier exceeding the absolute
round-off scale of its dot products. An iteration limit of ten
times the number of variables plus one fails explicitly.
Backtracking scales the whole displacement. Damping uses its own
constrained solve and does not determine the stopping decrement.

An independent test enumerates every lower, upper and interior
assignment on 64 correlated three-variable examples. Each free
system uses a dense information inverse only in the reference.
On the nearly opposite pair in the three-bound example, equal
inward displacements of 900000 gain 0.81 in log likelihood.

## Final displacement

The stopping test uses the undamped bounded gain. When it passes,
apply the candidate displacement, check the decrement again and
evaluate deviance and conditional covariance there. The active set
comes from the displacement to that point. A terminal update is
part of the stationarity evaluation and consumes no line search.
A larger final decrement requires ordinary step acceptance.

## Empty arms and density support

For an empty sample or open arm a finite density limit is informative
only if the endpoint retains incident intensity and a nonzero weighted
density derivative in an included bin. A divergent sample-to-open
ratio from a different group removes that bin from the test.
A flat direction has neither an estimate nor an active constraint.

With open counts 100, 100 and sample counts 80, 100, a sample
template 0, 10 fits exactly at scale two and ratio 0.8. At exposure
two and cross section two the density is −ln(0.4)/2.
The separate empty-arm controls include bins in which the detector
background alone accounts for the entire observed arm.

### Zero means

A zero observation contributes the mean to the negative log likelihood.
At zero mean the step retains that linear cost and carries no quadratic row
from this arm. A positive observation still requires a positive mean.
The free displacement receives the covariance action on the negative cost
gradient, including both local and shared coordinates. The gain and active
multipliers include the same cost.

For a floor B the two contributing bins have odds 2(1+B) and 2B. Their
combined score is 425/(1+B) − 525/(1.5+B) − 30/(0.5+B), zero at B = 1/4.
The remaining odds 1.5 give a density of ln(2)/2. An opaque pixel alone
with 200 open counts has score −400 at zero floor and zero bounded gain.

### Feasible zero means

Each zero mean contributes a half-space a·d ≥ 0 on a scoring step d.
A blocking plane removes the normal component of a trial step. Multipliers
are checked after the box and mean constraints are jointly feasible.
The report lists pixels with active mean constraints and marks the remaining
errors conditional. A dependent constraint with no resolvable normal
variance can stop the solve.

For identity curvature and target (−2, −1, −1), both adjacent sums must
be nonnegative. Projection onto the line (t, −t, t) gives t = −2/3,
twice the gain 4/3 and diagonal entries 1/3 in the step projection. An axis confined solely
by a zero mean has zero feasible gain and no symmetric error.

### Curvature at a stationary point

Central score differences at two spacings estimate observed curvature.
The error estimate includes summation roundoff, the difference between
the estimates divided by three (one for an inward difference), and mixed
partial disagreement. Eliminate positive local pivots, propagating those
errors, before testing the shared block. A resolved negative direction
rejects the point. Unresolved signs, missing directions and active mean
constraints leave the maximum unverified. Test zero multipliers with
the free terms. A single inward restriction leaves one of the two
signs of any direction feasible. With several weak limits, a negative
direction on the extended space alone is inconclusive. Test each
limit with the free terms before withholding verification. None of
the labels excludes a better separate maximum. Expected information still supplies the errors.

At x = 0 the means 2+x² and 1+x with counts 4 and 1 give zero score,
unit expected information and observed curvature −1. The same rejection
applies at a lower bound of zero. Near stationarity a score test can
accept a small likelihood loss (8.33 × 10⁻⁹ in the cubic example).

### Joint covariance records

Read the same validation rules through a standalone report or its archive.
A fixed term has no fitted column. Missing and constrained terms have
zero rows and columns in the fitted covariance and zero loadings on
shared uncertainty. Test symmetry and positive semidefiniteness after
diagonal scaling. A singular covariance can represent a linear constraint.

### Map estimates

A joint map has one plane per pixel term, in role order. Shared and
fixed terms belong to the joint record. Read conditional status from
that record. Missing values use explicit states there and blank values
and errors in the planes. Each plane must agree with the joint record.

Pixel degrees of freedom count observations less local terms, clipped
at zero. Only the joint record subtracts the shared parameters. Weak
terms keep their values with determination code zero.

### Replay identity

The joint record names each start and limit, the evaluation and isotope
fractions, the effective moderator, instrument response, refinement tolerance
and iteration budget. A null limit denotes an unbounded side. Pixel records
include the fallback count for their own mask and fingerprints of the counts
and both detector templates. FNV-1a with 128 bits identifies input changes
without providing tamper protection. The fingerprints use little-endian
integer or floating-point bytes for detector data and JSON for evaluations.

Replay requires matching inputs. It takes the temperature and pooled flux
from the report. A record without input identity remains readable but
cannot verify a replay.

### Temperature and pixel uncertainty

A joint map accepts a common temperature or a fixed temperature.
Separate pixel temperatures are restricted to synthetic solver controls.
A pixel with flat response weighting records the fallback count for its
own mask, even when a different mask has fewer such bins.

Absence of a pixel error assessment means unevaluated. A withheld error
names the active terms that caused the decision. An unavailable error
records the reason. Neither state removes the estimate or conditional
covariance. A profile warning identifies the affected side and reason.
These assessments describe likelihood shape and sensitivity to limits.
They do not establish interval coverage.

For a zero sample count, 100 open counts and open background 10,
the fitted beam at ratio 2.2 is 100/3.2 − 10. With open background
100 the beam is zero. For an empty open arm, 80 sample counts, sample
background 7 and ratio 2, the beam is 80/3 − 7/2. A divergent ratio
lets the fitted sample mean reach 80 with zero beam.

### Curvature at a density limit

The map check uses the selected grid and the reported pixel limits.
A finite limit uses the count model at that density. An infinite
limit uses the corresponding profiled mean. A missing derivative
leaves its direction unresolved. Other directions can still disprove
a maximum.

For a Poisson mean of 2 + x² the Fisher information vanishes at zero.
The observed curvature of the loss is 2 − y, which is negative for
four counts and zero for two. At two lower limits with zero scores,
unit diagonal and mixed derivative −2, the inward direction (1, 1)
has curvature −2. With mixed derivative +2 the negative eigenvector
has opposite signs and is infeasible.

### Conditional damping near the maximum

At the proposed shared values, a pixel's predicted gain may fall below
the resolution of the likelihood difference. For a positive prediction,
the mean of the two endpoint scores dotted with the local displacement
can still justify reducing existing damping by a factor of four. This
requires more than three quarters of the predicted gain. Step acceptance
and termination still use the whole map.

For unit curvature, starting score 10⁻⁸ and displacement 10⁻⁸, the
endpoint score is zero and both gain calculations give 5 × 10⁻¹⁷.
With twice the curvature, the endpoint score is −10⁻⁸ and the gain
vanishes.

### Per-pixel reduction

An orthogonal transformation of the augmented pixel matrix preserves
the squared residual for every displacement, including displacements
restricted to a face. The triangle retains at most one row per column,
including the residual. The original observation count sets the rank
tolerance. Absolute score sums and column norms bound cancellation in
the rotated multipliers. Linear terms and the individual Poisson means
remain available for domain checks and likelihood differences.

For 32 copies of the rows (1, i mod 2, i) with i from 0 through 3,
the upper triangle of the exact cross product has rows (128, 64, 192),
(64, 128) and (448). With the intercept capped at 0.5 and both starts at
zero, the fitted slope is 1.5 with variance 1/64. The residual sum
of squares falls from 448 to 144.

### Parallel pixel evaluation

The worker count follows the fit control. Results enter the bound
solver and shared reduction in pixel order. With failures at indices
3 and 5, the first reported index is 3. A pair of unequal masks must
give identical serialized reports with one and two workers.

At a conditional center equal to the accepted trial the local
displacement is zero. At a center equal to the starting point the
initial score is available. Other centers require a model evaluation
at the proposed shared values and the starting local values.

### Likelihood change and mean storage

A current and a trial state each need two binary64 means per included
pixel-bin pair. Five selected positions across unequal masks require
160 bytes. A 160-byte limit permits caching and 159 bytes forces
recomputation. The default limit is 8 GiB. The requirement is independent
of the available memory, worker count and number of double-empty bins.

Only the mean arrays count against this limit. Observed counts come
from the input. Over the limit each worker profiles the current means
again while evaluating a trial and returns a scalar likelihood change.
Both modes reduce changes in pixel order. The two serialized reports
must agree byte for byte outside the cache record. The record stores
the required bytes, limit and decision. Older records may lack it.

### Damping, trial validity and replay

For a unit row with target one, adding a unit damping row with target
zero gives the interior minimum one half even when the undamped target
is the upper bound. For score 5 × 10⁻⁷ − 2x and expected information
one, the initial full trial from zero exceeds a domain ending at
4 × 10⁻⁷. The half trial has zero score.

Cancellation on the fourth poll interrupts a 100-pixel pass. With
12 quadratic pixels, poll 16 of verification falls inside the score
difference pass after the 12 current evaluations. A worker failure
takes precedence over any earlier invalid mean.

The input configuration allows 100 steps and a separate control allows
90. Replay checks the original configuration. The shared temperature
comes from the fitted vector. The sum of squared replay residuals gives
the stored deviance even when the fitted temperature differs from its
start by more than one kelvin.

### Inward curvature after profiling free terms

With one local and one shared variable, the symmetric matrix with
diagonal (0, 1) and cross term 2 has determinant −4. For unit diagonal
and cross term ±2 at two weak limits, the inward pair lowers the loss
when the cross term is negative at like limits or positive at opposite
limits. Adding 9 to the shared diagonal from another pixel makes the
matrix positive definite for either sign.

Eliminating a free variable of unit curvature coupled with coefficient
one to two lower limits changes their diagonal matrix 1.5 I into one
with diagonal 0.5 and cross term −1. The inward direction (1, 1) has
curvature −1. Missing current scores prevent a shared certificate but
leave tests of other pixels at fixed shared values valid.

### Independent predicted gain

For the unit row (1, 1) with target 4 and a linear mean x − y ≥ 0,
the unique minimizer in the positive quadrant is (2, 2). Both the
squared residual and the mean vanish. Twice the gain is 16. For
identity rows with targets 0.0001 and zero the gain norm is 0.0001.
Opposite mean constraints x ≥ 0 and −x ≥ 0 cannot both have positive
slack, so the interior check must decline verification.

The predictor and corrector use the augmented rectangular system from
[Nocedal and Wright, Numerical Optimization, second edition, algorithm
16.4](https://pages.mtu.edu/~struther/Courses/OLD/Other/LessOld/5630_11/NocedalAndWright/Chpt16.pdf#page=37).
For each normalized inequality with slack s and price y, eliminating
their changes adds the constraint row scaled by √(y/s). The gain uses
the original score and the quadratic rows without these additions.

### Reporting a missed direction

The stationarity threshold remains one millionth. At the final point
a separate bounded solve checks the undamped gain without changing
the estimate. A gain norm of 0.001 standard errors or more stops the
fit and names the moving terms. A smaller value is recorded. The
identity-row cases at 0.0001 and 0.001 distinguish the two results.

The gain check and the curvature label are independent. Failure of the
gain check to decide, including absence of a strictly feasible point,
leaves the optimum unverified. Older records have the same default.
The archive rejects a verified negative, nonfinite or excessive gain
and verification attached to a round-off stop. Neither check rules out
a better separate maximum.

### Information and numerical independence

For a column uncertainty δⱼ and triangular factor R, every perturbation
with column norms at most δⱼ obeys

    ‖E R⁻¹‖₂ ≤ Σ δⱼ ‖rowⱼ(R⁻¹)‖₂ = Σ δⱼ √Cⱼⱼ.

A sum below one certifies independence within that budget. The budget
is a first-order estimate. Each local column uses eight machine epsilons
per original row times its norm. A projected column includes that cost
times the scaled local triangular condition, summed in quadrature over
pixels. Sequential rotations act on the projected norm. Allow eight
epsilons per rotation, at most the shared dimension times the incoming
row count, plus the square of the dimension for the last factorization.
For accumulated allowance u the relative cost is u/(1 − u).

For columns (10¹⁶, 0) and (10¹⁶, r) the errors are approximately 1/r.
Both fit inside a box of width two at r = 20, but removing the second
entry costs less than the column budget. At r = 100000 the certificate
passes. Two identical columns constrain only their sum.

Compare marginal errors before fixing limits with the box width. For
an unbounded density use a change of ten in effective optical depth,
a factor exp(−10) in the transmitted signal. Use the largest absolute
log derivative of this signal across included bins. With constant
cross section two the derivative has magnitude two. At unit weight
a column of length one quarter has error four and reaches the threshold
at sensitivity 2.5. A vanishing signal derivative gives no density scale.

### Rank evidence in the archive

For column j the one-column error floor is 1/δⱼ in parameter units.
It is the smallest apparent standard error possible from a perturbation
of this column alone when its companions are exact and it lies in their
span. For one row of length one quarter the budget is 2ε. The floor is
1/(2ε) and the certificate ratio is 8ε.

The record carries a floor for each shared and local term in role order.
A null floor denotes an unrepresentable reciprocal. A missing or unit
or larger certificate ratio leaves that block uncertified. Its terms
must all carry the undetermined label. Error queries withhold the
affected uncertainties. Archives without any rank records retain their
original labels. Partial blocks, inconsistent widths and nonpositive
finite floors are invalid.

### Errors conditional on a zero mean

Each fitted term with a nonzero derivative in a zero expected count
retains its point estimate. Its individual error and any combination
giving it nonzero weight are unavailable for the reason “an expected
count is at zero”. This applies to local and shared terms, including
terms also at a box limit. The archive stores the affected pixels and
the reasons. It rejects nonzero covariance or loadings for a held term
and active means without an assessment.

Hold those terms fixed and factor the remaining columns again. In rows
(1, 0, 1), (0, 1, 0), (0, 0, 2) with an active zero mean depending on
the first two coordinates, the remaining column has squared norm five
and conditional variance 1/5. No errors survive if all terms enter
the mean, including a single derivative and diagonal systems with
scales (1, 0.001) or (10⁸, 1). The point and its gain are unchanged.

The gain check runs at stationarity. A suboptimal intermediate step can
still move the fit. A singular constraint or a step iteration limit
stops the fit. In a reduction of 65,536 copies of 2,000 rows, a missed
inward gain norm of 0.0001 falls below the reporting limit and remains
in the record. Large residual cancellation can leave the independent
optimum check undecided even on one pixel.

### Joint dependence sensitivity

For one weighted arm row let a and b be the local and shared derivatives
and z the residual. The shared influence per unit residual is
v = P(b + Rᵀa). A local weight w contributes wᵀCa in its own pixel,
and the shared response r = Σ Rᵀw contributes rᵀv in every pixel.
At each time position sum the influences times z before squaring.
For information sum squared derivatives instead. A first pixel pass
collects Σ vz and a triangle of the v rows for each bin. A second
replaces the shared-only squares for weighted pixels by joint squares.
The two preceding time positions suffice for the Bartlett window.

For two pixels with four unit local derivatives each, shared derivatives
(1,0,1,0) and (0,1,0,0), the information has diagonal (4,4,3) and
upper entries (0,2,1). Its inverse is the symmetric matrix with
diagonal (11,8,16) and upper entries (2,−8,−4), divided by 28.
The first pixel omits bin five and the second omits bin four. With
three interior terms the variance multiplier is (5/4)(7/5). Dense
multiplication with lag weights (1,2/3,1/3) checks both pixels, the
shared estimate, the arithmetic mean and their difference.

### Projected arm scores

At constant two-barn attenuation and exposure ratio two, both spectra have
sample to open ratio 0.8. Conditioning on pair totals gives information
proportional to those totals and density influence (0.8 open − sample)/640.
For sample counts (70,80,90,80) against 100 open per bin the influences are
(1,0,−1,0)/64. The second pixel doubles them. The first has effective bin
count 720²/(170²+180²+190²+180²). The finite-sample multiplier is
(4/3)(7/6). Thus the first robust error is √(7/6)/48. The mean scales it
by 1.5 and the difference by one. Independent Poisson errors of the two
pixels are equal, so their mean scales that error by 1/√2. Leaving only
the first two positions removes every lag-two pair. Truncating density at
0.2 puts both estimates at the upper limit. An active zero mean precludes
the robust error for local and shared targets.

### Paired patch and time controls

An 8 by 8 grid intersects 81 patches. Four contribute one pixel, 28 two
and 49 four. Each pixel gets four Poisson increments of mean 0.15 μ,
plus 0.4 μ independently. A pair across an edge shares two increments.
In the compound case a rate λ supplies independent ordinary and double
increments at rates 0.4 λ and 0.3 λ. Mean λ and variance 1.6 λ follow
from their jump sizes. Both arms use fresh increments.

For each patch, send a diagonal pair at one time to the opposite diagonal
one bin later, in both directions independently. Each link has rate 0.0385
times the smaller adjacent mean. Each pixel loses four incoming and four
outgoing rates from its independent component. At constant mean a neighbour
shares two links across that lag, a single pixel none. In units of the
pixel variance, the sum has variance 64(0.4) + 0.15(4+28·4+49·16)
plus 392 link rates from 98 diagonal pairs at two times counted twice.
The lag covariance is (98·4 + 56) link rates. The count controls divide
these moments by their known scales and use independent groups for
Monte Carlo uncertainty. Distant and lag-two covariances vanish.

The synthetic study uses the isolated 50 eV line with radiative width
0.45 eV, 64 equal time bins, uniform incident flux, sixfold sample exposure,
density 0.001 atoms/barn, amplitude 1.02, slopes 0.02 and −0.02, floor
0.01 and temperature 293.6 K. Reuse the same count cubes with shared and
per-pixel amplitude. An empty sample arm with a free floor at zero
provides no density error even for a requested one-pixel mean.

### Joint error study

Run `python tests/_joint_dependence.py EXE --smoke` with the release
counts library test executable. For full cells replace the last argument
with `--cell i` for i from 0 to 14 in law-major order, then increasing
open counts (3, 30, 300). Each of 1,500 fresh maps per cell is fitted
twice. Density, amplitude, temperature, two slopes and floor start at
truth. The two fitted slopes share bounds of ±0.05. The joint draw
uses 64 pixels and 64 time bins.

For frozen sample to open odds r and log-odds gradient D, conditioning on
the total gives score D(S−rO)/(1+r) and expected information
DDᵀ(S+O)r/(1+r)². Assemble one dense matrix on all interior coordinates.
For each target l solve Au=l. The projected scores uᵀg per bin yield
the full convolution with three ones, including both ends. Multiply its
squared norm by B(N−1)/[3(B−1)(N−q)]. Compare both errors and the inverse
concentration of the squared information contributions when the scaled
condition number times machine epsilon is at most 10⁻¹¹. Tolerance is
10⁻¹⁰ relative plus 64 machine epsilons times the largest reference value
of that quantity.

Report hits within two SEs over attempts and over available results.
Use per-map paired hit differences with a three-standard-error margin
plus 0.002. The separate scientific checks compare coverage with 95.45%
within two percentage points and the SD of standardized pixel-minus-mean
contrasts with 0.90–1.10. Fit failures and missing errors remain in the
attempt denominator. A successful numerical comparison implies no coverage
guarantee. The smoke run makes no coverage decision.
