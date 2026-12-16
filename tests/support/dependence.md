# Count dependence controls

For influences 2, −1, missing, 4, −3, 2 the unscaled lag products are
−20 and 4. The missing position contributes zero and stays in place.
Multiplying by a dense matrix with diagonals 1, 2/3 and 1/3 gives
the variance before the finite-sample adjustment. Reversing the input
preserves the result. Two fitted coefficients and five included bins
give a variance multiplier of 5/3.

A single informative position gives one effective bin. With three
equally informative positions, six included pixel-bin pairs and two
interior parameters, the effective count is three and the variance
multiplier is (3/2)(5/4). The count measures concentration of expected
information. It does not measure the number of independent bins.

## Region score and expected information

Use exposure ratio two, cross section two barns, 100 open counts per bin
and sample counts 70, 80, 90, 80. The fitted sample/open ratio is 0.8.
The density score per bin is −2(S − 80)/1.8 and the fitted information
is 4(720)(0.8)/1.8². The influence vector is (1, 0, −1, 0)/64. The
lag-two product is −1/4096 and the adjusted standard error is 1/48.
Four informative positions at 0, 1, 3 and 4 give two adjacent pairs
and one pair two bins apart. Centres at 100.5, 101.5, 103 and 106 µs
give separations of 2.5 and 4.5 µs at lag two.
The effective bin count is 720²/(170² + 180² + 190² + 180²).

The robust column uses the same final grid, projected means and free
coordinates as the fitted covariance. It measures sensitivity to
dependence between counts. Fixed and active targets have no two-sided
error. The other coordinates are conditional on any active limits.
A round-off fit remains provisional. The signed sum of influences
measures residual imbalance in units of the target. The two lag
products use unscaled influences. Missing positions retain their indices.

The high-deviance caution uses a display threshold of three conditional
standard deviations above the mean. A constant one-barn cross section
fits a common ratio. Equal open counts with sample ratios of 0.1 and 0.9
give systematic residuals on opposite sides of that fit.

## Flat-field diagnostic

A six-pixel row has alternating residuals ±(1, 1, −2, −2, 1, 1).
The five horizontal products sum to 2 and the mean matched sum of
squares is 11. The lag-one numerator reverses sign. Both pairs at
distance four agree. A common spectral line alone has zero residual
variance. Removing pixel 2 leaves three edges. Two 64-bin windows
with bin 3 removed have 124 adjacent time pairs.

Both arms use alternating 32-bin groups for opposite-fold gain
estimation and delete one original group for uncertainty, including
gain refitting. A block sum uses its own total gain and the intensity
of the larger selected field. Blocks align to the detector origin.
A whole-field block cannot test itself. Gradients, gain drift,
registration errors and finite-field centering can affect the
diagnostic. No resolved excess does not establish independence.

An eight-row, nine-column field contains one complete aligned eight-by-eight
block and one extra column to estimate intensity against. Removing an
interior time position deletes two of 127 consecutive pairs. The extra
column cannot contribute a second block. A larger block has no support.

## Reading regional errors

The summary follows the estimate order. A single included bin gives
no two-lag pairs. A round-off termination carries the signed score
imbalance, even when no two-lag error is available. The paired count
record identifies its projected score, method, version and excluded
positions. The parent report supplies the region, measured axis,
calibration, flux, fit settings, bounds, observations and grid.

Transmission has no count scores. A saved fit without a sensitivity
record retains its original nominal errors. Neither case supplies a
robust error. The two columns use the same units as the estimate.

## Regional simulation

Build the counts library test executable in release mode. Give its path
to `python tests/_region_dependence.py`. Select one job with `--cell`
and an index from 0 through 74. Each job uses 1,500 independent trials.
A short run with `--trials 1` exercises the wiring only.

The five spectra have 16, 64, 64, 1024 and 3072 equally spaced positions.
The first two use an unbounded density and log amplitude with a total
expected open count of 3, 30 or 300 per bin. The others sum 64 pixels
at those intensities per pixel. Their synthetic optical depth is
0.08 + d w / (x² + w²), with half-span and depth (7,8), (6,2) and
(12,5). The width w is the exponential of a fitted log width. This
is a controlled analytic response, independent of measured calibration.
The truth has density and amplitude one, a flat baseline, unit width,
zero additive floor and exposure ratio six. The bounded fits estimate a
quadratic log baseline, density, log width and floor. The two separate
fit targets are density and log width.

The spatial law allocates 0.15 of the intensity to each overlapping
two-by-two patch. An eight-by-eight field includes four corner, 28
edge and 49 interior patch origins, with multiplicities 1, 2 and 4.
The temporal law transfers 0.0385 times the lesser intensity to each
directed diagonal link. The summed links have 98 double contributions
and 56 singles per adjacent pair, plus four unmatched corner contributions
at each endpoint. Compound events use independent Poisson means 0.4
and 0.3 times the event rate with multiplicities one and two.

For the fitted log ratio, multiply the conditional score by the design
and the inverse of its weighted cross product on the fitted face.
Convolve each resulting row with three ones, including the two end
windows. Multiply its squared norm by B/(3(B−q)). On well-conditioned
cases compare errors to relative tolerance 10⁻¹⁰ with an absolute
rounding allowance from the norms of the loading and score. Compare
paired coverage within three trial standard errors plus 0.002.
The output retains all denominators, failure reasons, unavailable
targets, conditional and provisional counts. The 0.9545 ± 0.02 band
is reported separately from arithmetic agreement.
