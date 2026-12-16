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
