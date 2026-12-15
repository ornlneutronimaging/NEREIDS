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
