| Quantity | Default from 0.4.0 | Was |
|---|---|---|
| Counts exposure | Supply both proton charges or the sample-to-open-beam ratio, including 1 for equal exposures | Equal if omitted |
| Counts response weighting | Measured open rate, pooled across mapped pixels | — |
| Iteration limit | Transmission 500, counts 200 | — |
| Counts convergence | Fisher-scaled score norm ≤ 1e-4. At deviance round-off the full Fisher-scaled step must meet the relative tolerance √ε or, for interior steps without a curvature correction, be within √ε of one conditional standard error. Stopping there before the score test passes returns `roundoff`. | — |
| Transmission convergence | Predicted reduction within 1e-8 times local residual variance, or each displacement ≤ √ε × max(1, absolute parameter value) with absolute predicted change ≤ 5e-5 in half chi-square. A statistical stop limits loss to its threshold or 5e-5 in half chi-square, whichever is smaller, plus rounding. A larger overshoot requires a shorter downhill trial with gain within rounding. | — |
| Stalled search | Both paths can return `roundoff` with estimates and covariance when the remaining gain is at most 5e-5 in half the statistic and the trial passes the validity and loss checks. This does not count as convergence. | — |
| Free-gas effective temperature | supply a value in K, fixed unless varied, with free bounds [1 K, none] | 296 K in the 0.3.0 GUI and early pre-release GUIs, 293.6 K in the 0.3.0 Python bindings and later pre-release GUIs |
| Density | free, start 1e-3 atoms/barn, bounds [none, none]. Negative estimates can reflect noise near zero or a poor fit. Select ≥ 0 in Analyze with Expert enabled to impose a zero lower bound. | lower 0 |
| Bound source | Free parameters record policy or user limits. Reports name terms held by a default bound. Other standard errors are conditional on the active bounds. | Source unknown |
| Normalization | amplitude free in [0.5, 1.5]; slope terms fixed at 0 unless "baseline" is on, then ±0.05 | GUI and Python fixed at 1 |
| Background | fixed at 0; each term freed individually | GUI froze D and F and tied the rest to the amplitude |
| Time origin and flight path in a fit | fixed | same |
| Calibration | time origin free within ±10 µs of the entered value; flight path within ±5 %; pulse family as chosen with its documented bounds; enter reference free-gas effective temperature and each density separately and hold them fixed | GUI only |
| Gaussian calibration | timing width [0, 20] µs, path width and decay time held | — |
| Tabulated calibration | scale [0.1, 10], exponent [-1, 1] | — |
| Moderator calibration | prompt slope ≥ 0, intercept ≥ 0, positive prompt rate throughout the grid, storage rate positive, fraction [0, 1], burst σ ≥ 0 µs, channel FWHM ≥ 0 µs | — |
| Moderator grid | 0.001 to 1000 eV, 64 energies, 600 delay samples, omission limit 1e-6 | — |
| Resolution | required for fits, maps and calibration. Select None for no broadening | GUI starts with no selection |
| Predictions and detectability | choose an instrument response, including None for no broadening | none unless chosen |
| Flight path, time origin | no default; supply both for measured times, broadening, calibration or an energy-scale fit | 25 m in places |
| Uncertainty of pre-normalized transmission | must be supplied, or the user chooses "unweighted", in which case errors use the residual variance. Transmission weights cannot be checked against the original counts. | GUI 1.0, MCP 0.01 |
| Degrees of freedom | Included bins minus all parameters declared free, floored at zero. Counts use informative bin pairs. | Transmission subtracted only sensitive interior parameters |
| Errors at bounds | A fitted parameter at either bound has no standard error. Remaining errors condition on its fitted value. Unweighted transmission scales covariance by the reported reduced chi-square. | Transmission used the interior count for scaling |
| Reduced fit statistic | For transmission with supplied Gaussian errors and n positive degrees of freedom, reduced χ² has approximate reference 1 ± √(2/n). Counts fits show deviance and degrees of freedom. | Ratings at 2 and 5 |
| Region transmission | Fit paired counts with the counts likelihood. For display, normalize the summed arms. For supplied transmissions, warn about unchecked low-count bias when averaging multiple pixels. | Map nuisance fits averaged pixel transmissions |
| Dead and hot pixels | detected and declared masks combined and applied in every front end | MCP never applied them |
| Fit window mask | a bin is in the window if the energy of its time on the scale in use is inside it | two rules |
| Reported energy scale | absolute time origin and flight path | GUI reported offset and ratio |
