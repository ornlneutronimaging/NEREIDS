| Quantity | Default from 0.4.0 | Was |
|---|---|---|
| Counts exposure | Supply both proton charges or the sample-to-open-beam ratio, including 1 for equal exposures | Equal if omitted |
| Counts response weighting | Measured open rate, pooled across mapped pixels | — |
| Iteration limit | Transmission 500, counts 200 | — |
| Counts convergence | Fisher-scaled score norm ≤ 1e-4. A full step at deviance round-off before this test passes returns `roundoff`. | — |
| Transmission convergence | The statistical test requires a predicted change in chi-square within 1e-8 times local residual variance. Its loss limit is the smaller of that threshold and 1e-4 in chi-square (5e-5 in half chi-square), plus rounding. A larger overshoot requires a shorter downhill trial with gain within rounding. The small-step test requires each free displacement ≤ √ε × max(1, absolute parameter value), absolute predicted change ≤ 5e-5 in half chi-square and loss within 64 times the sum of the rounding estimate and machine epsilon times trial cost. Each test must satisfy its own loss limit. | — |
| Stalled search | Both paths can return `roundoff` with estimates and covariance when the remaining gain is at most 5e-5 in half the statistic and the trial passes the validity and loss checks. This does not count as convergence. | — |
| Free-gas effective temperature | for fits, maps and calibration, supply a value in K, fixed unless varied, with free bounds [1 K, none]. If a free temperature ends at or within one standard error of its lower limit, the fit retries once from 293.6 K within the supplied bounds using the remaining iterations and keeps the retry only if it fits the data better. | 0.3.0 fixed 296 K on the desktop and 293.6 K in Python |
| Density | free, start 1e-3 atoms/barn, bounds [none, none]. Negative estimates can reflect noise near zero or a poor fit. Select ≥ 0 in Analyze with Expert enabled to impose a zero lower bound. | lower 0 |
| Normalization | amplitude free in [0.5, 1.5]; slope terms fixed at 0 unless "baseline" is on, then ±0.05 | GUI and Python fixed at 1 |
| Background | fixed at 0; each term freed individually | GUI froze D and F and tied the rest to the amplitude |
| Time origin and flight path in a fit | fixed | same |
| Calibration | The desktop uses the drawn regions or, if none, the selected pixel. Time origin free within ±10 µs of the entered value; flight path within ±5 %; pulse family as chosen with its documented bounds; enter reference free-gas effective temperature and each density separately and hold them fixed | GUI only |
| Gaussian calibration | timing width [0, 20] µs, path width and decay time held | — |
| Tabulated calibration | scale [0.1, 10], exponent [-1, 1] | — |
| Moderator calibration | The desktop holds the entered shape unless **Also fit the pulse shape** is selected. Python and MCP free all six by default unless geometry parameters or free shape parameters are specified explicitly. When fitted, prompt slope ≥ 0, intercept ≥ 0, positive prompt rate throughout the grid, storage rate positive, fraction [0, 1], burst σ ≥ 0 µs, channel FWHM ≥ 0 µs | — |
| Moderator grid | 0.001 to 1000 eV, 64 energies, 600 delay samples, omission limit 1e-6 | — |
| Resolution | required for fits, maps and calibration. Select None for no broadening | GUI starts with no selection |
| Predictions and detectability | default 293.6 K for `forward_model` and `trace_detectability`. Choose an instrument response, including `resolution="none"` for no instrument broadening. | none unless chosen |
| Flight path, time origin | no default; supply both for measured times, broadening, calibration or an energy-scale fit | 25 m in places |
| Uncertainty of pre-normalized transmission | must be supplied, or the user chooses "unweighted", in which case reported errors are scaled by the residual standard deviation and labelled so | GUI 1.0, MCP 0.01 |
| Degrees of freedom | Included bins minus all parameters declared free, floored at zero. Counts use informative bin pairs. | Transmission subtracted only sensitive interior parameters |
| Errors at bounds | A fitted parameter at either bound has no standard error. Remaining errors condition on its fitted value. Unweighted transmission scales covariance by the reported reduced chi-square. | Transmission used the interior count for scaling |
| Region transmission | Sum both count arms before normalization. Without counts, warn about unchecked low-count bias when averaging multiple pixel transmissions. | Map nuisance fits averaged pixel transmissions |
| Dead and hot pixels | detected and declared masks combined and applied in every front end | MCP never applied them |
| Fit window mask | a bin is in the window if the energy of its time on the scale in use is inside it | two rules |
| Reported energy scale | absolute time origin and flight path | GUI reported offset and ratio |
