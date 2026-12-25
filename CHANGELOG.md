# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/),
and this project adheres to [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Security

- Update `hdf5-metno` to 0.15.5 to fix a stack buffer overflow when reading HDF5 enum types ([RUSTSEC-2026-0719](https://rustsec.org/advisories/RUSTSEC-2026-0719.html)).

### Added

- `nereids_pipeline::thermometry::region` finds the pixels behind a foil alone from a
  sample and open-beam pair (`foil_region`, `foil_region_from_images`). `nereids.thermometry`
  finds its regions with it. The regions of the parity cases are the same, bit for bit. Each
  time bin's sum over its pixels is added in another order: for whole counts in float64, which
  every raw run holds, it is exact, and so the same, while it stays at or below 2^53. Above
  2^53, or for counts that are not whole, it can differ in its last digit, and a region with it
  where a time bin lies that close to a cut. Counts of another type are converted to float64
  before they are summed, 64 time bins at a time: `foil_region_of` finds the region of two runs
  read through a `Frames`, and Python's `foil_region` reads so every cube that is not an
  aligned float64 array, with the interpreter's lock held. No float64 copy of a cube is made;
  the region is that of the cube's float64 values.
- `nereids_pipeline::thermometry::pool` pools the counts of a region's pixels in a sample and
  open-beam pair, with the region's live fraction per bin (`pool`, `Pooled`, `Run`).
  `nereids.thermometry` pools with it; a refusal of the live fractions carries its text without
  the leading `Invalid parameter: ` or `Shape mismatch: `, and a charge ratio that is not finite
  and positive is refused when the counts are pooled.
- `nereids_pipeline::thermometry::reading` reads a foil's temperature from pooled counts with a
  calibrated instrument held (`read_pooled`, `settled_read`, `window`, `HeldInstrument`,
  `Reading`); `thermometry::foil::density_scale` scales a density by the element's linear
  expansion, tabulated in `nereids_core::materials::linear_expansion`.
  `nereids.thermometry.read_pooled` reads with them. The principal axes are those of the
  calibration's instrument covariance in sd units, its correlation matrix. Each is signed
  there, before its components are scaled by the sds, so that the first of its components
  within 1e-8, relative, of its largest in size is positive; `sigma_instrument_k` then does
  not depend on the sign a solver gives an axis. Axes of equal variance remain the solver's
  choice. A fit whose quantities are not the reading's is
  refused with ValueError, not RuntimeError, and so are a nearby flight path equal to the
  calibrated one, which raised ZeroDivisionError, and a flight path's sd that is negative or
  not finite. An instrument covariance is checked before its axes are found, and a reading
  refuses one with a variance that is infinite, a number off its diagonal that is not finite,
  two mirrored numbers further apart than 1e-8 of the product of their quantities' sd
  (`COVARIANCE_ASYMMETRY`), a quantity named twice, or an axis whose share is not finite. Each
  went to the solver as given: it reads the lower triangle, as a reading still does, so a
  number above the diagonal was not looked at, and a quantity named twice was moved twice. A
  name that is no instrument quantity is refused there with its text, before a read. An
  instrument moved along an axis must hold six finite numbers; `t0_us` was not looked at, and
  +inf passed as `alpha0`, `beta0` or `fwhm_squared_us2`. A covariance with a principal axis
  whose share of the variance is negative is refused before a read, in words that give the
  share and the quantities; the axis was left out and the others read. A share is negative
  when it lies below zero by more than 16 n ε of the largest of the n shares
  (`SHARE_ROUNDING`): the rounding of the correlation's entries moves a share by at most
  2 n ε, and the rest is left to the solver. A share nearer zero is rounding and its axis is
  left out, as before.
- `nereids_pipeline::thermometry::calibration` calibrates the instrument on the pooled counts
  of a reference foil (`calibrate_pooled`, `FoilCalibration`, `Rules`, `Settings`, `Progress`),
  with the zero-gap search in `thermometry::search` (`zero_gap`, `gap_line`, `flight_path_sd`)
  and the foil's isotopes, stated densities and lattice in `thermometry::foil` (`plan`, `Foil`).
  A calibration reports each step to a function given and, once a flag is set, stops at its
  next step, before that step's report and before another fit of the instrument. `nereids.thermometry.calibrate_pooled`
  calibrates with them, and an interrupt ends it at its next step. The search sums with the rounding of each addition carried and takes a
  corrected root of a sum of squares, as Python's `sum` and `math.hypot` do; a square is a
  product, where Python's `**` calls `pow`. A gap line's statistics can differ from the Python
  search's, by sizes whose cause was not traced: on 20,000 prepared searches its slope differed
  by 2 doubles at most, its scatter, slope sd and root sd
  by 3 parts in 10^13, and its curvature F by 1 part in 10^12 or, where the trials lie on a
  parabola and F is above 10^12, by up to 80 %; no line was called curved by one and not by
  the other. A fit whose quantities are not the calibration's
  is refused with ValueError, not RuntimeError, and a refusal of the free fit carries its text
  without the leading `Invalid parameter: `. The settings a calibration records are floats
  where a caller gave whole numbers, and a search start that is not finite and above 0 is
  refused. A foil's isotopes are named with the element's own symbol, so a foil given as `ta`
  holds `Ta-181` and its density follows the element's thermal expansion; it held `ta-181` and
  followed none. A calibration refuses a foil whose isotope is not named for its resonance
  data, and the search takes a reading whose gap or sd is not finite, or whose sd is below 0,
  as a trial that could not read.
- `nereids_pipeline::thermometry::runs` holds the rules on what a shell read of a raw run: the
  pulses with beam and the charge of a proton-charge log (`beam_charge`), the camera's shutters
  with those pulses as triggers (`exposed_shutters`), the charge ratio of a sample and
  open-beam run of the same bins and pixels (`charge_ratio`), a logged value's time-weighted
  mean over its run (`run_mean`, `NoMean`) and the spread of several means (`spread`).
  The crate `nereids-workflow` applies them to the runs it reads. Each sum is pairwise, in runs of at most 128 values with eight
  partial sums, which keeps the digits the Python rules gave, and each refusal keeps its text.
  Three inputs are refused that were taken. `exposed_shutters` refuses a shutter whose triggers
  are not a number, which it replaced by the beam's pulses, and a beam whose pulses or charge
  are not positive and finite. `charge_ratio` refuses a charge that is not positive and finite,
  where it divided the two as given. `region_shift` refuses two masks of different shapes,
  where it gave the difference of two detectors' centres; `read_temperature` refuses them
  before its reading.
- The crate `nereids-workflow` puts the steps of resonance thermometry from raw runs in order
  for every shell: `thermometry::pool`, `calibrate` and `read_temperature` read a run's logs
  and frames and an isotope's evaluation through a `Source` (`Files` for the disk and the ENDF
  cache), apply the core's rules and fits, and report each `Step`. The cancel flag is looked at
  before a step's report and after it, and before a calibration reads the foil thermocouples'
  logs: a call entered with the flag set reads and reports nothing, a flag set during a
  step's work lets no later step be reported, and one set in a report stops that step's work.
  A calibration's report of a trial's reading is the one that follows its work. A beamline
  that names fewer than two foil thermocouple logs is refused before a file is read where the
  reference temperature's sd is not given, in words that ask for `temperature_sd_k`; VENUS
  names four. A `Note` (a chunk held twice, an evaluation's ranges
  that are not evaluated, a reading's density pulled from its prior) is given to the caller
  when it is made, and Python warns of it there, so the warning comes where it did and
  outlives a later refusal: a reading's pulled density is noted at its central read, before
  the reads for the sd's other shares (`reading::Central`). Each of these warnings names the
  file of the caller of `pool`, `calibrate` or `read_temperature`, where those of a chunk held
  twice and of ranges that are not evaluated named `nereids/thermometry.py`. A pooled pair
  names the chunk whose counts were loaded, and a reading from raw runs carries the region
  found and its shift from the calibration's (`Reading::region`, `Reading::region_shift`).
  `nereids.thermometry.pool`, `calibrate` and `read_temperature` are wrappers over it, with
  their arguments, results, warnings, exception classes and texts as before, and
  `FOIL_THERMOCOUPLES`, `FLIGHT_PATH_M` and `LIBRARY` take their values from it. The rules of
  a calibration, its foil and the flight path's start are checked before a file is read, where
  they were checked after the runs were pooled. The start is given once: a calibration's
  options name it or leave it to the beamline (`CalibrateOptions::flight_path_m`, `None` for
  `Beamline::flight_path_m`), and the value used is the one checked; a region that is not a mask of (row, column) is refused before a file
  is read.
  The library is given once: `CalibrateOptions`, a calibration's settings, `HeldInstrument` and
  `calibrate_pooled` hold an `EndfLibrary` alone, and messages and records take its short name
  from `EndfLibrary::name` (`from_name` finds the library again). A reading's
  `nuclear_data_note` so names a library by its short name where a calibration's
  `defaults["library"]` was written in one of the four other spellings Python takes
  (`endf/b-viii.0`, `endf/b-viii.1`, `tendl-2023`, `cendl-3.2`); it repeated that spelling.
  `defaults["library"]` keeps the caller's string, and no function of `nereids.thermometry`
  takes a library.
  The foil is given once: the calibration at a nearby flight path that a reading holds
  (`reading::Nearby`) is that calibration's instrument numbers, why it does not fix them and
  the flight path's sd, and its read takes the foil, the library, the reading energy and the
  reference temperature of the held instrument. A calibration whose `nearby` was given
  another foil by hand is so read with its own foil at the nearby flight path, where its
  nearby's was read; every calibration NEREIDS makes holds one foil.
  `nereids_pipeline::thermometry::reading::readable` holds the checks of a reading before its
  fit and `runs::region_shift` a found region's shift from the calibration's. CI fails when
  `nereids-pipeline` depends on `nereids-io`, `nereids-workflow`, an HDF5 crate or `tiff`;
  `nereids-endf`, which keeps and downloads the evaluations, stays among its dependencies.
- `CountsMap.grid_spread` and `grid_bound` report the fitted patches' summed
  grid-change spread at their last fits and the bound a converged map holds it within.
- `nereids.thermometry.calibrate` holds the flight path by default where the
  reference foil, read as a sample, reads its own temperature, and refits t0
  and the pulse there (`flight_path_rule="zero_gap"`). A reading fits neutron
  energies below 44 eV; the calibration still fits below 200 eV.
  `flight_path_rule="fitted"` keeps the fitted flight path. Under the zero-gap
  rule the flight path's sd takes in the spread of the reference run's foil
  thermocouples, and each reading's `sigma_k` takes in the flight path's sd
  through the reading's own slope in the flight path.
  The calibration's sd of each quantity held with the flight path takes in
  the flight path's sd through that quantity's change between the kept and
  nearby trials; its instrument covariance holds the flight path.
- `Calibration.from_pulse_calibration_file(path, held=True)` reads a calibration
  with t0, the flight path and every pulse number known, for holding the
  instrument on a sample run.
- `calibrate_pulse` takes a foil whose temperature is known, as well as measured.
  A known temperature is held in the fit and written to the file without an sd.
- `nereids.thermometry`, a Python workflow for a foil's temperature from raw
  Timepix-1 runs. `calibrate` fits the instrument on a reference pair of a foil
  of known temperature, and `read_temperature` reads the temperature of a
  sample pair with that instrument held. `calibrate_pooled` and `read_pooled`
  take pooled counts. The pixels behind the foil alone are found from each pair
  unless a mask is given. A reading's `sigma_fit_k` is the fit's sd alone;
  its `sigma_k` adds, where available, the evaluation's resonance covariance,
  the calibration's instrument covariance and, under the zero-gap rule, the
  flight path's sd. Model uncertainty is not included.
  A calibration fit that ends with the pulse's storage fraction R on a bound
  is fitted again without the storage term, R 0 and β₀ held, and that fit is
  kept when its half count deviance, each run weighted with the first fit's
  dispersion, is at most ln 10 above the first's; the calibration then gives
  no sd for R and β₀.
- `CountsFit.half_deviances(other)` gives each region's open-beam and sample
  half count deviances without dispersion weights, outside the sample bins
  either fit leaves out.
- Bulk constants of the elements: `bulk_density`, `atomic_weight` and
  `foil_areal_density` (NIST Standard Reference Database 126, Table 1), and
  `debye_temperature`, tabulated for tantalum (Lynn, Trela and Meggers 2002).
  Python also gains `element_z`.
- `load_fits_run` with no chunk named loads a folder of several chunks when
  all hold the same frames and sidecars byte for byte: the first, sorted as
  text. `FitsRun` names the chunk read and its duplicates; Python raises a
  `UserWarning` naming them when no chunk was named. Chunks that differ are
  refused with their names. `fits_run_chunks` lists a folder's chunks. The
  GUI's raw Timepix-1 load takes such a folder without saying which chunk it
  read.
- Explicit first-hit acquisitions support temperature and coupled-density fits
  with a conditional-binomial likelihood. Raw Timepix-1 GUI and MCP fits now
  require complete per-run NeXus beam logs, known trigger counts, and shutter
  history. Spectra require a one-pixel ROI; maps require binning one. The caller
  must establish the constant-rate and independent-arrival assumptions.

- `counts_fit::expected_counts(measurement, calibration, beams, halvings)`
  returns the counts the count model of `fit_counts` expects in both runs of
  every region, live fractions included, without a fit: each `Value` takes its
  known, starting or measured value, and the regions' counts are not read.
  `beams` holds each region's `BeamSpline`, and `BeamSpline::new` builds one
  from its coefficients. With the measurement and calibration of a fit that
  held every quantity known, that fit's beams and its halvings, it returns
  that fit's predicted counts; a first-hit run gets its arrivals, before the
  first-hit response. Python: `expected_counts(measurement, calibration, beams)`, the
  `Beam` class, `RegionFit.beam`, and `fit_open_beam(time_edges_us,
  open_counts, calibration)` for the beam of an open-beam run.
- `Filter` on `Measurement::filter` puts a filter, such as a cadmium sheet,
  in the beam ahead of every region: both runs arrive multiplied by
  `exp(−N·Σ x·σ)`, `σ` each isotope's total cross section broadened by the
  free gas at the filter's temperature and `x` its share of the atoms. The
  counts fit holds the areal density `N` known, fits it or takes it measured
  and reports it as `CountsFit::filter_density`; its open-beam fits hold `N`
  at its start, and the filter's lines join the grid's fineness rule. Lines
  narrower than the beam curve can follow pin `N`. A filter isotope that no
  single evaluated resolved range holds over the broadened grid, or that a
  carried resonance covariance names, is refused. Python:
  `Measurement(filter=Filter(isotopes, areal_density, temperature_k))`.
- A counts-fit `Material` gains `excluded_ranges`, a list of `ExcludedRange`: energy
  ranges where an isotope's evaluated cross section is wrong, each with the
  evidence as its reason. `fit_counts`, `fit_map` and a pulse calibration
  leave out the sample run's bins that overlap a range at the fitted `t0`,
  flight path and pulse; `RegionFit.excluded_bins` lists them, and the pulse
  calibration file records the ranges. Nothing is left out unless stated.
  Python: `Material(excluded_ranges=[(low_ev, high_ev, reason)])`.
- Furnace scatter redistributes neutron counts across detector regions.
  With full coverage, the fit predicts the detector mean from the regions.
  A partial-detector fit with photon backgrounds takes independently
  measured detector-wide mean photon counts in both runs. Open pixels can
  measure the scatter fraction through `fit_counts`. Read the fraction from
  `CountsFit::scatter_fraction`. The fit rejects a simultaneous `Spread`.
  In Rust, `EnvironmentScatter::source` replaces `detector_mean` and takes a
  `ScatterSource`. In Python, use `EnvironmentScatter.full_detector` or pass
  `photon_mean` to `EnvironmentScatter`.
- A counts fit that does not converge says which rule ended it:
  `CountsFit::unconverged` holds the rule, such as "no step of the fitter
  lowers the objective" or "the fitter reached its step limit", and a pulse
  calibration's refusal quotes it. `PoissonResult::stop` is the fitter's
  rule, a `Stop`. Python has `CountsFit.unconverged`. At the step limit or
  with no step the rule names the quantities the fit was still moving, the
  decrease still predicted and the quantity with most of it left on its own,
  as in "the fitter reached its step limit, still moving time background A
  with a further decrease of 3.10e-2 predicted, 2.40e-5 at most by time
  background τ with the others held". With no step it gives the rise of the
  last trial step that could lower the objective beside the decrease predicted
  for it, and the quantity whose change in that step raised the objective most
  when made alone, which names the quantity the predicted counts jump in, and
  says so if the model gives other counts when asked again at the same
  quantities. For that quantity it gives the rise at half the change and at
  the opposite change, how many predicted counts the change moves, and the
  count it moves most. It counts the rejected trial steps that predicted an
  impossible count or that the model refused: `PoissonResult::moving`,
  `decrement`, `own` and `rejected`.
- Python `calibrate_pulse(measurement, calibration, path, foil, open_run,
  sample_run)` calibrates the pulse on a foil of measured density and
  temperature and writes the pulse calibration file that
  `Calibration.from_pulse_calibration_file` reads.
  `record_pulse_transfer(path, other_path)` tests its agreement with a second
  foil's calibration and records it when p is above 0.01.
- `nereids_io::fits_stack` loads one chunk of a single-shutter raw Timepix-1
  frame-mode run: its FITS counts, time-bin edges and shutter; given the
  pulses that carried beam, it limits the triggers to them. A last frame whose
  bin ends at the shutter's close is left out: in the VENUS runs of this kind
  it holds about 6× its neighbours' counts. Runs of several shutters are
  refused, since the fit's contiguous bins cannot yet skip the closed time. `nereids_pipeline::live` gives each
  pixel's live fraction in each bin, `1 − Σ_{j<k} C_j / S` in its shutter
  (Watanabe et al. 2017), and `counts_map::region_live` a region's. It takes its own
  `live::Shutter`, which holds the three fields of the loader's `fits_stack::Shutter`
  (`start_us`, `end_us`, `triggers`), and refuses with `PipelineError`. On run
  19383, each pixel's occupancy `1 − C/T` in the facility's corrected TIFFs,
  which also counts the bin's own `C`, equals `1 − L + C/S` within 9e-8.
  Python has `load_fits_run`, `live_fractions` and `region_live`, and MCP a
  `tpx1_fits` data kind that takes the pulses from each run's NeXus
  `proton_charge` log when given. The GUI's Load step has a Timepix-1 Raw tab
  whose runs carry their live fractions into the pixel and map fits; it does
  not rebin them, and a project holding them is saved linked and needs Load
  runs after reopening.
- The pulse's moderation rates follow `α = α₀·E^p_α + α₁` and
  `β = β₀·E^p_β + β₁` with the exponents fitted within 0–1 like the other
  pulse numbers (`Pulse.exponents`, `CountsFit.exponents`; Python
  `exponents=`). A known 1/2, the Python default, is the `√E` law of slowing
  down in an infinite medium; measured moderators give 0.34–0.48 (Hasemi et
  al. 2015; Yuan et al. 1997).
- A pulse calibration carries all eleven pulse numbers: `r_high`, the
  detector tail and the exponents are calibrated like the other six, and its
  file, format version 6, marks the ones the pulse lacks `absent`.
- `sammy_ta181_oracle` compares the pulse-folded Ta-181 transmission, a
  `fit_counts` temperature fit and a pulse calibration of the foil with a
  lattice with SAMMY at the VENUS bins.
- R-Matrix Limited (LRF=7) ranges in the Reich-Moore form (KRM=3) are
  evaluated: neutron, eliminated-capture, neutral exit (such as inelastic)
  and charged-particle exit channels, the last with Coulomb penetrabilities
  and shift factors; shift factors on open channels; and logarithmic
  background R-functions (LBK=2). All 16 LRF=7 evaluations of ENDF/B-VIII.1
  (W-182/183/184/186, Fe-54, Fe-57, Si-28/29/30, Rh-103, Cu-63, Cu-65, V-51,
  Sr-88, Cl-35, Ca-40) load and match SAMRML and SAMMY within 1e-6 of the
  total. Fission channels in LRF=7 are still refused, by name.
- Cross sections gain `reaction`, particle reactions other than elastic
  scattering, capture and fission; Python's `cross_sections` dict has the key.
- MCP single_spectrum results return each region's timing offset, background
  terms, gamma transmission and overdispersions, and the fit's spread share;
  density-map .npz files hold each patch's timing offset, gamma transmission
  and background terms.
- Python reads a pulse calibration file into a `Calibration` whose fitted
  pulse numbers are fitted under the calibration's prior
  (`Calibration.from_pulse_calibration_file`), and a File 32 resonance
  covariance (`load_resonance_covariance`) that `Material(covariances=...)`
  carries into the fit's covariance.
- Python's `CountsMap` gives each patch's `covariance` and `sensitivity` and
  the `cross_covariance` of two patches, with the `quantities` they cover.
- `fit_map` fits the time background `[C, A, tau]` per pixel as a quantity
  shared by every patch, and each patch's gamma transmission.
  `MapMeasurement` gains `time_background` and `gamma_transmission`;
  MCP map workflows accept both.
- `fit_counts` and `fit_map` model a room background: counts per microsecond
  per pixel per frame in both runs, independent of proton charge and of the
  sample. `RoomBackground(rate, frames)` gives it; results report
  `room_background`.
- The beam-borne background gains SAMMY's fourth shape:
  `b(E) = b0 + b1/sqrt(E) + b2*sqrt(E) + d*exp(-f/sqrt(E))`. `background`
  holds `[b0, b1, b2, d, f]`; Python and MCP also accept `[b0, b1, b2]`.
- A material's `thickness_variance` `v`, the relative variance of its areal
  density over the pixels a region sums, makes the region transmit
  `(1 + v*D)**(-1/v)`; known 0 by default, it can be fitted with the density
  and temperature.
- A region's `capture_gammas` `epsilon` adds the gammas of neutrons captured
  in its sample at their first collision, `c_q*a*epsilon*phi*(1 - T)*sum(n*sigma_gamma)/D`,
  through the pulse; the capture cross sections are broadened like the total.
- A measurement's `spread` records a share `h` of the counts arriving in
  each detector cell elsewhere, spread by a radial exponential kernel:
  region `r` records `(1 - h)*mu_r + h*sum(F_rq*mu_q)`, `F_rq` from the
  regions' cells. `h` can be fitted with the density and temperature in
  `fit_counts`.
- A region's `in_scatter` `Omega` adds the neutrons scattered once in its
  sample that leave through its back face, `c_q*a*Omega*phi*sum(n*sigma_s*G)`,
  through the pulse: `G` integrates the slab escape over the outgoing
  energies and angles of elastic scattering, isotropic in the centre-of-mass
  frame.
- The pulse's storage fraction can change with energy. `Pulse` gains `r_high`,
  the storage fraction at the high end of `energy_span_ev`, linear in
  `sqrt(E)` from `r` at its low end; `None`, the default, holds it at `r`.
  `fit_counts` and `fit_map` can fit it; results report `r_high`.
- `Pulse` gains `detector_tail`, `(f, tau_D)`: the detector records a fraction
  `f` of the counts late by an exponential delay of mean `tau_D` µs. `None`,
  the default, records every count at its arrival. `fit_counts` and `fit_map`
  can fit both; results report `detector_tail`.
- A counts-fit `Material` gains `lattice`, a `PhononSpectrum`: its cross
  sections are broadened by the harmonic lattice and its temperature is the
  thermodynamic one. Python gains `PhononSpectrum` and `Material(lattice=...)`;
  MCP fits accept `fit.debye_temperature_k`. A pulse calibration takes a foil
  with a lattice, and its file records the foil's phonon
  spectrum, or null for the free gas.
- `lattice_doppler::broaden_in_lattice` Doppler-broadens a cross section by
  nuclei bound in a harmonic crystal (Lamb's model), from a `PhononSpectrum`
  (tabulated, or Debye) at the thermodynamic temperature, with its temperature
  derivative. Its recoil is `E/A`; SAMMY's crystal-lattice model takes
  `E/(A + 1)`, which gives `A/(A + 1)` of the kernel's variance.
- ENDF File 3 is read with File 2: each channel's File-3 cross section
  (MT 1, 2, 102, 18) is added to the resonances' before Doppler
  broadening. An evaluation File 1 marks LRP=2 is refused.
- A region's `timing_offset_us` `dt`: its pixels record every count `dt`
  later than `t0`'s clock, a neutron of flight time `u` at `t0 + dt + u` and
  the time background `dt` late. Known 0 by default; `fit_counts` can fit it
  when `t0` or another region's offset is known or measured, and results
  report it.

### Changed (breaking)

- The open beam's spline is a function of the arrival time on the time
  edges' clock, with its knots between the first and last edges. They counted
  from the starting `t0`, so `fit_counts`, `calibrate_pulse` and `fit_map`
  depended on that start through them. `BeamSpline::per_us` takes the arrival
  time on that clock. The fits refuse a first time edge, or a grid whose
  earliest arrival at the starting `t0` is, at or before 0 µs, and a trial
  `t0`, timing offset or flight path that reads a beam there is a refused
  step.
- `OpenBeamFit::ladder_end` and `RegionFit::beam_ladder_end` hold a
  `LadderEnd`, the reason the open-beam fit fitted no richer beam: the bins
  admit none, the next one's fit did not converge, with the fitter's rule, or
  its grid needs more points than allowed. `fit_counts` reports a fit
  unconverged, with that reason, when a region's beam is the richest fitted
  for one of the last two reasons: that beam is not shown to describe the
  open-beam run. `fit_map` reports the reason and does not apply the rule.
- The time background is `[C, A, τ, D]`, `C + D·(t − t₁)/W + A·exp(−(t − t₁)/τ)`
  with `D` its rise over the edges' span `W`: earlier pulses' slow neutrons
  change by about 10% across a VENUS window when the choppers are stopped, as
  on the room-temperature Ta runs 19383 and 19385. A fitted `D` needs `τ` known
  or within an upper bound of half the span. Python and MCP take
  `[C, A, tau]` or `[C, A, tau, D]`.
- `MapMeasurement`'s `open_live` and `sample_live` hold each pixel's live
  fractions, in (time bin, row, column), and each patch fits with its own
  region's; one vector per run cannot describe a detector whose pixels lose
  different shares.
- Fitting uses raw open-beam and sample counts on time-of-flight bin edges.
  `fit_counts(Measurement, Calibration)` and `fit_map(MapMeasurement,
  Calibration)` replace the typed-spectrum and spatial fitting APIs.
  The detector pulse acts on each count arm. An energy-center array or a
  transmission ratio cannot replace the original detector counts and edges.
- Removed `nereids_io::rebin::rebin_centers` and `rebin_transmission`. A
  merged bin's position depends on the widths of the bins it merges, which
  centres do not give, and a transmission mean is not the ratio of the
  summed counts. The GUI rebins a spectrum of bin edges only.
- Removed transmission-LM fitting, the alternate joint-Poisson fitter,
  spatial regularization, legacy calibration and detectability interfaces,
  and the examples that require them. The Python quickstart describes the
  counts API. The GUI and MCP workflows call the same counts engine.
- The GUI uses ENDF/B-VIII.1 by default. A saved project keeps its library.
  Library choice can change fitted densities and temperatures.
- ENDF loading evaluates resolved LRF=3 ranges and LRF=1/2 ranges without
  a competitive width (LRX=0). URR, competitive-width LRF=1/2 and
  scattering-radius-only ranges are parsed but not evaluated. A source
  with no supported range is rejected. Mixed sources report skipped ranges.
  Source composition still omits File-3 contributions.
- Failed ENDF downloads raise `ConnectionError`. Cache access errors raise
  the matching `OSError`. A cached source for another isotope is rejected.
- `poisson_fit` requires finite, non-negative counts and an analytical
  Jacobian. It reports half Poisson deviance and withholds uncertainties
  for quantities on bounds or in undetermined directions.
- MCP counts inputs require original, increasing time-bin edges.
  Unsupported fit settings are rejected.
- PLEIADES test data are no longer a Git submodule. The local directory is
  ignored. The test suite does not require it.
- The map's `trusted` array is `identified`, in Rust, Python and the MCP
  map files: where the counts determine every fitted density and the fitted
  temperature of a converged patch.
- `CountsMap`'s `covariance`, `sensitivity` and `cross_covariance` move to
  its `covariances`, a `PatchCovariances` that owns them.

### Fixed

- A count fit whose next pass needs a grid of more points than the point cap
  allows ends unconverged on the pass before, with its quantities, and its
  `unconverged` names the step; in Python `fit_counts` returns it with
  `converged` False and raises no ValueError. A grid past the cap at the
  starting quantities refuses the fit.
- A count fit whose grid-change spread has not met its bound when a further
  halving would pass the point cap is reported unconverged on its last grid,
  naming up to the last three spreads and the bound. In `fit_map` a patch aims
  at its share of the bound and keeps its last grid at the cap; the map holds
  the patches' summed spread, the two grids' prediction change at the fine
  grid's fit, within the bound, and is unconverged above it. A map patch that does not converge names its fit's
  reason, also when its temperature ended on a bound. The one-interval open
  beam still ends with the point-cap error.
- The zero-gap search keeps any trial within 0.1 of its own sd, once a second
  trial has read. Inside a bracket it also keeps a trial near the root of the
  straight line through five or more trials within 15 mm of the bracket's
  anchor, when a parabola does not fit them better and the trial's gap is
  within twice their scatter about the line. Near means within the larger of
  the root's sd and the search's resolution; the root must lie that close to
  the bracket. With no trial there it reads at that root first.
- Steps inside a bracket stay in it and within 15 mm of the anchor: on the
  anchor's line when it is straight and its root lies in the bracket, else on
  the bracket's secant, whose far end's gap the Anderson–Björck rule scales
  for each anchor-side read that leaves it in place. Before a bracket a step
  goes to the farther of the Newton point and the slope line's root when both
  lie ahead, also from a trial with no other within 15 mm, clamped to 0.16 % of
  the start.
- The flight path's sd takes the slope, root sd and root of one line: through
  the most trials nearest the kept one, counted by rank, that a parabola does
  not fit beyond the 0.999 quantile of F.
- A zero-gap trial whose calibration or reference reading fails is kept with
  a NaN gap and stepped past, and the search tries halfway to its failures,
  larger steps and the ends of its reach, while trials remain, before giving up
  for lack of two read trials, naming every trial that failed.
  On the April reference a failed first trial ended the search.
- A count fit built every halved flight-time grid again at each use, and its
  Jacobian passed over the grid once per beam coefficient, so a thick sample
  with many counts took hours. `FlightTimeGrid::halved_shared` keeps a grid's
  halved grid, evaluating the pulse only at the points between, and the
  beam columns take one pass. The fit's numbers are unchanged.
- `fit_counts` repeats a fit that ends with a quantity on one of its bounds
  beside a fitted quantity with no variance and no prior whose start gives the
  same counts, as a storage fraction `R` at 0 leaves `β₀`, with the second back
  at its start. The slope that holds the first on its bound depends on the
  second, and the fit took the bound at whatever value the second had reached.
  On the Ta reference pair with ENDF/B-VIII.1 such an end had a half deviance
  of 39,006; the fit ends at 28,638 with `R` at 0.22 and nothing on a bound.
  After twenty fits it is reported unconverged. `fit_map` does not repeat.
- A beam of two spline intervals or more keeps, before its first knot, the
  mean curvature of the one-interval beam it was refined from; its value and
  slope at the first knot are its own. The curvature was read from the
  spline's last coefficient, which no bin holds: neutrons arriving at the end
  of the last interval are recorded after the last edge. With that coefficient
  31 below its neighbours, a 128-interval fit of simulated counts put the beam
  10 µs before the first edge at e⁻⁸ of the true one. `BeamSpline::basis` and `basis_slope` leave the
  held curvature to `log_offset` and `log_offset_slope`, and
  `held_curvature` returns it. The fits take it as known: their covariances
  hold no term for it. `BeamSpline::new` and Python `Beam` take it as
  `held_curvature`, and Python `Beam.held_curvature` returns it, so a fitted
  beam's knot span, coefficients and held curvature rebuild it.
- A fit that none of its trial steps lowers has converged when no fitted
  quantity, the others held, has 1e-6 of decrease left and those steps tested
  that: the last rejected one predicted to lower the objective beyond its
  rounding was evaluated, as taken still predicted so, none after it was
  refused or impossible, and accepted steps since have lowered the objective
  by no more than its rounding in all. It ended with "no step of the fitter
  lowers the objective" before, where the predicted decrease stayed large
  along a direction the counts determine weakly although no step delivered
  it.
- A counts fit keeps each step within a trust radius (J. J. Moré, Lect. Notes
  Math. 630, 105–116, 1978) and follows a narrow curved valley to its minimum.
  Damping ten times more after each rejected step, never under 1e-3, reached
  the step limit there.
- A fitted beam's spline coefficients are bounded below at the beam that
  records fewer than `NEGLIGIBLE_PREDICTION` counts in the whole open-beam run.
  Inside a black line of the open beam, such as a cadmium filter's, they ran
  off without limit: the beam got a cliff at a knot, the predicted counts
  stepped when the timing offset or flight path moved a grid point across it,
  and the fit ended with "no step of the fitter lowers the objective". An
  open-beam fit refused the richer beam such a line needs.
- An open-beam fit admits a beam only while each of its spline intervals spans
  two bins or more. The intervals are uniform in the logarithm of the time on
  the edges' clock a neutron arrives at without the pulse's delay, so the shortest could span 1.3 bins while the coefficients numbered under
  half the bins overall. Where the pulse is wider than such intervals the
  counts leave combinations of the coefficients nearly undetermined, and a
  counts fit ended with "the fitter reached its step limit".
- A time background's decay time `τ` that is not known is bounded below by the
  first bin's width, and a start or bound under it is refused. Far below a
  bin's width only `A·τ` shows in the counts, and a counts fit driven there
  stopped at `τ` near zero with "no step of the fitter lowers the objective".
  A decay the bins do not resolve is given as known.
- NNDC file names pad the mass number to three digits, so ENDF/B-VIII.0 and
  VIII.1 isotopes with A < 100 download from NNDC again instead of only from
  IAEA.
- File 3 reads a point its table repeats exactly as one point, so an
  evaluation such as JENDL-5 Ta-181, whose MT1 and MT2 repeat 6635.89 eV
  three times, loads again.
- File 3 reads more than two values at one energy as a jump from the first
  value to the last. ENDF/B-VIII.1 Ca-42, Ca-43 and Pb-204, and
  ENDF/B-VIII.0 Er-168, give the background and then two values at the
  resolved range's upper energy. All four give this shape in MT1 and MT2,
  and all but Ca-43 also in MT102. These evaluations now load.
- The SAMMY reader divides card 2's atomic weight and each isotopic mass,
  given in amu, by the neutron mass; reads a card 5 that gives only the
  temperature; and reads a TZERO line's `t0`, `L0` and flight path into
  `SammyParFile::tzero`. Six SAMMY cases now agree to print precision, and
  tr122 moves from 4.1% to 1.8%.
- The Gaussian resolution with an exponential tail keeps its whole tail. The
  kernel lost its tail more than 5.01 Gaussian widths from its peak (60% of
  its area at `C = 0.05`), and `exerfc` lost its `exp(x^2)` factor below
  `x = -5.01`.
- An SLBW or MLBW range with a competitive width (LRX=1) is parsed but not
  evaluated: the width's energy dependence needs the l of the exit channel,
  which ENDF does not give. It was evaluated with the competitive width left
  out of the total width.
- The LRF=7 parser accepts PNT=-1, which ENDF-6 defines as "do not calculate
  the penetrability", and resolves PNT=0 by MT. It refused PNT=-1, so Cu-63,
  Cu-65, V-51 and Sr-88 of ENDF/B-VIII.1 failed to load. It finds the
  eliminated capture channel by its photon pair, not by its row, and reads
  background R-function records (KBK) in the ENDF-102 layout.
- A channel of an SLBW, MLBW or Reich–Moore L-group that holds no resonance
  scatters as a hard sphere, `pi/k^2 * g_J * 4 sin^2(phi_l)`; its
  potential scattering was left out.
- When the counts reject a fit, `fit_counts` fits each fitted temperature
  again from 2,500 K and keeps the fit that describes the counts better. A
  thin sample hotter than about 1,500 K, fitted from room temperature, ended
  in a false minimum near the start.
- After each decomposition a count fit checks `A·v` against `s·u` 32 rows at
  a time and passes over zero entries when every right-vector weight is
  finite. It summed one product at a time across the columns of a
  column-major matrix. Each sum keeps its column order, so the kept left
  vectors and row products are the same to the last bit.
- A count fit runs `VZEROUPPER` after each decomposition's SVD on an x86-64
  processor with AVX. On a Xeon Gold 6258R the check of one 2356 by 515
  matrix took 0.34 s after the SVD without it and 0.13 s with it.
- A count fit bounds the pulse's `α₀` and `α₁` above where the prompt term's
  mean delay `3/α` is a thousandth of the bins' span over the grid's point
  cap, at the low end of the pulse's energy span, where the counts stop
  following `α`. A fit whose counts want a vanishing prompt delay, as one
  holding the flight path long, ends with `α₀` on that bound; a calibration
  there is not usable, so a zero-gap trial that ends on it fails and the
  search goes on.
- A count fit bounds `β₀` and `β₁` the same way, where the storage term's
  added delay `1/β` is a thousandth of the bins' span over the grid's point
  cap. A calibration whose counts want a vanishing storage delay ends with
  `β₀` on that bound instead of walking it past 1e14.
- A Poisson fit keeps a secant estimate `S` of the curvature the expected
  information `F` leaves out and steps with `F + S` while that model
  predicts the objective better, as in Dennis, Gay and Welsch's adaptive
  least-squares algorithm. Fits whose weakly determined beam directions
  curve more than `F` says, which ran to the step limit with 1e-6 to 1e-4
  of predicted decrease left, now converge; the convergence test and the
  covariance still use `F`.

### Limitations

- The map's `identified` array and overdispersion maps do not validate the
  physical model or the inferred temperature.
- The GUI holds temperature and pulse numbers at their supplied values.
  Isotope-group members have separate fitted densities. Legacy project
  result fields remain readable but are not restored as counts-fit results.
- Synthetic recovery tests do not establish experimental thermometry
  accuracy. A measured sample requires a suitable nuclear source, pulse,
  time background and calibration.

## [0.3.0] - 2026-07-07

### Added

- **Beam-state event filtering for NXevent_data banks** (#637):
  `read_run_log(path, pv)` reads `/entry/DASlogs/<pv>` as a transition
  log (SNS logs record transitions, not uniform samples — the entry-mean
  of a real VENUS `pause` log read 0.43 while the time-weighted truth
  was 0.90); `intervals_where` derives `(t_start, t_end)` intervals with
  correct step-function semantics (last value persists to
  `/entry/duration`, pre-log time and NaN never match);
  `intervals_intersect` composes conditions across PVs.
  `load_nexus_bank_spectrum(path, bank, ..., keep_intervals=None)` loads
  one facility NXevent_data bank (e.g. `monitor1`) as a 1-D TOF spectrum
  keeping only pulses whose `event_time_zero` falls in the intervals
  (half-open, same run-start clock as DASlogs at SNS), with pulse/event
  retention statistics and clock-epoch attributes for cross-checking.
  `units` attributes are required on both `event_time_offset` and
  `event_time_zero` (#554: NXevent_data declares no defaults — never
  guess a scale); corrupt device-reconnect records in DASlogs (backward
  time jumps and subnormal uninitialized-memory payloads, both seen on
  real VENUS furnace channels) are dropped and counted in
  `RunLog.n_dropped_corrupt`; empty banks — the normal state of every VENUS
  imaging-detector bank, since tpx1 is frame-mode — load gracefully to a
  zero spectrum.  The rustpix `/entry/neutrons` event path is NOT
  filtered: that schema carries no per-event wall-clock time; filtering
  there stays out of scope until a producer demonstrably writes one.

- **Bounded multiplicative baseline `B(E)` in every fitter** (#635): a
  smooth, box-bounded normalization
  `B(E) = b0 + b1·ln(E/E_ref) + b2·ln²(E/E_ref)` (E_ref = geometric
  midpoint of the fit grid, reported on the result) applied OUTERMOST —
  `y = B(E)·[Anorm·T + additive background]` — across the LM,
  transmission-KL, and counts joint-Poisson paths, `spatial_map_typed`,
  the Python fitters (`baseline=True`, `fit_b0/b1/b2`, `b*_init`,
  `b*_bounds`, `fit_anorm`, spatial `baseline_global`), and the GUI
  (advanced-solver checkbox + overlay; baseline outputs persist in
  project files so a reloaded fit renders the same model). Real transmission ratios sit a
  few % off unity with smooth energy dependence (filters, holders,
  scattering). Resonance dips stay attributed to the physics model
  because a single global ln-E quadratic is too SMOOTH to produce a
  narrow local feature; the configurable coefficient boxes (default
  (0.9, 1.1) / ±0.05 per ln-E unit) additionally bound the baseline's
  tilt and curvature (the evaluated B(E) excursion grows with the
  grid's log-width; only positivity is enforced pointwise). A free SAMMY `Anorm`
  alongside the baseline is rejected (`b0`/`Anorm` are degenerate
  normalizations); the additive ABC background combines with the
  baseline when `Anorm` is held fixed. This is a documented NEREIDS
  extension: modern SAMMY normalizes with a scalar `Anorm` + additive
  backgrounds only (`cro/mnrm1.f90`); the nearest analogue is the
  dormant legacy power-law `Anrm(1)+Anrm(2)·E^Anrm(3)`
  (`acs/macs4.f90:440-450`).
- **Two-stage global baseline for spatial maps** (#635):
  `spatial_map_typed` fits the baseline ONCE on the aggregated mean
  spectrum, then freezes it for every pixel (default; per-pixel
  baselines at low counts biased fitted temperatures on real data).
  Stage-1 non-convergence is a hard error, never a silent per-pixel
  fallback. `SpatialResult` gains `baseline_global`,
  `baseline_e_ref_ev`, `baseline_maps` (per-pixel mode), `warnings`.
- **Structured fit warnings** (#635): `SpectrumFitResult::warnings` /
  `FitResult.warnings` / GUI fit feedback now flag the degenerate
  normalization trio (free `Anorm` + free temperature + ≥1 free
  density), which on real VENUS data converged to T = 4471 K at
  χ²/ν = 932 with no diagnostic.

- **Chunk-aware TIFF folder loading** (#636): folders following the
  chunked VENUS naming convention (`<prefix>_<chunk>_<frame>.tif`) are
  detected automatically — frames order by numeric index and chunks
  covering identical frame ranges are summed element-wise by default
  (`sum_chunks=False` / `TiffFolderOptions::sum_chunks` opts out; on the
  default summing path ragged chunks or duplicate (chunk, frame) pairs are
  a hard `ChunkMismatch` error, never a silent stack). New
  `load_tiff_folder_with_options` / `load_tiff_auto_with_options` /
  `load_tiff_stack_with_options` return a `TiffLoadInfo` provenance report
  (`n_files`, `n_chunks`, `chunk_ids`, `chunks_summed`,
  `n_clipped_pixels`); the GUI logs "summed k DAQ chunks" provenance. The Python loaders emit a `UserWarning` when
  chunks were summed (naming the chunk ids and the `sum_chunks=False`
  escape hatch) or when `pixel_policy="clip"` clamped pixels, and
  `load_tiff_folder(..., return_info=True)` returns the provenance dict
  alongside the array. The GUI's pre-normalized transmission mode loads
  chunked folders with `sum_chunks=False` — element-wise sums of
  transmissions are counts semantics and physically meaningless. The
  issue's coverage-mask item was dropped per its scope amendment: per
  the #646 masking policy, coverage/thickness is a model concern, not
  an I/O concern.
- **Mixed-folder chunk-detection observability** (#636): a folder where
  at least one file matches the chunked naming convention but others do
  not (a stray overview TIFF, a misnamed frame) still falls back to
  legacy lexicographic loading, but the fallback is now loud: the
  non-conforming files are counted in
  `TiffLoadInfo::n_unrecognized_files` (up to three named in
  `unrecognized_examples`), the Python loaders emit a new `UserWarning`
  class ("N file(s) did not match the chunk naming pattern..."), the
  `return_info` dict gains both keys, and the GUI logs the count in its
  load provenance. The GUI also logs "detected k DAQ chunks — NOT
  summed" when transmission mode loads a chunked folder with summing
  disabled, and `load_tiff_folder` on a nonexistent path now raises
  `FileNotFoundError` (`NotADirectoryError` is reserved for paths that
  exist but are not directories, preserving the real metadata-error kind
  so a permission-denied parent stays `OSError`), matching its documented
  contract.
- **`sum_chunks=False` honors its opt-out contract on inconsistent chunks**
  (#636): ragged chunks (differing frame counts/sets) or duplicate
  (chunk, frame) pairs are a hard `ChunkMismatch` error only on the
  default summing path — where summing them would corrupt counts. With
  `sum_chunks=False` there is nothing to corrupt, so the same folder now
  loads as the documented lexicographic concatenation of every file
  (frame count = the sum of all files) instead of erroring — inspecting
  raw frames of a ragged folder is exactly when `sum_chunks=False` is
  reached for. The irregularity is surfaced through a new
  `TiffLoadInfo::chunk_inconsistent` flag (the `return_info` dict gains a
  `chunk_inconsistent` key, the Python loader emits a `UserWarning`, and
  the GUI's transmission-mode provenance logs it), never silently
  swallowed. The default summing path is unchanged — inconsistent chunks
  that would be summed still fail loud.
- **`read_tof_sidecar`** (#636): reads a VENUS `*_Spectra.txt` sidecar
  (frame start times in seconds) into the N+1 ascending microsecond TOF
  bin edges `tof_to_energy_centers` expects, extrapolating the closing
  edge from the last frame width (shutter segments with different frame
  widths are valid). The GUI auto-detects `*_Spectra.txt` spectrum picks
  and never falls back to the verbatim-µs parser on sidecar failure. A
  VENUS run folder now loads to stack + energy axis in 3 Python calls.
- **`run_health`** (#636): DASlogs-based run-health summary
  (`pause_fraction`, `beam_dip_fraction`, `median_power`, `duration_s`)
  using last-value-held time-weighted integration (DASlogs PVs log
  transitions; entry means are wrong). SNS PV-name defaults (`pause`,
  `proton_charge`); other facilities pass their own. Absent PVs report
  `None`; present-but-malformed PVs are hard errors.

- **`fit_energy_scale` + `fit_temperature` jointly, in every fitter**
  (#634): the flag combination resonance thermometry needs — calibrate
  the SAMMY energy scale (t₀, L_scale) *and* fit temperature in one
  fit — is now supported across the LM, transmission-KL, and counts
  joint-Poisson paths and `spatial_map_typed` (the four guards that
  rejected it are gone). `EnergyScaleTransmissionModel` carries a fitted
  temperature column (central finite difference, validated against the
  analytic ∂σ/∂T column to <1e-4 relative; an independent (JᵀWJ)⁻¹
  reconstruction reproduces the reported temperature σ to <0.1 %).
- **`corrected_energies()` accessor** (#634): `SpectrumFitResult` (Rust)
  and `FitResult` (Python) expose the exact energy-scale transform the
  fit used — `corrected_energies(nominal_energies)` maps a nominal grid
  through the fitted `(t0_us, l_scale)`, using the flight path stored on
  the result at fit time, with the SAMMY
  `−t0` sign convention (`dat/mdat0.f90:189`), returning `None` when the
  energy scale was not fitted. Hand-deriving this transform (with a
  `+t0` slip) previously caused a silent +400 K temperature bias.

- **Per-parameter density freeze in every fitter** (#633): areal
  densities can now be held fixed while other parameters (temperature,
  energy scale, background) are fit. `UnifiedFitConfig` gains
  `with_fix_densities(bool)` (freeze all densities) and
  `with_density_free(Vec<bool>)` (per-density-parameter mask; `false`
  freezes density parameter *i* at its initial value, length must equal
  the density-parameter count — one entry per isotope for ungrouped
  fits, one per group for grouped fits). The Python fitters
  `fit_spectrum_typed`, `fit_counts_spectrum_typed`, and
  `spatial_map_typed` expose the same control via the new
  `fix_densities: bool = False` and `density_free: list[bool] | None =
  None` keyword arguments (mutually exclusive — supplying both is an
  error). Frozen densities no longer consume a free parameter, so
  reported degrees of freedom, reduced χ², and per-parameter
  uncertainties reflect only the parameters actually varied (a frozen
  density's reported 1-σ is `NaN`). This enables temperature-only
  thermometry fits against a known sample density.

- **Calibration degeneracy reporting** (#642): `calibrate_resolution`
  results now carry `n_free_params` and `bounds_hit` (parameters pinned at
  a box bound, e.g. `"r:lower"` on the β↔R ridge when the calibrant shows
  no storage tail), in Rust and Python.
- **Calibration simplex re-inflation** (#642): each `calibrate_resolution`
  restart now re-launches a fresh, larger Nelder–Mead simplex at the
  incumbent until it stops improving, escaping premature simplex collapse
  in the curved α↔β↔R valley of the 4-parameter IC family (a collapsed
  simplex once stalled a 300 K calibration Δχ² ≈ +130 above the noise
  floor, biasing the downstream pinned temperature fit by ~23 K). Applies
  to all families; results can only improve or stay put.
- **Closed-loop IC acceptance tests** (#642): synthetic Ta-181
  calibrate→pin→refit-temperature loops at 300 K and 1073 K
  (`crates/nereids-fitting/tests/ic_closed_loop.rs`) assert χ²/dof ≈ 1,
  interior recovery of the truth kernel, and temperature recovery within
  3σ with σ_T far below the old ~90 K degeneracy scale.

- **Hot/railed pixel detection** (#643): `detect_hot_pixels` — two-stage
  screen on per-pixel total counts: a robust one-sided log-space
  median + k·MAD cut (k = 6 default, with a Poisson floor on the robust
  scale so quantized low-count images never turn the screen into a
  low-count filter) confirmed by a 10× local-8-neighbor-median isolation
  test iterated to a fixpoint (already-flagged neighbors stop vouching),
  which erodes railed clusters up to 3 px wide from the boundary inward
  — a single local pass would miss the interior of clusters ≥2 px wide —
  provided the cluster exposes at least one end cap or convex corner to
  normal-scene neighbors (erosion must seed somewhere).  An edge-to-edge
  railed band ≥2 px wide (both ends off-detector) has no seed and is not
  caught — deliberate: a slit-aperture open beam produces a genuine
  full-width bright scene band indistinguishable from it, and a
  full-span row/column screen would mask that scene (the bimodal
  failure); declare such full-span detector pathologies in a file mask.
  A full-span width-1 railed line is caught.
  Bimodal scenes (dark-majority sample + bright open-beam region) never
  get their bright region masked — a contiguous bright region ≥2 px
  wide is scene, not a defect, and the erosion never seeds in it; a
  1-px-wide bright line at ≥10× local contrast is indistinguishable
  from a railed line and is masked by design (documented trade-off;
  real VENUS features are PSF-blurred over ≥2 px).  Requires raw
  (unscaled) counts.  In Rust (`nereids_io::normalization`) and Python.
- **Chunked dead-pixel detection** (#643):
  `detect_dead_pixels_chunked` — per-acquisition-chunk detection that
  flags pixels dead in *any* chunk, catching intermittent deadness
  invisible to the summed-stack test, in Rust and Python.
- **Unified bad-pixel entry point** (#643): `detect_bad_pixels` —
  validating detector computing dead ∪ hot over the sample and
  (optionally) the open-beam stack, in Rust and Python.
- `nereids-core` gains a `stats` module (`median`,
  `median_abs_deviation`, `MAD_TO_SIGMA`).
- **Opt-in χ²-scaled temperature uncertainty** (#638): `scale_by_chi2`
  (Rust `UnifiedFitConfig::with_scale_by_chi2`; Python `scale_by_chi2=`
  kwarg on `spatial_map_typed` / `fit_spectrum_typed` /
  `fit_counts_spectrum_typed`, default `False`) inflates the
  covariance-only uncertainties by `sqrt` of the goodness-of-fit the
  same result reports, turning the inverse-Fisher lower bound into a
  goodness-of-fit-scaled estimate. Self-consistent on every path: the
  transmission paths (LM and Poisson-KL) scale by the Gaussian
  `reduced_chi_squared`, and the counts joint-Poisson path scales by its
  `deviance_per_dof`. No-op on the already-χ²-scaled LM transmission path
  (Numerical Recipes §15.6). The transmission Poisson-KL path never scales
  by a Poisson deviance on transmission fractions (that would be a
  pseudo-Poisson statistic, not a valid reduced-χ²).
- **Ta-181 VIII.0 resonance-count regression guard** (#638): a vendored
  public-domain 73-Ta-181 ENDF/B-VIII.0 evaluation (MAT 7328) plus a
  pinning test confirm the parser faithfully reads every NER range —
  `total_resonance_count() == 76` reflects VIII.0's genuinely-sparse
  resolved region (MLBW RRR to 330 eV + an unresolved URR), not a
  dropped range (VIII.1 extended the RRR to 2554 eV / 565 resonances).

### Fixed

- **Python `n_resonances` under-counted LRF=7 evaluations as 0** (#638):
  the `ResonanceData.n_resonances` getter (and `__repr__`) summed only
  `l_groups`, so R-matrix-limited (LRF=7) evaluations — whose resonances
  live in `rml.spin_groups` — reported zero; both now delegate to the
  formalism-aware Rust `total_resonance_count()`. A `total_resonance_count`
  getter is exposed as an explicit alias.
- **2-chunk VENUS folders no longer load as doubled stacks** (#636):
  `load_tiff_folder` previously concatenated all files lexicographically,
  so a run split into k DAQ chunks silently produced a k× stack; chunked
  folders now sum element-wise (see Added).
- **Negative / non-finite pixels no longer import silently** (#636): TIFF
  loaders now reject them by default (`IoError::BadPixelValue` naming
  file/frame/index/value and pointing at `detect_bad_pixels()`), with
  `pixel_policy="clip"` (clamp negatives to zero, counted in
  `TiffLoadInfo::n_clipped_pixels`; NaN still errors) and
  `pixel_policy="allow"` (pre-normalized transmission, used by the MCP
  server and the GUI transmission tab) as explicit escape hatches.
- **Three real-VENUS defects from post-merge validation** (#676): fixes
  surfaced validating the merged build against measured VENUS data. (#648,
  fitting) the multiplicative-baseline `E_ref` was placed over the full
  cross-section grid instead of the active `fit_energy_range`, so on a VENUS
  Ta grid (4.5 eV–2.3 MeV) with an 8–45 eV fit window `E_ref` landed at
  ~3211 eV instead of ~19 eV — collapsing the `1, z, z²` basis's
  orthogonality and letting the baseline silently absorb Doppler broadening;
  `UnifiedFitConfig::baseline_reference_energy()` now folds the fit-range
  mask (all 7 construction sites updated; new
  `baseline_reference_energy_active`), a software fix with no
  temperature-correctness claim. (#653, io) duplicate DAQ chunks — every
  real VENUS multi-chunk folder is a byte-identical duplicate write of one
  exposure — no longer silently double-count: `load_chunked_sum` fingerprints
  each chunk (FNV-1a over the f64 bits) and refuses one identical to any
  earlier chunk (naming the `sum_chunks=false` escape), while distinct chunks
  still sum. (#652, io) `run_health` / `read_pv_series` now drop the corrupt
  B12 furnace-reconnect DASlogs records (`time=0.0` with a subnormal value —
  subnormals are `is_finite()`, so one otherwise entered the power median or
  tripped the ascending-time guard); genuine backward time jumps still error.
- **Analytic Jacobian for no-temperature fits without precomputed σ**
  (#635): `build_transmission_model` now precomputes working-grid σ for
  this case, so the model exposes its analytical Jacobian instead of
  silently degrading the LM path to finite differences and the counts
  joint-Poisson stage to an identity-Fisher gradient descent (which
  crawled through correlated-parameter valleys and, on the real-VENUS
  regression fixture, stopped 1.7 % short of the true deviance optimum).
  The model output is unchanged (bit-exact parity with the previous
  forward-model path, pinned by a committed test); only the optimizer
  quality improved.
- **Joint-Poisson deviance is clamped at its mathematical floor**
  (#635): per-bin xlogy round-off could report a total deviance of
  ~−1e-13 on machine-exact fits, violating the D ≥ 0 contract; D == 0
  (a perfect fit) is now reported as converged instead of inflating the
  damping to its ceiling and returning non-converged. The clamp is
  scoped to the accumulation round-off envelope — a deviance negative
  beyond it surfaces as an error instead of a silent perfect fit.

### Documentation

- **Temperature uncertainty documented as a covariance-only lower bound**
  (#638): `temperature_uncertainty_map` / `temperature_k_unc` (rustdoc,
  the PyO3 getters, the `.pyi` stubs, and the `docs/guide` SpatialResult
  table) now state that on the Poisson-KL / joint-Poisson paths they are
  inverse-Fisher lower bounds that omit baseline/model noise and can
  underestimate the observed per-superpixel scatter by ~3–4× on real
  data; `scale_by_chi2=True` gives the χ²-inflated estimate.

### Changed

- **rand 0.9→0.10 and egui 0.33→0.34 ecosystem upgrades** (#670, #671):
  coordinated bumps that supersede six Dependabot PRs (#660, #665, #661,
  #663, #664, #668) which each break the build in isolation.
  - `rand`/`rand_chacha` → 0.10, `rand_distr` → 0.6. Only `rand_core` 0.10
    is actually compiled (`cargo tree` shows a single built `rand_core`);
    the lockfile still lists older `rand_core` from optional/transitive deps
    (phf build-dep, quinn) that are not in the default build graph. No API
    changes at our one call site (the `ic_closed_loop` seeded-noise test):
    the seeded ChaCha12 stream is algorithm-stable, so closed-loop
    temperature recovery passes with no re-baseline or tolerance change.
  - `eframe`/`egui`/`egui_extras` → 0.34, `egui_plot` → 0.35,
    `egui-file-dialog` → 0.13. eframe 0.34 makes **wgpu** the default
    renderer; NEREIDS pins **glow** (`Renderer::Glow`) with eframe default
    features kept ON, preserving the `winit/default` wayland-dlopen display
    stack proven on the ORNL ThinLinc / manylinux_2_28 fleet. The egui 0.34
    render-model migration (`App::update`→`App::ui`, panels via
    `egui::Panel::{left,top,bottom}` + `show_inside`, `Context::style`→
    `global_style`) is internal to `apps/gui` — no user-facing behavior
    change.

- **Config-class Python errors now raise `ValueError` uniformly** (#635
  review): `fit_spectrum_typed`, `fit_counts_spectrum_typed`, and
  `compute_model_jacobian` previously stringified every `PipelineError`
  to `RuntimeError`; invalid-input errors
  (`PipelineError::InvalidParameter` — e.g. an init outside its bounds,
  `no free parameters`, a bad `fit_energy_range`) now raise `ValueError`,
  matching `spatial_map_typed`. Scripts catching `RuntimeError` for
  config-class errors must catch `ValueError` instead.

- **Physics-complete bounded Ikeda–Carpenter calibration family** (#642):
  `family="ic"` now fits the full moderator shape — the prompt law
  `α(E) = e^{c0}·√E + e^{c1}` is positive at every energy by construction
  (exp-encoded; a real calibration once returned `a1 = −0.396`, driving
  α(E) < 0 at low energy), the storage rate `β` and mixing fraction
  `R ∈ [0, 1]` are free within physics bounds (previously β was pinned at
  0.1 and R ≡ exp(−E_meV/25) ≈ 0, i.e. no storage freedom at all), and the
  kernel is folded with the SNS PSR channel triangle (`psr_fwhm_ns`,
  default 350 ns — the fold the VENUS FTS header records for the tabulated
  kernel; `0` disables; optional `fit_psr` adds the FWHM as a 5th
  parameter). The missing shape freedom previously re-expressed as a ~90 K
  temperature degeneracy on real data. The IC τ-grid is now anchored to the
  prompt core and refined to resolve any requested burst/channel fold, so
  low-β storage tails can neither undersample the pulse rise nor silently
  degenerate the fold to a delta; a parameter combination whose τ-grid
  cannot be resolved within the 8192-sample cap is now rejected with a
  descriptive error (`IkedaCarpenter::new` / `kernel_at`) instead of
  silently under-sampled — the calibrator treats such points as infeasible
  during its search. Synthesized kernels are bit-identical to earlier
  releases only when the storage tail does not extend past the prompt reach
  (`slow_reach ≤ fast_reach`, the R ≈ 0 eV-regime case), no fold is finer
  than the prompt design step, and `n_tau` ≤ 8192; direct-API kernels with
  constant R > 0 and long storage tails (or folds finer than the design
  step) change — finer, more accurate sampling. **Action required: earlier
  `family="ic"` calibrations (2-parameter, no PSR fold) are superseded —
  re-calibrate.** The raw `theta` for `"ic"` is now 4–5 ln/box-encoded
  values; read decoded physical parameters from `params()` (Python) or the
  returned `resolution` (Rust) instead of interpreting `theta` directly.

- **GUI normalization now masks dead ∪ hot on every raw-counts path**
  (#643): the TIFF-pair and HDF5-with-open-beam paths mask
  dead(sample) ∪ hot(sample) ∪ dead(OB) ∪ hot(OB) instead of
  dead(sample) only, and the HDF5-without-open-beam path (histogram or
  event data prepared with uniform weighting) now runs the same
  detection on the sample stack alone — masked-pixel counts may differ
  on re-normalization of existing data.  TransmissionTiff runs no
  detection: its data is a pre-normalized transmission ratio, not raw
  counts, so the hot screen's Poisson floor does not apply and an
  all-zero "dead" test would conflate opaque scene with a dead
  detector.  Mask provenance is explicit (#646): the file-declared mask
  (HDF5 dead-pixel dataset or a saved project's mask) is kept
  separately, and every normalization recomputes the effective mask
  from scratch as declared ∪ freshly-detected — detections never
  accumulate across open-beam swaps or re-normalizations.
- **Project files persist the pixel mask as two separate components**
  (#646): `/intermediate/dead_pixels` (path, dtype, and shape
  unchanged) now stores the declared mask rather than the effective
  (declared ∪ detected) mask, so save→load→save cycles no longer bake
  each session's detections into the next session's declared component;
  the detected component is persisted alongside it as a new
  session-scoped, versioned dataset
  (`/intermediate/detected_dead_pixels`, u8, `format_version` = 1).
  On restore the effective mask is rebuilt as declared ∪
  persisted-detected — a restored project carrying embedded normalized
  data without the raw stacks (where detection cannot re-run) refits
  with exactly the dead/hot exclusions active at save time instead of
  silently losing them.  When the raw stacks ARE present on restore,
  detection is recomputed purely as a drift check: a mismatch with the
  persisted detected mask is surfaced in the status bar and the
  provenance log (the saved mask stays active; re-running normalization
  adopts the fresh detection explicitly).  Neither component can grow
  across save/load cycles.
  Restore also validates both persisted components against the restored
  transmission geometry (when the project carries normalized data) and
  drops any component that cannot apply — a hand-corrupted mask can no
  longer become the effective mask (or crash a refit with restored
  ROIs).  Every mask drop on restore is surfaced in the status bar and
  the provenance log, and survives the restore replacing the session
  provenance with the project's own history.
  Backward/forward compatibility: files written by earlier versions
  stored the effective mask at the declared path and lack the detected
  dataset — loading one promotes the stored mask to declared once (the
  only lossless reading of a file that never recorded the split; such
  masks keep any detections they had already absorbed, but stop growing
  from now on) and restores with no detected component (declared-only),
  as does any file whose detected dataset carries an unrecognized
  `format_version` or a rank other than 2.
- Dead/hot detectors' validating entry points (`detect_bad_pixels`,
  `detect_hot_pixels`, `detect_dead_pixels_chunked`) now reject stacks
  and chunks with an empty TOF axis (`shape[0] == 0`), whose vacuous
  all-zero test would otherwise mask the whole detector (#643).
- Pixel-mask documentation now states the semantics explicitly (#643):
  masks are a pipeline-integrity screen only, never a
  data-quality/coverage filter — low-count pixels are alive and are
  kept.

- **`calibrate_energy` rebuilt on the `fit_energy_scale` LM path**
  (#634): the three-phase (L, t₀) grid + per-candidate golden-section
  density search (~35 000 forward evaluations; >10 min on production
  windows) is replaced by a staged search — coarse joint (t₀, L_scale)
  scan with exact per-candidate density, a plateau-robust dip-match
  anchor (handles saturated flat-bottom dips), fine joint pit-scans
  around each anchor, then a multi-start LM descent scored by the
  original valid-bins χ² (argmin). ~4× fewer forward evaluations on
  production windows, and the LM refinement removes the old grid's
  resolution floor (the optimum is continuous rather than quantized to
  0.001 % L / 0.05 µs t₀). New wide-offset round-trip regression tests
  pin recovery at production-scale offsets (0.3–1.2 % L, 1–6 µs t₀)
  across trace, mid-band, and saturated-foil densities. The public
  signature, `CalibrationResult` fields, density band `[1e-5, 1e-2]`,
  boundary-saturation and no-finite-χ² error contracts, and the
  `dof = n_valid − 3` reduced-χ² convention are unchanged; all existing
  calibration tests pass unmodified.


## [0.2.2] - 2026-07-03

### Fixed

- **Between-reference tabulated/IC kernel widths follow the physical
  power law** (#632): `interpolated_kernel` blended bracketing
  reference kernels element-wise — an arithmetic width chord over the
  convex σ_t ∝ ~E^(−1/2) law that systematically over-widened every
  between-reference energy (+7.8 % at a synthetic 10/50 eV midpoint;
  +4.1–7.2 % across the production VENUS 5→50 eV reference gap,
  spanning nearly all Ta-181 thermometry resonances — fitted
  temperatures read low as a result). Kernels are now interpolated as
  width-normalized shape blends with geometrically interpolated widths
  (exact for power-law files); the unequal-point-count
  nearest-reference fallback and its ±few-% IC width sawtooth are gone.
  This is a documented intentional departure from SAMMY, whose UDR
  interpolation takes the same arithmetic chord (`udr/mudr3.f90`).
  Fit-range support margins now track the true (narrower)
  between-reference kernel. **Action required: `calibrate_resolution`
  results and fits whose energy window lies between resolution-file
  reference energies, obtained with earlier versions under tabulated or
  IC resolution, are invalidated and must be re-fit**; externally
  maintained bit-exact broadener baselines must be regenerated.
  Gaussian-resolution and Doppler-only results are unaffected.

- **Tabulated/Ikeda–Carpenter resolution kernels were applied
  time-mirrored** (#631): the broadener gathered theory at `t + Δt`
  (a correlation) instead of `t − Δt` (the convolution — SAMMY
  `udr/mudr4.f90 Ud_Convolute`), putting every kernel's
  delayed-emission tail on the wrong (high-energy) side of every
  resonance. Consequences on strongly asymmetric kernels: mirrored
  model asymmetry in residuals, ~2–3.7 % inflated energy-space model
  width, fitted temperature biased low ~2.5 % at 300 K, and fitted
  `(t0, L_scale)` absorbing the kernel centroid lag with the wrong
  sign. **Action required: any fitted `(t0, L_scale)` energy scales and
  any `calibrate_resolution` results (α(E), width scales) obtained with
  earlier versions under tabulated or IC resolution are invalidated and
  must be re-fit**, and externally maintained bit-exact baselines of
  the broadener must be regenerated. Gaussian-resolution and
  Doppler-only results are unaffected. New sign-pinning regression
  tests cover both application paths in Rust and the
  `load_resolution`/`apply_resolution` Python bindings.
- **Fit-range resolution margin now uses the exact TOF→E map** (#626):
  `kernel_support_ev` previously used the linear chain-rule estimate,
  which under-covers on the high-energy side — the side the corrected
  convolution's delayed-emission tail actually reads from. Extreme
  tails that reach the nominal flight time now report an unbounded
  support, which the GUI clamps to the loaded grid.

- **Linux GUI wheel restored to `manylinux_2_28`** (glibc ≥ 2.28:
  RHEL/AlmaLinux 8+, Ubuntu 20.04+) — reverses 0.2.1's jump to
  `manylinux_2_34`, which made `pip install "nereids[gui]"` unresolvable
  on the ORNL RHEL 8 analysis fleet. The root cause — rfd's gtk3 dialog
  backend pinning `gtk+-3.0 >= 3.24` at build time and dragging a
  vendored 64-library GTK stack into the wheel — is retired for good:
  Linux file dialogs now use the XDG desktop portal (native dialogs on
  any desktop session, with automatic `zenity` fallback) and a pure-egui
  built-in file browser as the final tier. No GTK packages are needed at
  runtime or build time, and the wheel vendors no shared libraries
  (40 MB → ~13 MB).
- **File dialogs can no longer hang or fail silently on Linux** (#526):
  portal dialogs run on a worker thread (rfd 0.17's portal wait loop has
  no timeout and could freeze the UI thread indefinitely), a startup
  probe + portal canary select the built-in browser when no native chain
  works, an escape-hatch overlay offers the built-in browser while a
  native dialog is pending, and dialog-backend failures now surface as a
  visible in-app banner instead of dead buttons. `log`-crate diagnostics
  from dependencies (rfd, opener) are now bridged into the tracing log
  files instead of being discarded.

### Added

- **Wheel-policy CI gate** (`scripts/check_wheel_policy.sh` +
  `.github/workflows/wheel-policy.yml`): both published Linux wheels —
  the GUI wheel and the `nereids` bindings wheel — are built in the
  `manylinux_2_28` container at PR time and checked against the ORNL
  RHEL 8 ceiling (filename tag, `auditwheel` grade, no vendored
  libraries, max versioned-GLIBC symbol) — release-time-only breakage
  (the 0.2.0 yank) is now a PR failure. The publish workflow enforces
  the same policy on release artifacts.

## [0.2.1] - 2026-06-16

### Fixed

- **Release packaging** — the 0.2.0 tag published only partially before
  failing and was yanked; 0.2.1 re-publishes the complete 0.2.0 change set
  (below) with the publish pipeline repaired:
  - The `nereids-endf` and `nereids-physics` self dev-dependencies (which
    expose each crate's `test-support` feature to its own integration tests)
    are now path-only — `{ path = ".", features = [...] }` instead of carrying
    the workspace version. The versioned form made `cargo publish` try to
    resolve the crate's own not-yet-published current version from crates.io
    and abort, which is what halted the 0.2.0 crates publish after `endf-mat`
    and `nereids-core` had already gone live.
  - The Linux GUI wheel now builds on `manylinux_2_34` (AlmaLinux 9, GTK 3.24)
    rather than `manylinux_2_28` (AlmaLinux 8, GTK 3.22), satisfying the
    `gtk+-3.0 >= 3.24` requirement that `gtk-sys` 0.18 (rfd's gtk3 backend,
    added in 0.2.0) imposes. Consequently the Linux GUI wheel now requires
    glibc ≥ 2.34 (e.g. Ubuntu 22.04+, RHEL / AlmaLinux 9+).

## [0.2.0] - 2026-06-16 [YANKED]

> **Yanked.** The release pipeline failed partway through: `nereids` on PyPI
> and the `endf-mat` / `nereids-core` crates were published before a packaging
> bug aborted the remaining crates and the Linux GUI wheel. The 0.2.0
> artifacts that did publish have been yanked — **use 0.2.1**, which ships the
> same change set listed here.

### Changed

- License switched from BSD-3-Clause to MIT across the entire workspace —
  the root `LICENSE` text, the workspace `Cargo.toml` license field inherited
  by every crate, and `endf-mat`'s former `MIT OR Apache-2.0` dual license
  (now also inherits the workspace MIT field). Python wheel metadata
  (`pyproject.toml` license + classifier for both `nereids` and
  `nereids-gui`), `CITATION.cff`, the README badge/License section, and the
  CONTRIBUTING contributor-license statement all updated to match. Copyright
  years are now 2025-2026, and the copyright holder reads
  "UT-Battelle, LLC (Oak Ridge National Laboratory)" everywhere. Per the
  repository's bump-at-release convention, in-tree metadata (manifests,
  CITATION.cff) describes the current source tree — which is MIT — while
  still carrying the last released version number until the next release
  commit bumps it; the 0.1.8 artifacts already on crates.io, PyPI, and
  Zenodo were published under BSD-3-Clause (endf-mat: MIT OR Apache-2.0)
  and are unaffected. MIT applies to every version published from here on.
  Each publishable crate directory (and `apps/gui` for the wheel) now
  carries a copy of the LICENSE text, so published artifacts ship the MIT
  permission notice they are licensed under.
- **Detectability tool defaults** are less pessimistic: the default matrix
  areal density is now `0.005` at/barn (a realistic ~mm-scale sample rather
  than a vanishingly thin one) and the default expected counts/bin (I₀) is
  now `100_000`, so a typical first run lands near the detection boundary
  instead of always reading "NOT DETECTABLE". The verdict math is unchanged
  and both remain user-adjustable in the Advanced panel. (#620)
- Input validation hardened across the public API: energy grids,
  cross-section entry points, NeXus/IO inputs, and the spatial detector cube
  now reject NaN / non-finite / non-physical values with typed errors in
  release builds (not debug-assert-gated). (#559, #565, #592, #602)
- Internal architecture refactor (net ~−1600 LOC, no behavior change):
  dead-code and unused-API removal, test-fixture/oracle consolidation, and a
  shared `ResolutionPlan` helper extraction. (#580–#589)

### Changed (breaking — `nereids-io`)

- `NexusMetadata.tof_edges_ns: Option<Vec<f64>>` has been renamed to
  `NexusMetadata.tof_edges_us: Option<Vec<f64>>`.  The old field name was
  a misnomer: the values stored in it were already microseconds after
  `units`-attribute rescaling inside `probe_histogram_group` — they were
  never nanoseconds.  The field is now correctly named so callers do not
  need to second-guess the unit at the API boundary.  No data conversion
  is needed for downstream consumers; the numeric payload is unchanged.
  Per semantic versioning for `0.x` crates, this is an acceptable
  breaking change at this stage of the project; no external consumers
  of this field have been identified in the workspace or sibling repos.

### Fixed

- **Doppler broadening** now uses the exact SAMMY Free-Gas-Model kernel
  (manual Eq. III B1.7: a `w²`-weighted integrand divided by `E`) in both the
  forward pass and the analytical temperature-derivative path, replacing a
  kernel that omitted the `(w/v)` weight — a first-order antisymmetric skew on
  resonance flanks. Includes two latent edge-case fixes (always-on low-side
  velocity-grid padding; a SAMMY-faithful sparse-edge passthrough). SAMMY-oracle
  errors improved across the validation suite. (#611)
- **SLBW / MLBW cross-sections**: corrected the sign of the `Γ·sin²φ` elastic
  interference term (#549, #550) and removed an s-wave velocity-factor
  double-count (#577); both tighten agreement with SAMMY reference cases.
- **R-Matrix Limited (LRF=7) KRM=3**: SAMMY-parity fixes to the APE/APT radius
  roles, subthreshold channel widths, and the per-pair PNT penetrability flag.
  (#589)
- **Resolution broadening** is applied on the auxiliary (margin-extended) energy
  grid across all transmission-model fit paths, removing edge bias near
  fit-range boundaries. (#608)
- Further physics/robustness fixes: phase-shift continuity, RML closed-channel
  gating, and a sample-thickness guard (#599, #607); joint-Poisson no longer
  reports convergence on an all-fixed-parameter fit (#575); energy-calibration
  coverage and a zero-valid-bin guard (#563).
- **ENDF parsing**: fixed a URR Case-B (LFW=1 / LRF=1) resonance-stream
  misalignment (#606), and now hard-reject unsupported MF=2 NIS>1 and LRF=7
  layouts instead of mis-parsing them (#576).
- **NeXus I/O**: validate the `time_of_flight` `units` attribute, fixing a
  silent 1000× rescale on files written with `units = "us"` (#561).

### Security

- Bumped `pyo3` and `numpy` 0.28 → 0.29, clearing two Dependabot advisories:
  **GHSA-36hh-v3qg-5jq4** (HIGH — out-of-bounds read in `PyList`/`PyTuple`
  `nth`/`nth_back`) and **GHSA-chgr-c6px-7xpp** (MEDIUM — missing `Sync` bound
  on `PyCFunction::new_closure`). No binding code changes were required. (#615)

### Documentation

- Claim-accuracy pass: every README / guide / rustdoc capability claim and
  SAMMY citation verified against primary sources (#610). Review-process
  metadata scrubbed from production comments; `spatial_map_typed` and the
  crate module lists documented; research-only scripts moved out of the tree
  (#614). Guide screenshots refreshed for the current GUI and a stale
  solver-settings caption corrected (#617–#619).

## [0.1.8] - 2026-04-27

### Added

- TENDL-2023 ENDF library with full MAT-table coverage (#508)
- GUI: optional fitting of the energy scale — TZERO + flight-path L scale (#501)
- GUI: vertically stacked image + spectrum layout in the Analyze step (#506)
- Counts-domain joint-Poisson (KL) fitting with 2D spatial-map integration and
  Python API parity (#450)
- Sparse empirical-cubature forward-model surrogate for multi-isotope fits, plus
  a scalar k=1 Chebyshev surrogate (epic #472: #479, #481, #482)
- VENUS Hf 120-min NeXus test fixtures (via the PLEIADES submodule)

### Changed

- Resolution broadening rebuilt around a reusable `ResolutionPlan`, compiled to a
  CSR `ResolutionMatrix` (~4.2× faster apply, bit-exact) and wired through the
  fixed-grid fit models (#467, #468, #470, #478)
- Two-pointer walk in `broaden_presorted` (~4.2× on VENUS) (#464)
- Energy-scale (TZERO) Jacobian: density-column plan cache + partial-GAL
  default (#469, #484, #498)
- KL "polish" pass now off by default (~100× faster single-spectrum fits) (#487)

### Fixed

- MLBW batch-API correctness + dispatch consolidation, gated against VENUS (#466)
- GUI: invalidate the cached fit when solver controls change (#507)
- ENDF: use the OS trust roots for IAEA fetches (#505)
- Spatial map: NaN-on-failure handling, config guards, and binding
  validation (#461)
- Refuse to silently collapse multiple rotation angles in the NeXus histogram
  loader (#463)

### Build

- Bump `rustls-webpki` (#477) and `rand` (#449)

## [0.1.7] - 2026-04-04

### Added

- Uncertainty estimation and propagation, Phases 1-4 (#446)
- Python bindings for NeXus histogram and event loading (#447)
- Resolution-aware analytical Jacobians (#445)

### Fixed

- Apply resolution broadening *after* Beer-Lambert, including the temperature
  path of `TransmissionFitModel` (#442 → #443, #444)

## [0.1.6] - 2026-03-23

### Added

- Unified typed fitting pipeline: a solver-agnostic `ForwardModel` trait, typed
  `InputData` constructors (`from_counts` / `from_transmission`),
  `UnifiedFitConfig`, and the `fit_spectrum_typed` / `spatial_map_typed` entry
  points (Python + Rust)
- True multi-level Breit-Wigner (MLBW) with a coherent U-matrix, replacing the
  prior SLBW-dispatch approximation
- SAMMY-style normalization and background fitting for transmission, plus a
  KL-native background model for counts data
- Counts + KL temperature fitting with analytical Doppler temperature derivatives
- Unresolved-resonance region: LFW=1 (energy-dependent fission widths) and all
  five ENDF interpolation laws (INT=1..5)
- Energy calibration (`calibrate_energy`) with resolution broadening
- Constrained isotope-group fitting (core, GUI, and a tutorial notebook)
- Analytical Jacobian for the Poisson solver (incl. a temperature derivative)

### Changed

- Consolidated the fitting stack on a single optimizer and API: removed the
  external L-BFGS-B solver and the legacy pre-typed fitting/spatial API (the
  Poisson/KL path now uses an analytic Gauss-Newton step with an internal
  finite-difference L-BFGS fallback)
- ROI spectrum averaging now uses inverse-variance weighting instead of an
  arithmetic mean
- `spatial_map` / `sparse_reconstruct` `n_total` now count *attempted* pixels,
  not only successes
- Wrapped large shared buffers (`sample_data`, `open_beam_data`,
  `spectrum_values`) in `Arc` to avoid per-pixel clones (#374)
- Project files now persist normalized uncertainty, dead-pixel masks, and the
  anorm / background maps

### Fixed

- RML phase-convention correction (+ documented SAMMY truth sources); MLBW phase
  convention + total cross-section regression
- JENDL-5 Eu-151/153 parse failure: deduplicated URR energy grid (#402, #411)
- Detectability SNR computation and resolution-grid handling
- GUI ENDF-fetch defects and chip layout (#403, #410)
- Data-integrity hardening: reject synthetic energy axes, count load errors,
  eliminate silent pixel drops

### Project

- Added `CITATION.cff`, `CONTRIBUTING.md`, `CHANGELOG.md`, a Code of Conduct, and
  a Zenodo DOI badge

## [0.1.5] - 2026-03-11

### Fixed
- Switched HTTP backend from `native-tls` to `rustls-tls` to eliminate
  OpenSSL runtime dependency on Linux clusters
- Fixed crates.io publish detection for already-existing crates
- Fixed PyPI sdist LICENSE file path
- Built Python wheels for all supported versions (3.10-3.13) on all platforms

## [0.1.0] - 2026-03-11

### Added

#### Cross-Section Physics
- Reich-Moore R-matrix cross-section calculation
- Single-Level Breit-Wigner (SLBW) formalism
- R-Matrix Limited (LRF=7) with KRM=2 and KRM=3 support
- Unresolved Resonance Region (URR) via Hauser-Feshbach
- Coulomb wave functions (Steed's continued-fraction method)
- Energy-dependent scattering radius (NRO=1 TAB1 interpolation)

#### Broadening Models
- Free Gas Model Doppler broadening (O(N*W) optimized)
- Resolution broadening: Gaussian (channel width + flight path) and
  tabulated instrument functions
- Joint temperature + density fitting with bounds-based preconditioning

#### Data Processing
- ENDF/B resonance parameter loading from IAEA (all evaluated libraries)
- 535 built-in MAT numbers in `endf-mat` crate
- TIFF stack and folder I/O with TOF normalization
- NeXus/HDF5 histogram and event data loading
- Energy rebinning (sum for counts, average for transmission)

#### Fitting & Analysis
- Levenberg-Marquardt optimizer with analytical Beer-Lambert Jacobian
- Poisson/KL divergence optimizer (analytic path preferred; L-BFGS-B available) for low-count data
- Parallel per-pixel spatial mapping via rayon
- Region-of-interest (ROI) spectrum fitting
- Trace-element detectability analysis with energy-window optimization

#### Python Bindings
- Full PyO3 API: cross-sections, forward model, fitting, spatial mapping,
  I/O, detectability, element utilities
- Type stubs (PEP 561) for IDE support
- 25 Python tests

#### GUI Application
- egui desktop application with guided 5-step workflow
- Landing page with decision wizard (6 pipeline configurations)
- Studio mode: three-pane result explorer with density maps
- Forward Model, Detectability, and Periodic Table tools
- Project file save/load (.nrd.h5) with embedded and linked modes
- Session persistence via eframe::Storage
- macOS DMG and pip-installable wheel distribution

#### Notebooks
- 17 Jupyter tutorials across 4 tiers:
  - Foundations (6): cross-sections, SLBW, Doppler, resolution, URR, transmission
  - Building Blocks (6): ENDF loading, element utilities, fitting, multi-isotope,
    custom resolution, TIFF I/O
  - Workflows (4): enrichment analysis, trace analysis, forward model, spatial mapping
  - Applications (1): full 2D isotopic density mapping demo

#### Infrastructure
- CI/CD: cross-platform tests (Linux, macOS, Windows), coverage, rustdoc
- Publish pipeline: PyPI, crates.io, GitHub Releases, Homebrew cask
- Documentation site: mdBook user guide + rustdoc API reference on GitHub Pages
- SAMMY validation suite: 43 test cases validated against SAMMY reference code

[Unreleased]: https://github.com/ornlneutronimaging/NEREIDS/compare/v0.3.0...HEAD
[0.3.0]: https://github.com/ornlneutronimaging/NEREIDS/compare/v0.2.2...v0.3.0
[0.2.2]: https://github.com/ornlneutronimaging/NEREIDS/compare/v0.2.1...v0.2.2
[0.2.1]: https://github.com/ornlneutronimaging/NEREIDS/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/ornlneutronimaging/NEREIDS/compare/v0.1.8...v0.2.0
[0.1.8]: https://github.com/ornlneutronimaging/NEREIDS/compare/v0.1.7...v0.1.8
[0.1.7]: https://github.com/ornlneutronimaging/NEREIDS/compare/v0.1.6...v0.1.7
[0.1.6]: https://github.com/ornlneutronimaging/NEREIDS/compare/v0.1.5...v0.1.6
[0.1.5]: https://github.com/ornlneutronimaging/NEREIDS/compare/v0.1.0...v0.1.5
[0.1.0]: https://github.com/ornlneutronimaging/NEREIDS/releases/tag/v0.1.0
