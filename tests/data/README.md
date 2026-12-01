# NEREIDS Test Data

The ENDF, SAMMY and synthetic fixtures in this directory support the Rust and
Python tests. Large PLEIADES fixtures are optional local research data, not a
submodule or a dependency of the test suite.

## Optional PLEIADES data

`tests/data/pleiades_data/` is ignored. Existing local checkouts and project
saves can remain there. A normal NEREIDS clone does not fetch these files.

The external PLEIADES test-data repository is
<https://code.ornl.gov/sns-hfir-scse/infrastructure/test-data/pleiades_data>.
Its `LANL-ORNL_example.tif` contains synthetic transmission images, which
are not raw open-beam/sample counts and cannot be supplied to the counts
likelihood. Its VENUS Hf sample and open-beam HDF5 files contain raw counts
in rustpix NeXus format. Their time-bin edges and run charge ratio must be
supplied to a counts fit.

The VENUS fixtures are a 256×256 crop of a private measurement cube, with
4367 time bins and a nominal flight path of 25 m. The HDF5 files do not
store proton charge; the original run's approximate sample/open charge ratio
was 5.98. This approximate value is provenance, not a measured calibration
for another run. Regeneration requires the maintainers' private source data
and extraction tooling.

## venus/aggregated_hf_120min.npz

The retained aggregated VENUS Hf spectrum has `energies_ev`, `sample_counts`,
`open_beam_counts` and `pc_ratio`. It comes from the same private measurement
cube. An energy-center array is not a substitute for the original time-bin
edges required by the counts API; this archive is research evidence, not an
end-to-end counts-fitting validation fixture.

## sammy-ta181

`crates/nereids-pipeline/tests/sammy_ta181_oracle.rs` compares NEREIDS with
these SAMMY references for VENUS Ta-181 thermometry. S2 compares the free-gas
transmission and its slope per K, folded over the bins with only the prompt
Ikeda-Carpenter term (α = 2 per µs, R = 0). S2b fits the temperature with
`fit_counts` to counts made from the S2 references. S3 calibrates the pulse with
`PulseCalibration::new` on counts made from SAMMY's crystal-lattice transmission
at 296 K, with the S2 pulse and the phonon spectrum `../sammy-clm/taper.clm`.

| File | Content |
|---|---|
| `Ta-181-mf2.endf` | MF1 MT451 and MF2 MT151 of ENDF/B-VIII.1 MAT 7328, with the CRLF bytes of the tape (MD5 `e9cae860785d7ea503430300e4428663`). |
| `s2_rpi_alpha2.txt` | SAMMY transmission at each VENUS bin centre, at 299, 300, 301, 1099, 1100 and 1101 K. |
| `eps_s.txt` | SAMMY's convergence at 300 K and 1100 K. |
| `s3_clm_rpi_alpha2.txt` | SAMMY crystal-lattice transmission at each VENUS bin centre, at 295, 296 and 297 K, to phonon order 1600. |
| `eps_s3.txt` | SAMMY's S3 convergence at 296 K: from phonon order 1600 to 3200 over all the bins (`eps_L`), and from NXTRA 29 to a run of NXTRA 99 on each of 7.8–9 and 190–200 eV alone, over its bins (`eps_S`). |
| `generate.py` | Writes the files above: `--set s2` the S2 files, `--set s3` the S3 files, both by default. |

The bins are t_j = 1.12 + 0.16 j µs (L = 25 m) with a centre energy from 7.8 to
200 eV. SAMMY is `8.1.pre-b1 - 0aa6ee20` (`sammy` MD5
`ef403c81ef531ae3511eb007f6c0080e`). Its RPI input has a 1 ns burst, which
selects the general RPI routine. Without a burst, `Chantd`
(`src/rpi/mrpi6.f90`, line 758) multiplies the small-delay kernel by an extra X.

```sh
python3 tests/data/sammy-ta181/generate.py endf <ENDF/B-VIII.1 Ta-181 tape>
python3 tests/data/sammy-ta181/generate.py sammy <sammy executable> <work directory> --jobs 8 --set s2
python3 tests/data/sammy-ta181/generate.py sammy <sammy executable> <work directory> --jobs 8 --set s3
```

### Phase 1 forward-model checks

Check 1 (`check1_the_4_28_ev_line_matches_sammy_rpi`) and check 3
(`check3_lattice_matches_the_independent_reference`) are in
`sammy_ta181_oracle.rs`; check 2 (`check2_counts_match_the_independent_fold`) is
in `crates/nereids-pipeline/src/counts_fit.rs`. SAMMY is `8.2.b4` from RNSD/SAMMY
commit `c974c02c`; each SAMMY file records the executable's MD5.

| File | Content |
|---|---|
| `p1a_rpi_alpha2.txt`, `p1a_rpi_alpha2_eps.txt` | Check 1: SAMMY free-gas transmission with the RPI prompt term over the 4.280412 eV window, at 299–301 and 1099–1101 K in ½ K steps, and its change from NXTRA 29 to 99. |
| `p1b_counts.txt`, `p1b_counts_eps.txt`, `p1b_jacobian.txt` | Check 2: expected open and sample counts per bin, their numerical-change estimates, and the counts' derivatives with respect to the pulse numbers, t0 and L. |
| `p1b_precision.json` | Check 2: measured count and derivative error estimates, units, generation levels, build identities, and source/input/output hashes. |
| `p1c_lattice_reference.txt`, `p1c_lattice_reference_eps.txt` | Check 3: lattice transmission without instrument, Debye θ_D = 240 K, recoil E/A, at 300.79–302.79 and 1092–1094 K in ½ K steps, and its change on a refined run (Fourier step halved and period doubled, one-phonon panels doubled, σ every 1e-5 instead of 2e-5 eV). |
| `generate_phase1.py` | Writes the check 1 files with SAMMY. |
| `counts_reference.py`, `counts_kernel.py` | Write the check 2 files from SAMMY's transmission without instrument, with no NEREIDS code. |
| `lattice_reference.py` | Writes the check 3 files from NEREIDS's unbroadened cross section, with its own lattice broadening; `check` compares its kernel with the spectrum's cumulants. |

```sh
python3 tests/data/sammy-ta181/generate_phase1.py <sammy executable> <work directory> --jobs 16
python3 tests/data/sammy-ta181/counts_reference.py write <sammy executable> <work directory> --output <new result directory> --h5dump <h5dump executable> --jobs 16
cargo run --release -p nereids-physics --example unbroadened_total -- tests/data/sammy-ta181/Ta-181-mf2.endf 0.05 1e-5 20495001 <sigma file>
python3 tests/data/sammy-ta181/lattice_reference.py check 5.05e-2
python3 tests/data/sammy-ta181/lattice_reference.py write <sigma file> 5.05e-2 --jobs 20
```

Run them on an analysis server: the SAMMY runs take hours, and the scripts need
numpy (check 2 also scipy and numba). By default, the SAMMY writers accept only
the historical executable with MD5 `091b34fa0229a5793918956006e23f68`, SAMMY
8.2-beta4 built from RNSD/SAMMY commit `c974c02c`.

The count writer also accepts `--build-manifest <JSON file>` for an audited
rebuild. The manifest must contain `source_commit`
`c974c02c5ccf4ae81f1114ce92d95d9b490236d1`, `version` `8.2.b4`, and the executable's
`executable_md5` and `executable_sha256`. Check the source and build logs before
using this manifest: matching hashes alone do not prove its source claim.
The check-1 writer still requires the historical executable.

The count writer requires HDF5 `h5dump`. Give its path with `--h5dump`, or put it
on `PATH`. It reads binary transmission from the initial calculation in each
`SAMMY.H5`. It checks the dataset type and shape, physical metadata, exact
requested energies, and agreement with every transmission printed in
`SAMMY.LST`. Missing or incompatible binary output is an error. The writer
records the reader identity and case-file hashes with the reference.

The integration weights use the energy values serialized for SAMMY. Thus the
quadrature and transmission evaluation use the same nodes. This supports the
count-reference checks for temperature and coupled density; it does not change
the production fitting law.

The count writer preserves previous run directories and writes to a new output
directory. It evaluates SAMMY separately on each integration grid and measures
grid, NXTRA, finite-difference step, and pulse-tail changes. Its
`p1b_precision.json` stores these estimates, parameter units, build identity,
software versions, generation arguments, and source/output hashes. Absolute
changes are summed; they are not independent random errors or rigorous bounds.
Check an additional refinement level before accepting numerical convergence.
The nuisance derivatives allow up to 14 step halvings. They require agreement
at three successive steps within `1e-3` of the largest derivative. An unresolved
derivative is an error; the refinement limit does not relax this criterion.

With `--nocapture`, the checks emit `ORACLE ` followed by one JSON object per
comparison. Each criterion has a `pass`, `fail`, or `unjudged` status. A pass
requires measured reference precision and sufficient model numerical precision.
The object records the discrepancy, limit, and model error estimate. Numerical
precision has its own status: a failed precision check leaves accuracy unjudged
and can fail the test. Check 3 estimates model error from its disagreement plus
reference error, rather than from grid refinement. Check 2
also reports when its grid cap changes the diagnostic error budget from one
tenth to the full mark. That change does not qualify the stricter accuracy mark.

The check 2 fixture includes measured precision for all ten sample temperatures,
the open counts, and the 39 reference derivative columns. The required
4.280412 eV window qualifies at 300 K and 1100 K under the original reference
and model numerical-precision criteria. Additional integration-grid and SAMMY
resolution levels were checked over all 11,799 bins of this window, with the
full incident-energy support and pulse tails retained. The level differences
are error estimates; they do not establish rigorous remainder bounds.

The mandatory window also requires the manifest's `third_level_counts` record.
It binds the three tables and exact selected row indices to the measured
grid 0/1/2 and NXTRA 3/7/15 changes at both central temperatures. Each next
change must fit its existing count-error component. Missing, mismatched, or
failing evidence prevents qualification. This record supplements the
temperature-stencil and derivative checks; it does not replace them.

The mixed-build reference records binary input equality at the two same-grid
central temperatures. The original and capacity-patched SAMMY theory, energy,
and condition arrays agree bit for bit. Their deterministic count-operator
change is therefore zero. The record binds both HDF5 files, datasets, inputs,
executables, and reader. Rounded text equality alone is insufficient. These
acceptance records attach retained measurements; the original table bytes and
generator identities remain unchanged.

The validation run reports 143 comparison records and 323 criteria: 307 pass
and 16 remain unjudged. All open-count, temperature-slope and nuisance-derivative
criteria pass. The unjudged criteria below exceed the model's required numerical
error budget at its grid-point cap, although their observed discrepancies are
below the accuracy limits. Their accuracy remains unqualified.

| Resonance (eV) | Unjudged criteria at 300 K | Unjudged criteria at 1100 K |
|---|---|---|
| 144.3484 | Temperature-equivalent bias | Count residual |
| 157.2021 | Temperature-equivalent bias, count residual | Temperature-equivalent bias, count residual |
| 159.8176 | Temperature-equivalent bias | Temperature-equivalent bias, count residual |
| 178.5673 | Temperature-equivalent bias, count residual | Count residual |
| 182.6311 | Temperature-equivalent bias | Temperature-equivalent bias, count residual |
| 185.5322 | None | Count residual |

The nominal and refined spectra use audited builds of the pinned SAMMY source.
The refined build extends the `Pointr` index capacity in
`sammy/src/dat/mdat4.f90`: `K(20)` becomes `K(bit_size(0))`, and `DO I=2,20`
becomes `DO I=2,size(K)`. The manifest records both build identities, the patch,
dependency revisions and IPQ execution. This validation applies to the retained
forward cases and does not qualify every SAMMY mode.

These are forward-model comparisons with a controlled Ta-181 reference.
They do not establish experimental temperature accuracy or identify an SNS
measurement error. Check 3 can also leave criteria unjudged when its reference
error is too large. Read criterion coverage as well as the test exit status.

### Calibrated lattice temperature chain

`crates/nereids-pipeline/tests/lattice_thermometry.rs` uses
`sammy-ta181/lattice_chain_reference.json` for a 301.79 K calibration and a
1093 K reading. Both use Ta-181 with the controlled Debye spectrum θ_D = 240 K,
recoil E/A, density 7.04e-4 atoms/barn, and exact 25 m clock geometry. The pulse
has α = 2/µs, β = 0.5/µs, and storage fraction R = 0.2. The detector records all
arrivals in 0.5 µs bins from 800 to 950 µs. There is no background or first-hit
loss. The beam is constant at 1e7 counts/µs.

`lattice_chain_reference.py` combines the independent lattice calculation with
an analytic Ikeda–Carpenter CDF and Simpson integration over flight time. It
stores two numerical levels. It also checks the kernel's mass, mean, and
variance against the analytic spectrum moments. The input unbroadened cross
section is shared with NEREIDS. Thus this test cannot independently validate
that component or the recoil convention. The G(t) table and its quadrature
are unchanged on refinement. The refinement change is a precision estimate,
not a rigorous bound on every numerical error.

The test rounds expected counts to integers; it does not draw Poisson noise.
It uses controlled calibration uncertainties of 0.1 K and 0.1% in density.
The calibration foil and heated specimen are separate synthetic specimens with
equal nominal density. Acquisitions and density measurements are independent;
no shared realization or shared error is modeled.
It checks the recovered pulse against its generating truth with joint squared
distance dᵀC⁻¹d ≤ 1. It fits α and R jointly, preserves their correlated prior through calibration
JSON, and fits the heated temperature from 0.8 and 1.2 times its truth. The
reading uses the exact geometry specified by this fixture. It checks temperature
bias below 0.5 K, start dependence below 0.05 K, and the change from reference
refinement below 0.05 K. Fixed-pulse and free-pulse controls check that calibration
retains both uncertainty and information. This is not a noise-coverage test or
an empirical accuracy claim for SNS data.

```sh
cargo run --release -p nereids-physics --example unbroadened_total -- tests/data/sammy-ta181/Ta-181-mf2.endf 0.05 1e-5 20495001 <sigma file>
python3 tests/data/sammy-ta181/lattice_chain_reference.py <sigma file> <output JSON> --narrowest-width-ev 5.05e-2 --sigma-source-commit <commit used for unbroadened_total>
cargo test -p nereids-pipeline --test lattice_thermometry -- --nocapture
```


The lattice fixture records hashes of its generator sources. If a source
changes, regenerate the fixture with the recorded cross section and scalar
inputs. Then regenerate `first_hit_reference.json` from that lattice fixture
with `first_hit_reference.py` and NumPy 2.5.5. The first-hit generator fixes its
seed, trigger count and shutters. Retain and compare the old counts; do not
update only a hash to bypass the provenance checks.

## sammy-clm

`crates/nereids-physics/tests/lattice_doppler.rs` compares NEREIDS with these
SAMMY `8.1.pre-b1 - 0aa6ee20` runs for U-238 from 6.4 to 6.9 eV. The inputs
are `clm.inp`, `u238.par` and `grid.dat`, and the crystal-lattice runs also
read the phonon spectrum `taper.clm`. The S3 runs of `sammy-ta181` read it too,
with its phonon order set by their `generate.py`.

| File | Content |
|---|---|
| `answers.txt` | Columns 1 and 4 of `SAMMY.LST` for `clm.inp`, and column 2 of `SAMUNB.DAT` at those energies for `clm.inp` with `PUT UNBROADENED CROSs sections into plot file` after its clm line. |
| `free_gas.txt` | Columns 1 and 4 of `SAMMY.LST` for `clm.inp` without its clm line. |

## debye-teff

`crates/nereids-physics/tests/debye_effective_temperature.rs` compares
`PhononSpectrum::effective_temperature_k` for Debye spectra with the continuous
integral. `integral.py` prints the four reference values, θ_D = 225 and 240 K at
300 and 301.79 K, computed with mpmath at 30 digits and printed to 12 significant
digits.
