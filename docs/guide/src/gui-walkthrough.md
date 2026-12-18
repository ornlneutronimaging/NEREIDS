# Fit a spectrum and inspect a map

This walkthrough starts with a sample stack and a matching open beam. The example
uses simulated counts for Fe-56 and F-19 on a 16 × 16 detector with 240 time
bins. Use your own acquisition settings for measured data.

## Home

Launch `nereids-gui` and choose **Open data**. To resume an analysis, use
**Open project** or select a recent project. **Help** lists the keyboard
shortcuts and lets you change text size, contrast, motion and theme.

On Linux, the file picker and Help links start without open project files so
they cannot keep a project locked after you close it. If the desktop is
unavailable, choose files in the built-in browser. If desktop launches are
blocked, Help offers the documentation link and log path for copying.

![Home with Open data and the recent projects list](images/counts-home-light-1440.png)

## Load

Select the sample TIFF stack and choose **Sample counts**. In **Spectrum
file**, select the time axis and choose **Axis values**. For a file of
frame start times in seconds, choose **Frame starts in seconds**. This
converts the times to microseconds and extends the final interval using the
preceding width.
The example has 241 bin edges for its 240 frames. Use **Choose open beam**
and select the open-beam stack taken on the same grid. Check the file names
and any chunk messages before choosing **Continue to Set up**. Matching
acquisition chunks are summed for counts. Pre-normalized TIFF files are
concatenated and the panel identifies inconsistent chunks.

On reopening a linked project, choose the spectrum format again to load the
stacks, even if the project contains bin edges. If a normalization or fit is
present, choose **Cancel** to keep it or **Replace** to reload the data.

When a replacement needs a unit or angle, the current data stay in use until
you finish the choice. Replacing the open beam clears the normalization,
detected pixels, fit and map. Each file keeps its own detector mask. A pixel marked unusable in
either file stays out of the fit even with automatic detection off. Clearing
the beam removes only its mask.

**Input kind** applies to one TIFF sample. Choose again for another TIFF.
A subsequent NeXus file can open as a histogram or as events.
The current spectrum stays active while a replacement awaits its format.
For transmission centres, choose **Energy (eV)** before or after **Axis values**.
Cancelling discards the pending file and its unit together.
Choose **Cancel spectrum change** to keep the current axis or **Change
format** to read the same file with a different interpretation.

![Load with a sample, spectrum axis and open beam](images/counts-load-light-1440.png)

If a file has moved, the report explains why the load stopped. Use
**Choose another sample** to select the file at its current location.
**Show log** gives the details. **Copy report** prepares a summary for support.

![Load report for a missing TIFF file](images/counts-failure-missing-tiff-light-1440.png)

Opening a file selects the fit panel for that measurement. Counts and
Transmission keep their own temperatures, bounds and other fit settings.
A temperature awaiting confirmation stays blank until you enter it.

For an already normalized stack, select **Pre-normalized transmission**.
When replacing that stack or its spectrum, choose time or energy for the new
axis before accepting **Axis values**. Frame starts always use seconds.
Supply uncertainties for each observation or explicitly choose an unweighted
fit. **Reload files** clears the uncertainty data. It keeps an unweighted
choice only for the same stack and axis. For a fresh input, choose again.
Unweighted fits scale the reported errors by the residual variance.

When you replace a file, finish the questions about that file before
continuing. If you cancel or the load fails, the previous data and their
settings stay together. For example, choosing a time unit keeps the angle
you just selected for that beam. When reloading or binning both files,
**Replace** starts the change. Cancelling at either question keeps both
original files, the normalization and the results together.

If a NeXus time axis lacks units, choose the detector time unit separately
for the sample and open beam. Load displays each entered unit and offers
**Change** to reload the data with a different unit. The log records the
answer and the file. Projects and sessions reuse the answer only for the same
path, file contents, input kind and arm. If the file changed or an older
project lacks a fingerprint, confirm the proposed unit for an unlabelled axis.

If both histogram units are wrong, choose **Clear open beam**. This forgets
the beam unit. Change the sample unit first, then choose the beam again
and enter its unit. Follow the same order after reopening a linked project.

**Reload files** reads the flight path and time offset again. If a histogram
has changed, choose its angle again. A change to either measurement clears
its charge and the exposure ratio. Check **Exposure and masks** before fitting.

After loading, compare the time units and the number of events kept for
each file. Different units are allowed. If the window keeps no sample or open-beam
events, check both time units, the binning window and the detector dimensions
before trying again.

**File offset subtracted** beside a zero
origin means the reader subtracted the recorded offset from the axis.
The origin was not measured. Earlier NeXus projects and sessions keep a saved
zero and warn when the offset correction cannot be verified.

For a NeXus histogram with multiple rotation angles, enter a zero-based
**Angle index** and choose **Use this angle**, or choose **Sum all angles**.
Choose separately for the sample and open beam. If you use one sample
angle and sum several beam angles, enter the exposure ratio for those
selections. With equal exposure per angle, summing two beam angles doubles
the beam exposure. The log records the choices. Projects keep embedded
data and ask again when you reload linked files.

For a NeXus event file, enter **Bins**, **Start** and **End** before
choosing the open beam. The times are in microseconds. Check the detector
size. Without a histogram shape in the file the starting size is 512 × 512.
Use **Expert** to change the width or height. Enter the **Flight
path** in metres to check the energy range before choosing **Bin events**.
If the event file changed and its earlier offset blocks the start, choose
**Check the file offset again and bin**. The preview subtracts any recorded time offset and labels a nominal zero
time origin before binning if the origin is unknown. After binning a
file with an offset, check the recorded correction and the time origin.
Choose a start later than the file offset plus the displayed origin.
If two files use the same window but their time axes differ, check the
recorded offsets. A project keeps detector dimensions even if you have
yet to enter a window. At 25 m with zero time corrections,
a start of 1000 µs excludes energies above 3.27 eV. A saved window matching
the old preset requires confirmation by re-entering it before binning again.

Enter **Time origin** in **Bin** if the detector clock starts before zero.
The first raw edge minus the file offset must be later than the time origin.
Changing the origin leaves the selected raw window in place.

## Set up

The forward model and detectability tools start with no instrument response
selected. Choose a **Pulse family** in each tool, including **None** for no
instrument broadening.

Enter the **Flight path** in metres and **Time origin** in microseconds.
The example uses 25 m and 2 µs. Choose **Add Isotope...**, select Fe and
Fe-56, then choose **Add selected**. Open **Add isotope or element** and choose
**Add Element...** for natural fluorine. Select F and choose **Add F Group**.
Wait for both entries to say **Loaded**.

**Family** starts blank. Choose a response to continue. Select **None**
only when you intend to fit without broadening. If a project or session has
no recorded response, choose one again when reopening it.

For a reference measurement, open **Calibrate from a reference sample**.
Enter the reference free-gas effective temperature in kelvin and each known density in atoms/barn.
These fields start empty. Calibration holds them fixed and leaves the sample
temperature and density starting values unchanged.
Rebinning, reopening the same sample and failed file opens keep these entries.
Resuming settings checks saved source fingerprints in the background.
A warning keeps the reference entries available. Successfully loading
a different sample clears them, including a file replaced at the same
path. An earlier session can establish a fingerprint only where it
stored a readable path. Changing components requires new densities.

A response loaded from a file must cover the energies contributing to
the spectrum. To allow an extension, select **Use nearest kernel outside
the table**. When restoring settings alone, choose the table file again.
A linked project keeps the path. The result lists the affected energy ranges.
Choosing a different pulse removes the reference calibration. Calibrate
again to apply reference corrections. Cancelling the choice or choosing
an unreadable file keeps the current pulse and calibration.

After **Resume**, you can save the project before fitting. The project
keeps the six moderator settings, the chosen energy grid and your choice
of whether to use the nearest pulse outside the grid.

The simulated pulse uses the **Gaussian** family, a timing width of 1 µs
and a path width of 0.01 m. Choose the pulse model appropriate to your
instrument. Continue to **Normalize**.

![Set up with geometry, isotope densities and Gaussian widths](images/counts-setup-light-1440.png)

## Normalize

New projects and sessions preserve charges entered as 1 and 1. Older files
cannot distinguish this pair from untouched fields. The GUI clears both legacy
charges and keeps any explicit ratio. Without a ratio it asks for exposure.

Enter both proton charges or the sample-to-open-beam **Exposure ratio**.
A saved analysis can record an assumption of equal exposure. The project
keeps those results and warns about the assumption. Check the exposure
inputs before fitting again. Inspecting a saved map pixel uses the recorded
exposure and parameter values. It leaves the fit and exposure controls unchanged.

The ratio takes precedence. Enter **1** for this equal-exposure example.
Choose **Normalize**. Inspect the transmission preview and move the time-bin
slider to check another frame. If you supplied transmission directly, use
**Prepare transmission**. Check the masked-pixel count before continuing.

![Transmission preview and spectrum after normalization](images/counts-preview-light-1440.png)

## Analyze

Choose **Pixel** as the fit target and click a pixel on the detector image.
The spectrum follows your selection. The estimator follows the input.
**Counts** fits the sample and open beam together, including bins with
sample counts and zero open-beam counts. **Transmission** fits supplied
transmission data. Saved fits of paired ratios remain visible. Fitting
the pair again uses the counts likelihood. Supplied transmission reports
state that the weights cannot be checked against counts. Choosing an
unweighted fit scales the errors by the residual variance.

A resumed session keeps each panel’s temperature and fit window separately.
Confirming one temperature clears the reminder for that panel alone.

If a saved input has no entry marker and holds a preset of 296 K or
293.6 K, the notice identifies the panel and the saved value. Enter that
value to confirm it or supply another temperature. A free start stays free
with its saved bounds. Completed fits retain their recorded temperatures.
Saving a project or session keeps unconfirmed temperature and charge presets
separate from fit inputs. Their notices survive reopening until you enter
values. A shared temperature from a schema 1.0 project needs confirmation
in each panel. The reference prompt remains until the temperature and a
density for each compatible component have been entered. If the confirmation
record is unreadable, the project opens with a warning. Enter any missing
values before fitting.

Enter **Free-gas effective temperature** in kelvin. Leave it fixed or select **Fit free-gas effective temperature** to use it as a starting value. Use **Limit fit window** to
restrict the energy interval. Choose **Fit pixel** or press Cmd/Ctrl + Enter.
Esc cancels a running job.

![Analyze with a selected pixel, density controls and measured counts](images/counts-analyze-light-1440.png)

## Results

In **Expert**, **Show transmission ratios from count fit** divides each sample count by
the exposure-scaled open beam. The fitted curve uses the two predicted
counts, including detector backgrounds. A zero denominator leaves the
ratio undefined. **Show transmission differences** plots the observed
ratio minus the predicted ratio for included bins. Both views keep the
count likelihood, fitted parameters and deviance unchanged.

Inspect the fitted curve and the densities in atoms/barn. The ± values give
standard errors. A positive standard error sets the last displayed decimal
place of the estimate. For example, **0.000 ± 0.013** can represent a small
negative estimate consistent with zero. A shared exponent applies to both
numbers. Exact halfway values round to the nearest even last digit.
If matching the error would require more than 17 significant digits,
each number gets its own exponent to keep the label short without losing
precision. Display rounding leaves stored results and exports unchanged.

For version 1 projects, Poisson KL gives a deviance only with a recorded
open beam and no estimated uncertainties. Transmission uses χ². With
estimated uncertainties, Poisson KL used unit weights without rescaling
the errors. A missing solver leaves the statistic unnamed.
The selected panel cannot identify a saved result. HDF5 map exports use
`reduced_deviance` for a saved counts map without the full report and
`reduced_statistic` when the statistic is unknown. When its
kind is unknown, the label reads “Fit statistic per degree of freedom”.
Switching panels leaves the label unchanged.

Counts fits show deviance and degrees of freedom. For sparse counts,
deviance per degree of freedom can differ systematically from one even
when the fitted model is correct. The conditional mean and standard
deviation (SD) use the observed total *N* in each included bin. Given
*N*, the sample count is binomial with probability set to the fitted
sample fraction. The reference adds the bin means and variances, treating
those fitted probabilities as fixed. Fitting can lower the deviance.
The distance is descriptive and does not give a goodness-of-fit probability.

A search stopped before convergence shows the observed statistic alone.
For a single trial the calculation uses the two exact outcomes.
For larger totals it sums probabilities from the mode outwards. If the next
weight is *w* and its ratio to the current weight is *r* < 1, the remaining
mass is at most *w*/(1 − *r*) because subsequent ratios decrease. The
maximum deviance is *M* = −2*N* log(min(*p*, 1 − *p*)). Each tail stops
when *M*² times the mass bound falls below machine epsilon times the
smallest of one, the weighted sum and the weighted sum of squared
deviations from the mean. The mode weight is one. This bounds the omitted first and second raw moments
before normalization. Deterministic bins contribute zero. Each bin takes
at most *N* + 1 terms and constant space. Missing spectra, nonzero additive
detector backgrounds and totals of 2^53 or more preclude this comparison.

Transmission fits show χ² per degree of freedom. With supplied Gaussian
errors and *n* positive degrees of freedom the approximate reference is
1 with standard deviation √(2/*n*). For example, reduced χ² of 2 with
8 degrees of freedom is two standard deviations above 1. This assumes
independent observations and a suitable model. Bounds can affect the
comparison. Unweighted fits, fits stopped at round-off and saved values
without degrees of freedom have no reference. Check **Residuals** for
structure the model missed and **Provenance** for the settings used.

![Results showing the fitted spectrum and parameter estimates](images/counts-results-light-1440.png)

Return to **Analyze**, set the target to **Map** and choose **Fit map**.
When both results are available, use **View** to switch between **Single fit**
and **Map**. In the map view, select an isotope in **Map** to inspect its density.
Choose **Fit status** and select a pixel to read its status. **Summary**
counts converged fits, stops at round-off, failures, masked pixels and
cancelled or unvisited pixels separately. Older maps without detailed
outcomes use a convergence mask of the same shape as the density map,
then a saved count. If neither is available, the count is unknown.
The total is omitted if it is zero or smaller than the number of known
outcomes. The bound
and undetermined counts include both converged fits and stops at round-off.
A pixel counts once in each applicable category. A transmission fit may
have undetermined parameters. A singular information matrix in a counts
fit instead counts as a failed pixel.

The summary and its Markdown export use finite values at converged pixels,
including those on a bound and excluding stops at round-off. Each pixel
has equal weight. Pixel errors can be correlated, so the spread across
pixels is not a standard error of the mean.

![Density map and the spectrum of the inspected pixel](images/counts-map-light-1440.png)

If the fit recorded an exposure, entering a different ratio marks the
result as changed. Equivalent charge pairs and ratios give the same check.

If you change an input, the previous result stays visible. Here the flight
path changed. Choose **Fit again** to use the new settings, or undo the
edit with Cmd/Ctrl + Z. Exporting a stale fit retains its original settings.

![Results with a changed flight path and the Fit again action](images/counts-stale-fit-light-1440.png)

Choose **Export**, select a folder and choose **Export results**. Use
**Save** to keep the project. Embed the data if the original files will
be unavailable when you reopen it.

Projects and sessions use schema 2.2. Opening a 1.0, 2.0 or 2.1 project
leaves the original intact. Save under a new name to keep an older copy.
Saving creates a separate session. Older builds keep the original,
including settings the new build cannot read. Changes in one build
do not update the other copy. If a newer schema is reported, open the file with the version
that wrote it or a later one.

Saving applies your edits, including deleted
masks, changed isotopes and the choice to link or embed data. When upgrading,
review the retired settings in the save dialog. The file may lose legacy
analysis mode, spatial binning, solver choices, background switches, count
ratio, polishing overrides, beam shape and its knot settings. Choose a new name to retain the old copy.

If the destination has unknown keys from a different writer, saving stops
before replacement. Save under a new name to keep both projects. This also
protects an unreadable text map, unknown fields in cached evaluations
and masks with unsupported format versions. An unrecognized or damaged
session remains in storage. Check the notice on the opening screen.

Existing readers cannot gain these warnings. Builds limited to 2.1
reject 2.2 projects with a generic error. NEREIDS 0.3.0 reports a missing
group. An older build may silently omit fields from another build's 2.1
files. Check the isotope convention before recomputing a density.

The fit and settings JSON exports and the MCP workflow summary carry
`schema_version` and `writer_version` at the root. Check these before
reading the results. The Markdown report lists both. TIFF labels remain
a key-to-label dictionary and the image planes contain only data.

If a saved temperature start falls outside the recorded limits or the
chosen fit contradicts the recorded comparison, the project opens with a
warning. The map values remain available without the suspect retry details.

When a declared two-dimensional pixel mask has the wrong shape, the GUI shows both
dimensions and opens a read-only view. Expand **Fit settings**, **Fit
report**, **Map report** or **Calibration report** to inspect the saved
records. No mask is applied. You cannot fit or save from this view.
This view cannot display legacy result arrays in version 1.0 or 2.0 projects.
Choose **Close read-only project** to return to your session, then reload
the measurement with a matching mask.

The project records SHA-256 over the complete bytes of the sample, open
beam, spectrum, uncertainties and tabulated pulse files. Each visible TIFF
in a chosen folder has its own digest. Keep the files unchanged while
loading. Checking a large event file reads it once more.

On opening a linked project, a warning names changed or unavailable
files. Saved inputs and results stay in the project. Check the named
files before reloading. An older project has no comparison at first.
The next save records the sources observed on opening, where available.
Those digests cannot establish which files the original analysis used.

The fitted curve breaks wherever a bin was left out. If a fit reaches a
limit, the other errors assume that term stays at its limit. In read-only
recovery, **held from region** identifies a value fitted to the whole
region and then held for individual pixels. Select a failed pixel to read
its recorded reason.

Linked and embedded projects keep each fitted pixel’s conditional covariance,
terms that made an error unavailable and any extra temperature start.
A report opened without the measurements retains these checks. If a record
is absent, the check was not evaluated. Resuming settings keeps an archive
of the checks separate from the current measurement and its results.

A project with a map stored as text opens with a warning. The reader skips
the text map and keeps readable fit and calibration reports. Run the map
again and save it under a new name to keep the original file.

If the saved fit inputs are missing or unreadable, **Results** and **Export**
mark the inputs as unknown. Check the pulse, weighting and uncertainty
settings before fitting again. Saving the project keeps the missing inputs
unknown. The GUI checks the saved settings and compares exposure only
when one was entered.
To inspect a weighted transmission map pixel without a matching uncertainty
revision, fit the map again.

A new fit records the pulse table it used. If you refit a spectrum and keep
an earlier map, each keeps its own table fingerprint. A changed source can
therefore still be reported for the map. A reference calibration keeps the
sources of the reference measurement when you open another sample.

## Regenerate the figures

From the repository root, run the headless gallery with a graphics adapter
available. The gallery writes an index and copies the full 1440 × 900 light
frames for this chapter into the guide.

```sh
NEREIDS_GALLERY_DIR="$PWD/target/gui-gallery" \
NEREIDS_GUIDE_DIR="$PWD/docs/guide/src/images" \
RUST_TEST_THREADS=2 cargo test -j 2 -p nereids-gui --bin nereids-gui \
  --features gallery walkthrough::surface::input_round_trips -- --ignored --exact
python3 scripts/check_guide_images.py
```
