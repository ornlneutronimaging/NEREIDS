# Fit a spectrum and inspect a map

This walkthrough starts with a sample stack and a matching open beam. The example
uses synthetic Fe-56 and F-19 resonances on a 16 × 16 detector with 240 time
bins. Use your own acquisition settings for measured data.

## Home

Launch `nereids-gui` and choose **Open data**. To resume an analysis, use
**Open project** or select a recent project. **Help** lists the keyboard
shortcuts and lets you change text size, contrast, motion and theme.

If you have unsaved work or a running job, closing the window or choosing
**Quit** on a Mac opens **Close project?** Choose **Cancel** to keep working.
Changing a setting back still counts as an edit until you save. If you edit
while saving, the window stays open so you can save those changes too.
The status bar and **Close project?** show the percentage of image data saved.
If the question interrupts logout or shutdown, start it again after closing
NEREIDS. Save before logging out on Linux, where the desktop may end the
session without asking applications to close.

The solver checks for **Cancel** between iterations, during Moderator response
construction and while sampling cached transmission sources. Wait for **Stopping**
to disappear before starting the same job again.

This version opens projects in format 2.1. For 1.0 or 2.0, open the original
data and save a new project, or keep using the version that saved it.

![Home with Open data and the recent projects list](images/counts-home-light-1440.png)

## Load

Select the sample TIFF stack. In **Spectrum file**, select the time axis.
The example has 241 bin edges for its 240 frames. Use **Choose open beam**
and select the open-beam stack taken on the same grid. Check the file names
before choosing **Continue to Set up**.

![Load with a sample, spectrum axis and open beam](images/counts-load-light-1440.png)

If a file has moved, the report explains why the load stopped. Use
**Choose another sample** to select the file at its current location.
**Show log** gives the details. **Copy report** prepares a summary for support.

![Load report for a missing TIFF file](images/counts-failure-missing-tiff-light-1440.png)

For an already normalized stack, select **Pre-normalized transmission**.
Supply uncertainties for each observation or explicitly choose an unweighted
fit. Unweighted fits give each included bin equal weight and scale the
reported errors by the residual standard deviation.

## Set up

The forward model and detectability tools start with no instrument response
selected. Choose a **Pulse family** in each tool, including **None** for no
instrument broadening.

**Nuclear data library** starts at JENDL-5. Reopening a project or resuming
a session restores its saved choice. A project with an empty library name
uses JENDL-5 and keeps its embedded evaluations. The project format requires
the `endf_library` attribute in `/config` even when the name is empty.

Enter the **Flight path** in metres and **Time origin** in microseconds.
The example uses 25 m and 2 µs. Choose **Add Isotope...**, select Fe and
Fe-56, then choose **Add selected**. Open **Add isotope or element** and choose
**Add Element...** for natural fluorine. Select F and choose **Add F Group**.
Wait for both entries to say **Loaded**. The desktop loads library evaluations.
The gallery uses synthetic Fe-56 and F-19 lines at 48 and 58 eV respectively,
so these steps alone will give different curves.

**Family** starts blank. Choose a response to continue. Select **None**
only when you intend to fit without broadening. If a project or session has
no recorded response, choose one again when reopening it.

For a reference measurement with paired counts, enter the exposure in
**Normalize** first. In **Set up**, open **Calibrate from a reference sample**.
Use a large region with many counts. A single pixel can have more than one
solution, and the reported errors describe only the solution the fit found.
Draw regions in **Analyze** to pool the reference counts. Overlaps count once
and masked pixels are skipped. With transmission alone, the same selection
uses the mean transmission. Clicking a pixel leaves the drawn regions in use
for calibration. Clear all regions to calibrate one pixel.
Check the rectangle bounds or number of regions and the unmasked pixel count.
The summary keeps the selection used.

Enter the reference free-gas effective temperature in kelvin and each known density in atoms/barn.
These fields start empty. Calibration holds them fixed and leaves the sample
temperature and density starting values unchanged.
Rebinning, reopening the same sample and failed file opens keep these entries.
Loading a different sample clears them. Changing components requires new densities.

For **Moderator**, enter all six pulse values. Calibration fits the flight path
and time origin by default and holds the shape fixed. Select **Also fit the
pulse shape** to vary it too. If that fails, clear the checkbox or use a
region with more counts. On a repeat calibration the fit window uses the
displayed energy scale and the pulse starts from the values in **Set up**.

The simulated pulse uses the **Gaussian** family, a timing width of 1 µs
and a path width of 0.01 m. Choose the pulse model appropriate to your
instrument. Continue to **Normalize**.

![Set up with geometry, isotope densities and Gaussian widths](images/counts-setup-light-1440.png)

## Normalize

New projects and sessions preserve charges entered as 1 and 1. Earlier 2.1
projects may lack the flag that records an explicit entry. In that case the
GUI clears the pair and keeps any explicit ratio. Without a ratio it asks for
exposure. After an update from an older session format, **Resume settings**
appears again when the desktop next saves a session.

Enter both proton charges or the sample-to-open-beam **Exposure ratio**.
The ratio takes precedence. Enter **1** for this equal-exposure example.
Choose **Normalize**. **Processing history** records the sample-to-open-beam ratio.
You can keep working while **Calculating spectrum** is shown. If you change
the exposure, run **Normalize** again to enable **Analyze**.
Inspect the transmission preview and move the time-bin
slider to check another frame. If you supplied transmission directly, use
**Prepare transmission**. Check the masked-pixel count before continuing.

![Transmission preview and spectrum after normalization](images/counts-preview-light-1440.png)

## Analyze

Choose **Pixel** as the fit target and click a pixel on the detector image.
The spectrum follows your selection. **Counts** fits whole sample and open-beam counts
together when the bin edges increase in time. Normalize still shows their ratio.
**Transmission** fits pre-normalized data, fractional pairs and pairs with bin
centres alone or edges in decreasing time order. For pairs it propagates Poisson errors from the two stacks.
Earlier projects keep saved results. Check the temperature, window, isotopes and
reference on Counts before refitting a project that changed panels.

For the mean density of an uneven region, average the fitted pixel densities
on a map. **Fit region** can give a lower value from the combined spectrum.

If a saved input has no entry marker and holds a preset of 296 K or
293.6 K, the notice identifies the panel and the saved value. Enter that
value to confirm it or supply another temperature. A free start stays free
with its saved bounds. Completed fits retain their recorded temperatures.

Enter **Free-gas effective temperature** in kelvin. The simulation uses 296 K.
The screenshot shows 293.6 K. Leave the temperature fixed or select
**Fit free-gas effective temperature** to use it as a starting value. Use **Limit fit window** to
restrict the energy interval. Analyze opens on the current window and Results on
the saved one. Choose **Full range** for the entire axis and **Fit window**
to return. With **Fit energy scale** on, the same detector bins appear at their
fitted energies alongside the curve and in the residual plot. The fit window
selects bins on the starting scale. Each page keeps its horizontal zoom across pixels. Choose **Fit pixel** or press Cmd/Ctrl + Enter.
Esc cancels a running job.

![Analyze with a selected pixel, density controls and measured counts](images/counts-analyze-light-1440.png)

## Results

**Single fit** shows the pixel or region saved with the fit, even after
you edit or delete a rectangle. **Analyze** previews the current selection.
If the grid changes, **Single fit** labels the data shown without the stored curve.
In a counts fit, excluded bins show matching raw counts or a gap.
Transmission results show the observations used in the fit, with gaps for
missing residuals, even if you normalize again.

Inspect the fitted curve and the densities in atoms/barn. The ± values give
standard errors. For counts, ± gives the **Poisson SE**. When a **Robust SE**
is available, each error has its own label. A positive standard error sets
the last displayed decimal place of the estimate. For example, **0.000 ± 0.013**
can represent a small negative estimate consistent with zero. A shared
exponent applies to both numbers. Very different scales can require separate
exponents. Display rounding leaves stored results and exports unchanged.

**Fit quality** shows the degrees of freedom and the reduced deviance for
counts, reduced χ² for weighted transmission or residual variance for
unweighted transmission. With zero degrees of freedom, there are no scaled
errors. The same reduced statistic can mean different things with different
numbers of bins. Check **Residuals** for
structure the model missed and **Provenance** for the settings used.

![Results showing the fitted spectrum and parameter estimates](images/counts-results-light-1440.png)

Return to **Analyze**, set the target to **Map** and choose **Fit map**.
When both results are available, use **View** to switch between **Single fit**
and **Map**. Select an isotope in **Map** to inspect its density. In the gallery simulation,
Fe-56 averages about 0.00025 atoms/barn on the left and 0.00065 on the right.
Choose **Fit status** and select a pixel to read its status. **Summary**
reports convergence across the detector. While the pixel report loads, **Fit** shows
current data only. After cancellation, select the pixel again to retry.
If nuclear data differ from the saved fit, the map, densities and fit quality
remain available. Load the original evaluation and select the pixel again,
or refit the map. A warning marks curves whose evaluations cannot be checked.
The status bar names the step and the reason for a warning.

![Density map and the spectrum of the inspected pixel](images/counts-map-light-1440.png)

If you change an input, the previous result stays visible. Here the flight
path changed. Choose **Refit pixel**, **Refit region** or **Refit map** to use
the new settings, or undo the edit with Cmd/Ctrl + Z outside a text field.
If you cleared the last region, draw one in Analyze to enable **Refit region**.
Changing the pulse settings, calibrated
flight path or time origin clears the calibration. Check the notice for both
values. Restoring the pre-calibration settings can leave either value unset.
Exporting a stale fit retains its original settings.

![Results with a changed flight path and the refit action](images/counts-stale-fit-light-1440.png)

Choose **Export**, select a folder and choose **Export results**. HDF5 maps
store each pixel’s `degrees_of_freedom` beside `reduced_deviance` for counts,
`reduced_chi_squared` for weighted transmission or `residual_variance` for
unweighted transmission. The HDF5 file and `fit-settings.json` both record
the `unweighted` flag. For older maps without a report, HDF5 writes
`reduced_statistic` and omits the flag. Counts also retain `half_deviance`. Missing values
are NaN. Older exports called the reduced transmission statistic `chi_squared`.

Use **Save** to keep the project. Embed the data if the original files will
be unavailable when you reopen it. Even embedded projects contain source
folder names. If adding the project suffix would
replace a file, check the final name before choosing **Replace**.

## Regenerate the figures

From the repository root, run the headless gallery with a graphics adapter
available. The gallery copies the nine 1440 × 900 light
frames for this chapter into the guide.

```sh
NEREIDS_GALLERY_DIR="$PWD/target/gui-gallery" \
NEREIDS_GUIDE_DIR="$PWD/docs/guide/src/images" \
RUST_TEST_THREADS=2 cargo test -j 2 -p nereids-gui --bin nereids-gui \
  --features gallery walkthrough::surface::input_round_trips -- --ignored --exact
python3 scripts/check_guide_images.py
```
