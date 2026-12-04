"""Tests of the thermometry workflow's pieces."""

import warnings

import numpy as np
import pytest

from nereids._region import _bands, _cuts, _grown, foil_region, foil_region_from_images

# Transmission at resonance of the thick frame, the thin frame, the foil and the open beam.
ON = {"thick": 0.09, "thin": 0.10, "foil": 0.33, "open": 0.90}
# Transmission off resonance of the same four.
OFF = {"thick": 0.68, "thin": 0.85, "foil": 0.97, "open": 0.97}
# Open-beam counts per pixel summed over the bins on resonance.
OPEN_ON = 400.0
# Open-beam counts per pixel summed over the bins off resonance.
OPEN_OFF = 5000.0


def _blurred(image, sharp=2, wide=9, tail=0.04):
    """A short blur with a faint wide one added, as a detector's edge response has."""

    def box(a, half):
        size = 2 * half + 1
        padded = np.pad(a, half, mode="edge")
        c = np.pad(padded.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
        return (c[size:, size:] - c[:-size, size:] - c[size:, :-size] + c[:-size, :-size]) / size**2

    return (1 - tail) * box(box(image, sharp), sharp) + tail * box(box(image, wide), wide)


def _scene(frame=True, open_beam=True, seed=7, size=256, hole=None, truth=False, counts=1.0, noise=True):
    """Counts images of a tilted foil in a frame with holes, open beam around it."""
    rows, cols = np.mgrid[0:size, 0:size].astype(float)
    centre = (size - 1) / 2
    unit = size / 256
    angle = np.deg2rad(1.5)
    u = (rows - centre) * np.cos(angle) + (cols - centre) * np.sin(angle)
    v = -(rows - centre) * np.sin(angle) + (cols - centre) * np.cos(angle)
    foil = (np.abs(u) < 52 * unit) & (np.abs(v) < 56 * unit)
    kind = np.full((size, size), "open", dtype=object)
    if frame:
        reach = 100 * unit if open_beam else size
        holder = (np.abs(rows - centre) < reach) & (np.abs(cols - centre) < reach)
        kind[holder] = "thin"
        kind[holder & (cols < centre - 70 * unit)] = "thick"
        for r, c in ((40, 60), (40, 200), (215, 128)) if open_beam else ():
            kind[(rows - r * unit) ** 2 + (cols - c * unit) ** 2 < (8 * unit) ** 2] = "open"
    kind[foil] = "foil"
    if hole is not None:
        kind[(rows - hole[0]) ** 2 + (cols - hole[1]) ** 2 < hole[2] ** 2] = "open"
        foil = foil & (kind == "foil")
    t_on = _blurred(np.vectorize(ON.get)(kind).astype(float))
    t_off = _blurred(np.vectorize(OFF.get)(kind).astype(float))
    rng = np.random.default_rng(seed)
    charge_ratio = 1.02
    draw = rng.poisson if noise else np.round
    flat = np.ones((size, size))
    open_on = draw(counts * OPEN_ON * flat).astype(float)
    open_off = draw(counts * OPEN_OFF * flat).astype(float)
    sample_on = draw(counts * charge_ratio * OPEN_ON * t_on).astype(float)
    sample_off = draw(counts * charge_ratio * OPEN_OFF * t_off).astype(float)
    images = (sample_on, open_on, sample_off, open_off, charge_ratio)
    return (images, foil, (t_on, t_off)) if truth else (images, foil)


def _eroded(mask, pixels):
    out = mask.copy()
    for _ in range(pixels):
        inner = out.copy()
        for axis in (0, 1):
            for shift in (1, -1):
                inner &= np.roll(out, shift, axis=axis)
        out = inner
    return out


class TestFoilRegion:
    def test_the_region_is_the_foil_s_interior_and_not_the_frame(self):
        images, foil = _scene()
        found = foil_region_from_images(*images)
        assert found.levels == pytest.approx((ON["thin"], ON["foil"], ON["open"]), abs=0.05)
        assert found.plateau == pytest.approx((ON["foil"], OFF["foil"]), abs=0.01)
        assert not (found.pixels & ~foil).any()
        # The short blur reaches 4 pixels into the foil.
        assert not (found.pixels & ~_eroded(foil, 4)).any()
        assert found.margin >= 4
        assert found.pixels.sum() > 0.5 * foil.sum()
        # Every kept pixel is at least the margin deep, and the depth is 1 at the foil's edge.
        assert found.depth[found.pixels].min() >= found.margin
        assert found.depth[found.foil].min() == 1 and not found.depth[~found.foil].any()

    def test_a_dead_pixel_inside_the_foil_is_left_out_and_is_not_an_edge(self):
        images, foil = _scene()
        whole = foil_region_from_images(*images)
        sample_on, open_on, sample_off, open_off, charge_ratio = images
        # Not flagged: the pixel has no counts in either run.
        for image in (sample_on, open_on, sample_off, open_off):
            image[128, 128] = 0.0
        found = foil_region_from_images(sample_on, open_on, sample_off, open_off, charge_ratio)
        assert not found.pixels[128, 128]
        assert found.pixels[128, 130] and found.pixels[126, 128]
        assert abs(int(found.pixels.sum()) - int(whole.pixels.sum())) < 0.02 * whole.pixels.sum()

    def test_an_excluded_hot_pixel_changes_nothing_but_itself(self):
        images, _ = _scene()
        whole = foil_region_from_images(*images)
        sample_on, open_on, sample_off, open_off, charge_ratio = images
        hot = np.zeros(sample_on.shape, dtype=bool)
        hot[120, 120] = True
        sample_on[120, 120] = 1e7
        found = foil_region_from_images(sample_on, open_on, sample_off, open_off, charge_ratio, excluded=hot)
        assert not found.pixels[120, 120]
        assert found.margin == whole.margin
        assert np.count_nonzero(found.pixels != whole.pixels) == 1

    def test_no_kept_pixel_is_blurred_with_its_surroundings(self):
        # The plain scene; a hole beside the foil, one in it, and one in its rim.
        for hole in (None, (128, 193, 8), (140, 110, 5), (128, 176, 3)):
            for seed in range(8):
                images, foil, (t_on, t_off) = _scene(hole=hole, seed=seed, truth=True)
                found = foil_region_from_images(*images)
                assert not (found.pixels & ~foil).any()
                assert found.pixels.sum() > 0.25 * foil.sum()
                # The transmissions before noise, as shares of the foil's step to the thin frame.
                on = (t_on[found.pixels] - ON["foil"]) / (ON["foil"] - ON["thin"])
                off = (t_off[found.pixels] - OFF["foil"]) / (OFF["foil"] - OFF["thin"])
                assert max(np.abs(on).max(), np.abs(off).max()) < 0.06, (hole, seed, found.margin)
                assert max(abs(on.mean()), abs(off.mean())) < 0.005, (hole, seed, found.margin)

    def test_a_hole_smaller_than_the_blur_is_a_spot_and_is_kept_out(self):
        for seed in range(8):
            images, foil, (t_on, _) = _scene(hole=(128, 128, 2), seed=seed, truth=True)
            found = foil_region_from_images(*images)
            assert not found.pixels[128 - found.margin + 1 : 128 + found.margin, 128].any()
            on = (t_on[found.pixels] - ON["foil"]) / (ON["foil"] - ON["thin"])
            assert np.abs(on).max() < 0.06, (seed, found.margin)
            assert found.pixels.sum() > 0.25 * foil.sum()

    def test_a_foil_whose_transmission_changes_to_its_centre_has_no_plateau(self):
        rng = np.random.default_rng(5)
        on = np.full((200, 200), ON["thin"])
        on[:8, :] = on[-8:, :] = on[:, :8] = on[:, -8:] = ON["open"]
        rows, cols = np.mgrid[0:200, 0:200]
        depth = np.minimum(np.minimum(rows - 49, 150 - rows), np.minimum(cols - 49, 150 - cols))
        foil = depth > 0
        # A pyramid: 12 % of the step to the frame from the foil's edge to its centre.
        on[foil] = ON["foil"] + 0.12 * (ON["foil"] - ON["thin"]) * (depth[foil] / 50 - 0.67)
        off = np.where(on == ON["thin"], OFF["thin"], 0.97)
        images = [rng.poisson(4 * level * shape).astype(float) for level, shape in (
            (OPEN_ON, on), (OPEN_ON, np.ones_like(on)), (OPEN_OFF, off), (OPEN_OFF, np.ones_like(on)))]
        with pytest.raises(ValueError, match="no depth"):
            foil_region_from_images(*images, 1.0)

    def test_a_foil_with_too_few_counts_for_the_tolerance_is_refused(self):
        for seed in range(12):
            with pytest.raises(ValueError, match="fix its transmission"):
                foil_region_from_images(*_scene(size=96, seed=seed)[0])
        # The same foil with 16 times the counts is found.
        images, foil = _scene(size=96, counts=16.0)
        assert not (foil_region_from_images(*images).pixels & ~foil).any()

    def test_a_plateau_with_too_few_counts_off_resonance_is_refused(self):
        sample_on, open_on, sample_off, open_off, charge_ratio = _scene(seed=0)[0]
        foil = _scene(seed=0)[1]
        with pytest.raises(ValueError, match="fix its transmission"):
            foil_region_from_images(
                sample_on, open_on, np.where(foil, 2.0, 1.0), np.full(foil.shape, 3.0), charge_ratio
            )

    def test_an_empty_image_is_refused(self):
        empty = np.zeros((0, 5))
        with pytest.raises(ValueError, match="at least one pixel"):
            foil_region_from_images(empty, empty, empty, empty, 1.0)

    def test_a_plateau_without_sample_counts_is_not_taken_as_exact(self):
        sample_on, open_on, _, _, charge_ratio = _scene(counts=1e4, noise=False)[0]
        foil = _scene(counts=1e4, noise=False)[1]
        dark = np.where(foil, 0.0, 1.0)
        with pytest.raises(ValueError, match="fix its transmission"):
            foil_region_from_images(sample_on, open_on, dark, np.ones(foil.shape), charge_ratio, tolerance=1e-4)

    def test_a_frame_that_looks_like_the_foil_off_resonance_is_refused(self):
        sample_on, open_on, _, open_off, charge_ratio = _scene()[0]
        for flat in (np.round(0.9 * open_off), np.full(open_off.shape, 4500.0)):
            with pytest.raises(ValueError, match="fix its transmission"):
                foil_region_from_images(sample_on, open_on, flat, np.full(open_off.shape, 5000.0), charge_ratio)

    def test_a_foil_that_is_all_spots_is_refused(self, monkeypatch):
        monkeypatch.setattr("nereids._region.OUTLIER", 0.0)
        with pytest.raises(ValueError, match="far enough"):
            foil_region_from_images(*_scene()[0])

    def test_a_foil_ringed_by_excluded_pixels_has_depths_without_pixels(self):
        images, foil = _scene()
        band = _grown(foil, 3) & ~foil
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            found = foil_region_from_images(*images, excluded=band)
        assert found.margin >= 4
        assert not (found.pixels & ~foil).any()

    def test_counts_without_noise_are_not_all_spots(self):
        images, foil = _scene(noise=False)
        found = foil_region_from_images(*images)
        assert not (found.pixels & ~foil).any()
        assert found.pixels.sum() > 0.25 * foil.sum()

    def test_the_foil_is_the_part_with_the_most_pixels_that_have_counts(self):
        rng = np.random.default_rng(2)
        on = np.full((200, 200), ON["thin"])
        on[:8, :] = on[-8:, :] = on[:, :8] = on[:, -8:] = ON["open"]
        on[20:80, 20:80] = ON["foil"]
        on[120:150, 120:150] = ON["foil"]
        off = np.where(on == ON["thin"], OFF["thin"], 0.97)
        open_on = rng.poisson(4 * OPEN_ON, on.shape).astype(float)
        open_off = rng.poisson(4 * OPEN_OFF, on.shape).astype(float)
        sample_on = rng.poisson(4 * OPEN_ON * on).astype(float)
        sample_off = rng.poisson(4 * OPEN_OFF * off).astype(float)
        # A dead area larger than the first foil, joined to the second.
        dead = np.zeros(on.shape, dtype=bool)
        dead[118:180, 118:180] = True
        dead[120:150, 120:150] = False
        for image in (sample_on, open_on, sample_off, open_off):
            image[dead] = 0.0
        found = foil_region_from_images(sample_on, open_on, sample_off, open_off, 1.0)
        assert found.pixels[30:70, 30:70].any()
        assert not found.pixels[100:, 100:].any()

    def test_pixels_without_counts_do_not_join_two_foils(self):
        rng = np.random.default_rng(4)
        on = np.full((240, 240), ON["thin"])
        on[:8, :] = on[-8:, :] = on[:, :8] = on[:, -8:] = ON["open"]
        on[20:90, 20:90] = ON["foil"]
        on[130:180, 60:110] = on[130:180, 140:190] = ON["foil"]
        off = np.where(on == ON["thin"], OFF["thin"], 0.97)
        images = [rng.poisson(4 * level * shape).astype(float) for level, shape in (
            (OPEN_ON, on), (OPEN_ON, np.ones_like(on)), (OPEN_OFF, off), (OPEN_OFF, np.ones_like(on)))]
        strip = np.zeros(on.shape, dtype=bool)
        strip[140:170, 110:140] = True
        found = foil_region_from_images(*images, 1.0, excluded=strip)
        assert found.pixels[30:80, 30:80].any()
        assert not found.pixels[120:, :].any()

    def test_growing_a_mask_takes_nothing_from_outside_the_image(self):
        mask = np.zeros((9, 9), dtype=bool)
        mask[4, 0] = True
        grown = _grown(mask, 3)
        assert grown.sum() == 28
        assert grown[1:8, 0:4].all()
        assert not _grown(np.zeros((9, 9), dtype=bool), 3).any()

    def test_the_bands_are_the_lowest_and_highest_bins_in_transmission(self):
        open_sum = np.full(200, 1000.0)
        sample_sum = np.linspace(900.0, 990.0, 200)
        sample_sum[[20, 21, 90, 91]] = [300.0, 310.0, 320.0, 330.0]
        open_sum[5] = 0.0
        # A beam that falls threefold over the bins: the sample's counts alone rank the bins otherwise.
        beam = np.linspace(3.0, 1.0, 200)
        sample_sum, open_sum = sample_sum * beam, open_sum * beam
        on, off = _bands(sample_sum, open_sum)
        assert on.tolist() == [20, 21, 90, 91]
        assert off.tolist() == list(range(150, 200))
        with pytest.raises(ValueError, match="time bins"):
            _bands(sample_sum[:50], open_sum[:50])

    def test_a_looser_tolerance_keeps_more_of_the_foil(self):
        images, _ = _scene(counts=4.0)
        tight = foil_region_from_images(*images, tolerance=0.005)
        loose = foil_region_from_images(*images, tolerance=0.05)
        assert loose.margin < tight.margin
        assert loose.pixels.sum() > tight.pixels.sum()
        assert not (tight.pixels & ~loose.pixels).any()

    def test_a_scene_without_three_levels_is_refused(self):
        for missing in ({"frame": False}, {"open_beam": False}):
            images, _ = _scene(**missing)
            with pytest.raises(ValueError, match="three levels"):
                foil_region_from_images(*images)
        # A wedge has every transmission and no level.
        ramp = np.tile(np.linspace(0.1, 0.9, 256), (256, 1))
        rng = np.random.default_rng(5)
        open_on = rng.poisson(OPEN_ON, ramp.shape).astype(float)
        open_off = rng.poisson(OPEN_OFF, ramp.shape).astype(float)
        with pytest.raises(ValueError, match="three levels"):
            foil_region_from_images(rng.poisson(OPEN_ON * ramp).astype(float), open_on, open_off, open_off, 1.0)

    def test_cuts_fall_between_levels_with_nothing_between_them(self):
        values = np.concatenate([np.full(3000, 0.09), np.full(1000, 0.33), np.full(3000, 0.90)])
        low, high = _cuts(values)
        assert 0.09 < low < 0.33 < high < 0.90
        assert low == pytest.approx(0.21, abs=0.02)
        assert high == pytest.approx(0.615, abs=0.02)

    def test_two_levels_joined_by_a_ramp_have_no_cuts(self):
        ramp = np.linspace(0.33, 0.90, 3000)
        values = np.concatenate([np.full(3000, 0.33), ramp, np.full(3000, 0.90)])
        with pytest.raises(ValueError, match="histogram falls only"):
            _cuts(values)

    def test_a_foil_that_is_a_wedge_is_refused(self):
        (sample_on, open_on, sample_off, open_off, charge_ratio), foil = _scene()
        cols = np.mgrid[0:256, 0:256][1]
        # Transmission at resonance from 0.25 at the foil's left to 0.45 at its right.
        wedge = np.where(foil, (0.25 + 0.2 * (cols - 72) / 112) / ON["foil"], 1.0)
        rng = np.random.default_rng(11)
        thinned = rng.poisson(sample_on * wedge).astype(float)
        with pytest.raises(ValueError, match="not uniform"):
            foil_region_from_images(thinned, open_on, sample_off, open_off, charge_ratio)

    def test_invalid_inputs_are_refused(self):
        images, _ = _scene(size=128, counts=8.0)
        sample_on, open_on, sample_off, open_off, charge_ratio = images
        for bad_ratio in (-1.02, 0.0, np.nan):
            with pytest.raises(ValueError, match="charge ratio"):
                foil_region_from_images(sample_on, open_on, sample_off, open_off, bad_ratio)
        for bad_tolerance in (0.0, 1.0, -0.1):
            with pytest.raises(ValueError, match="tolerance"):
                foil_region_from_images(*images, tolerance=bad_tolerance)
        with pytest.raises(ValueError, match="sample_off"):
            foil_region_from_images(sample_on, open_on, -sample_off, open_off, charge_ratio)
        with pytest.raises(ValueError, match="open_on"):
            foil_region_from_images(sample_on, open_on[:, :50], sample_off, open_off, charge_ratio)
        with pytest.raises(ValueError, match="excluded"):
            foil_region_from_images(*images, excluded=np.zeros((4, 4), dtype=bool))
        with pytest.raises(ValueError, match="no pixel has open-beam counts"):
            foil_region_from_images(sample_on, 0 * open_on, sample_off, open_off, charge_ratio)

    def test_time_bins_are_classed_by_the_detector_s_transmission(self):
        (sample_on, open_on, sample_off, open_off, charge_ratio), foil = _scene(size=128, counts=8.0)
        bins = 400
        on_bins = [20, 21, 90, 91, 200, 201, 300, 301]
        rng = np.random.default_rng(3)
        sample = np.empty((bins,) + foil.shape)
        open_ = np.empty((bins,) + foil.shape)
        for k in range(bins):
            if k in on_bins:
                sample[k], open_[k] = sample_on / 8, open_on / 8
            elif k % 4 == 0:
                # Half-deep bins, which are neither on nor off resonance.
                sample[k], open_[k] = (sample_on + sample_off * OPEN_ON / OPEN_OFF) / 16, open_on / 8
            else:
                share = rng.uniform(0.8, 1.2) / 150
                # A transmission that rises with the bin, so that the image depends on the bins summed.
                sample[k], open_[k] = sample_off * share * (1 + 0.05 * k / bins), open_off * share
        found = foil_region(sample, open_, charge_ratio)
        direct = foil_region_from_images(sample_on, open_on, sample_off, open_off, charge_ratio)
        assert found.levels == pytest.approx(direct.levels, abs=0.01)
        assert found.plateau[0] == pytest.approx(direct.plateau[0], abs=0.01)
        assert abs(found.margin - direct.margin) <= 2
        assert not (found.pixels & ~foil).any()
        # The cube's images are the sums of its chosen bins.
        on, off = _bands(sample.sum(axis=(1, 2)), open_.sum(axis=(1, 2)))
        assert len(off) == 100
        summed = foil_region_from_images(
            sample[on].sum(axis=0), open_[on].sum(axis=0), sample[off].sum(axis=0), open_[off].sum(axis=0), charge_ratio
        )
        assert np.array_equal(found.pixels, summed.pixels)
        assert found.plateau == pytest.approx(summed.plateau, rel=1e-9)
        dead = np.zeros(foil.shape, dtype=bool)
        dead[10, 10] = True
        sample[:, 10, 10] = 1e9
        # An excluded hot pixel must not change which bins are on resonance.
        without = foil_region(sample, open_, charge_ratio, excluded=dead)
        assert without.levels == pytest.approx(found.levels, abs=1e-3)
        assert np.array_equal(without.pixels, found.pixels)
        assert foil_region(sample, open_, charge_ratio, excluded=dead, tolerance=0.05).tolerance == 0.05
        # Counts in an excluded pixel far above the rest must not round the included sums away.
        loud, hot = sample.copy(), open_.copy()
        loud[:, 10, 10] = hot[:, 10, 10] = 2.0**80
        assert np.array_equal(foil_region(loud, hot, charge_ratio, excluded=dead).pixels, without.pixels)
        with pytest.raises(ValueError, match="at least one time bin and one pixel"):
            foil_region(np.zeros((100, 0, 5)), np.zeros((100, 0, 5)), charge_ratio)
        with pytest.raises(ValueError, match="share"):
            foil_region(sample, open_[:, :64], charge_ratio)
        with pytest.raises(ValueError, match="share"):
            foil_region(sample[0], open_[0], charge_ratio)
        with pytest.raises(ValueError, match="excluded"):
            foil_region(sample, open_, charge_ratio, excluded=np.ones((300, 300), dtype=bool))
        with pytest.raises(ValueError, match="time bins"):
            foil_region(sample[:50], open_[:50], charge_ratio)
        for wrong in (-1.0, np.nan):
            spoiled = open_.copy()
            spoiled[100, 5, 5] = wrong
            with pytest.raises(ValueError, match="negative or not finite"):
                foil_region(sample, spoiled, charge_ratio)
