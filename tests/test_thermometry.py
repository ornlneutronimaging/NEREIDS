"""Tests of the thermometry workflow's pieces."""

import dataclasses
import re
import tracemalloc
import warnings
from pathlib import Path

import numpy as np
import pytest

import nereids
from _fixtures import _refused
from nereids._region import foil_region, foil_region_from_images
from oracle_thermometry import region as oracle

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


def _cube(bins=400):
    """A pair's counts in (time bin, row, column) with eight bins on resonance, and the images those bins sum to."""
    images, foil = _scene(size=128, counts=8.0)
    sample_on, open_on, sample_off, open_off, charge_ratio = images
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
    return sample, open_, images, foil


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

    def test_images_that_cannot_give_a_foil_are_refused(self):
        # A pyramid: 12 % of the step to the frame from the foil's edge to its centre.
        rng = np.random.default_rng(5)
        on = np.full((200, 200), ON["thin"])
        on[:8, :] = on[-8:, :] = on[:, :8] = on[:, -8:] = ON["open"]
        rows, cols = np.mgrid[0:200, 0:200]
        depth = np.minimum(np.minimum(rows - 49, 150 - rows), np.minimum(cols - 49, 150 - cols))
        foil = depth > 0
        on[foil] = ON["foil"] + 0.12 * (ON["foil"] - ON["thin"]) * (depth[foil] / 50 - 0.67)
        off = np.where(on == ON["thin"], OFF["thin"], 0.97)
        images = [rng.poisson(4 * level * shape).astype(float) for level, shape in (
            (OPEN_ON, on), (OPEN_ON, np.ones_like(on)), (OPEN_OFF, off), (OPEN_OFF, np.ones_like(on)))]
        _refused("no plateau", lambda: foil_region_from_images(*images, 1.0), match="no depth")

        for seed in range(12):
            _refused(f"too few counts, seed {seed}", lambda: foil_region_from_images(*_scene(size=96, seed=seed)[0]), match="fix its transmission")
        # The same foil with 16 times the counts is found.
        images, foil = _scene(size=96, counts=16.0)
        assert not (foil_region_from_images(*images).pixels & ~foil).any()

        sample_on, open_on, sample_off, open_off, charge_ratio = _scene(seed=0)[0]
        foil = _scene(seed=0)[1]
        _refused(
            "too few counts off resonance",
            lambda: foil_region_from_images(sample_on, open_on, np.where(foil, 2.0, 1.0), np.full(foil.shape, 3.0), charge_ratio),
            match="fix its transmission",
        )

        empty = np.zeros((0, 5))
        _refused("empty image", lambda: foil_region_from_images(empty, empty, empty, empty, 1.0), match="at least one pixel")

        sample_on, open_on, _, _, charge_ratio = _scene(counts=1e4, noise=False)[0]
        foil = _scene(counts=1e4, noise=False)[1]
        dark = np.where(foil, 0.0, 1.0)
        _refused(
            "no sample counts on the plateau",
            lambda: foil_region_from_images(sample_on, open_on, dark, np.ones(foil.shape), charge_ratio, tolerance=1e-4),
            match="fix its transmission",
        )

        sample_on, open_on, _, open_off, charge_ratio = _scene()[0]
        for flat in (np.round(0.9 * open_off), np.full(open_off.shape, 4500.0)):
            _refused(
                "a frame like the foil off resonance",
                lambda: foil_region_from_images(sample_on, open_on, flat, np.full(open_off.shape, 5000.0), charge_ratio),
                match="fix its transmission",
            )

        for missing in ({"frame": False}, {"open_beam": False}):
            images, _ = _scene(**missing)
            _refused(f"{missing}", lambda: foil_region_from_images(*images), match="three levels")
        # A wedge has every transmission and no level.
        ramp = np.tile(np.linspace(0.1, 0.9, 256), (256, 1))
        rng = np.random.default_rng(5)
        open_on = rng.poisson(OPEN_ON, ramp.shape).astype(float)
        open_off = rng.poisson(OPEN_OFF, ramp.shape).astype(float)
        _refused(
            "a wedge image",
            lambda: foil_region_from_images(rng.poisson(OPEN_ON * ramp).astype(float), open_on, open_off, open_off, 1.0),
            match="three levels",
        )

        (sample_on, open_on, sample_off, open_off, charge_ratio), foil = _scene()
        cols = np.mgrid[0:256, 0:256][1]
        # Transmission at resonance from 0.25 at the foil's left to 0.45 at its right.
        wedge = np.where(foil, (0.25 + 0.2 * (cols - 72) / 112) / ON["foil"], 1.0)
        rng = np.random.default_rng(11)
        thinned = rng.poisson(sample_on * wedge).astype(float)
        _refused("a wedge foil", lambda: foil_region_from_images(thinned, open_on, sample_off, open_off, charge_ratio), match="not uniform")

        images, _ = _scene(size=128, counts=8.0)
        sample_on, open_on, sample_off, open_off, charge_ratio = images
        for bad_ratio in (-1.02, 0.0, np.nan):
            _refused(
                f"charge ratio {bad_ratio}",
                lambda: foil_region_from_images(sample_on, open_on, sample_off, open_off, bad_ratio),
                match="charge ratio",
            )
        for bad_tolerance in (0.0, 1.0, -0.1):
            _refused(f"tolerance {bad_tolerance}", lambda: foil_region_from_images(*images, tolerance=bad_tolerance), match="tolerance")
        for label, call, match in (
            ("negative counts", lambda: foil_region_from_images(sample_on, open_on, -sample_off, open_off, charge_ratio), "sample_off"),
            ("another shape", lambda: foil_region_from_images(sample_on, open_on[:, :50], sample_off, open_off, charge_ratio), "open_on"),
            ("excluded shape", lambda: foil_region_from_images(*images, excluded=np.zeros((4, 4), dtype=bool)), "excluded"),
            ("no open counts", lambda: foil_region_from_images(sample_on, 0 * open_on, sample_off, open_off, charge_ratio), "no pixel has open-beam counts"),
        ):
            _refused(label, call, match=match)

    def test_a_foil_ringed_by_excluded_pixels_has_depths_without_pixels(self):
        images, foil = _scene()
        band = oracle._grown(foil, 3) & ~foil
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

    def test_a_looser_tolerance_keeps_more_of_the_foil(self):
        images, _ = _scene(counts=4.0)
        tight = foil_region_from_images(*images, tolerance=0.005)
        loose = foil_region_from_images(*images, tolerance=0.05)
        assert loose.margin < tight.margin
        assert loose.pixels.sum() > tight.pixels.sum()
        assert not (tight.pixels & ~loose.pixels).any()

    def test_time_bins_are_classed_by_the_detector_s_transmission(self):
        sample, open_, (sample_on, open_on, sample_off, open_off, charge_ratio), foil = _cube()
        found = foil_region(sample, open_, charge_ratio)
        direct = foil_region_from_images(sample_on, open_on, sample_off, open_off, charge_ratio)
        assert found.levels == pytest.approx(direct.levels, abs=0.01)
        assert found.plateau[0] == pytest.approx(direct.plateau[0], abs=0.01)
        assert abs(found.margin - direct.margin) <= 2
        assert not (found.pixels & ~foil).any()
        # The cube's images are the sums of its chosen bins.
        on, off = oracle._bands(sample.sum(axis=(1, 2)), open_.sum(axis=(1, 2)))
        assert len(off) == 100
        summed = foil_region_from_images(
            sample[on].sum(axis=0), open_[on].sum(axis=0), sample[off].sum(axis=0), open_[off].sum(axis=0), charge_ratio
        )
        assert np.array_equal(found.pixels, summed.pixels)
        assert found.plateau == pytest.approx(summed.plateau, rel=1e-9)
        # Counts of another dtype give the region of their float64 values, with no float64 copy of a cube.
        single = [cube.astype(">f4") for cube in (sample, open_)]
        exact = foil_region(*(cube.astype(np.float64) for cube in single), charge_ratio)
        tracemalloc.start()
        through = foil_region(*single, charge_ratio)
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        assert peak < sample.nbytes / 2, peak
        swapped = foil_region(sample.astype(">f8"), open_, charge_ratio)
        for mine, theirs in ((through, exact), (swapped, found)):
            for field in dataclasses.fields(mine):
                assert np.array_equal(getattr(mine, field.name), getattr(theirs, field.name)), field.name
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


def _stripes(widths, on, off, open_on=4000.0, rows=60):
    """Whole counts of vertical stripes, each of one transmission on resonance and one off it."""
    t_on = np.tile(np.repeat(on, widths), (rows, 1))
    t_off = np.tile(np.repeat(off, widths), (rows, 1))
    open_ = np.full(t_on.shape, open_on)
    return np.round(open_ * t_on), open_, np.round(5 * open_ * t_off), 5 * open_, 1.0


def _outcome(call):
    """The call's result, or the class and text of what it raises."""
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        try:
            return call()
        except Exception as refusal:
            return type(refusal).__name__, str(refusal)


def _bits(value):
    return np.asarray(value, dtype=np.float64).tobytes()


def _same(label, ours, theirs):
    if isinstance(theirs, tuple) or isinstance(ours, tuple):
        assert ours == theirs, label
        return
    for name in ("pixels", "foil", "depth"):
        mine, reference = getattr(ours, name), getattr(theirs, name)
        assert mine.dtype == reference.dtype and np.array_equal(mine, reference), f"{label}: {name}"
    assert ours.margin == theirs.margin, f"{label}: margin"
    for name in ("cuts", "levels", "plateau", "tolerance"):
        assert _bits(getattr(ours, name)) == _bits(getattr(theirs, name)), f"{label}: {name}"


# One phrase of each refusal the parity cases reach.
REFUSALS = (
    "must be an image of the shape of the others",
    "must hold at least one pixel",
    "must hold finite counts",
    "the charge ratio must be",
    "the tolerance must be",
    "excluded must have the shape",
    "no pixel has open-beam counts",
    "every pixel has the same transmission",
    "do not fill three classes",
    "the histogram falls only to",
    "have no interior",
    "fix its transmission to",
    "no depth into",
    "the foil is not uniform",
)


class TestRegionParity:
    def test_the_core_gives_the_reference_region_and_refusals_bit_for_bit(self):
        cases = {}
        for hole in (None, (128, 193, 8), (140, 110, 5), (128, 176, 3), (128, 128, 2)):
            for seed in range(8):
                cases[f"hole {hole}, seed {seed}"] = (_scene(hole=hole, seed=seed)[0], {})
        cases["no noise"] = (_scene(noise=False)[0], {})
        cases["size 96, 16 times the counts"] = (_scene(size=96, counts=16.0)[0], {})
        for seed in range(12):
            cases[f"size 96, seed {seed}"] = (_scene(size=96, seed=seed)[0], {})
        for tolerance in (0.005, 0.05, 0.0, 1.0, -0.1):
            cases[f"tolerance {tolerance}"] = (_scene(counts=4.0)[0], {"tolerance": tolerance})
        for missing in ({"frame": False}, {"open_beam": False}):
            cases[f"{missing}"] = (_scene(**missing)[0], {})
        images, foil = _scene()
        sample_on, open_on, sample_off, open_off, charge_ratio = images
        band = oracle._grown(foil, 3) & ~foil
        hot = np.zeros(foil.shape, dtype=bool)
        hot[120, 120] = True
        cases["excluded band"] = (images, {"excluded": band})
        # A boolean array whose true bytes are 255.
        cases["excluded band of bytes 255"] = (images, {"excluded": (band * np.uint8(255)).view(bool)})
        cases["excluded pixel"] = (images, {"excluded": hot})
        cases["excluded of another shape"] = (images, {"excluded": np.zeros((4, 4), dtype=bool)})
        for ratio in (-1.02, 0.0, np.nan):
            cases[f"charge ratio {ratio}"] = ((sample_on, open_on, sample_off, open_off, ratio), {})
        cases["negative counts"] = ((sample_on, open_on, -sample_off, open_off, charge_ratio), {})
        cases["another shape"] = ((sample_on, open_on[:, :50], sample_off, open_off, charge_ratio), {})
        cases["no open counts"] = ((sample_on, 0 * open_on, sample_off, open_off, charge_ratio), {})
        cases["dark off resonance"] = (
            (sample_on, open_on, np.where(foil, 2.0, 1.0), np.full(foil.shape, 3.0), charge_ratio),
            {},
        )
        empty = np.zeros((0, 5))
        cases["empty"] = ((empty, empty, empty, empty, 1.0), {})
        cols = np.mgrid[0:256, 0:256][1]
        wedge = np.where(foil, (0.25 + 0.2 * (cols - 72) / 112) / ON["foil"], 1.0)
        thinned = np.random.default_rng(11).poisson(sample_on * wedge).astype(float)
        cases["a wedge foil"] = ((thinned, open_on, sample_off, open_off, charge_ratio), {})
        # Counts that are not whole numbers: the sums must be taken in the reference's order.
        # The core halves a whole run to sum it, as numpy 2.5 does; numpy 2.0 adds blocks of 8192.
        probe = np.ones(9000)
        probe[0] = 1e16
        if probe.sum() == 1e16 + 8992:
            wobble = np.random.default_rng(0).uniform(0.999, 1.001, sample_on.shape)
            cases["counts not whole"] = ((sample_on * wobble, open_on, sample_off * wobble, open_off, charge_ratio), {})
        # A pyramid: 12 % of the step to the frame from the foil's edge to its centre.
        rows, cols = np.mgrid[0:200, 0:200]
        on = np.full((200, 200), ON["thin"])
        on[:8, :] = on[-8:, :] = on[:, :8] = on[:, -8:] = ON["open"]
        depth = np.minimum(np.minimum(rows - 49, 150 - rows), np.minimum(cols - 49, 150 - cols))
        on[depth > 0] = ON["foil"] + 0.12 * (ON["foil"] - ON["thin"]) * (depth[depth > 0] / 50 - 0.67)
        off = np.where(on == ON["thin"], OFF["thin"], 0.97)
        rng = np.random.default_rng(5)
        cases["no plateau"] = (
            tuple(
                rng.poisson(4 * level * shape).astype(float)
                for level, shape in ((OPEN_ON, on), (OPEN_ON, np.ones_like(on)), (OPEN_OFF, off), (OPEN_OFF, np.ones_like(on)))
            )
            + (1.0,),
            {},
        )
        levels = ((0.10, 0.33, 0.90), (0.85, 0.97, 0.97))
        three = _stripes((30, 30, 30), *levels)
        # A foil that touches the image's border is kept to the border, at a margin of 1.
        cases["three stripes"] = (three, {})
        cases["two stripes"] = (_stripes((45, 45), (0.10, 0.90), (0.85, 0.97)), {})
        # Two levels that no box mixes: the pixels within a box of their boundary are left out.
        apart = np.zeros((60, 90), dtype=bool)
        apart[:, 43:47] = True
        cases["two transmissions"] = (_stripes((45, 45), (0.2, 0.8), (0.85, 0.97)), {"excluded": apart})
        cases["one transmission"] = (_stripes((90,), (0.5,), (0.9,)), {})
        # Transmissions that overflow, are undefined, or lose a pixel's counts beside 2**80.
        cases["a charge ratio of 1e-308"] = (_stripes((30, 30, 30), (0.4, 1.1, 1.5), (0.4, 1.1, 1.5), open_on=1.0)[:4] + (1e-308,), {})
        least = np.full((1, 1), np.nextafter(0.0, 1.0))
        cases["an undefined transmission"] = ((np.zeros((1, 1)), least, np.zeros((1, 1)), least, 0.5), {})
        loud = [image.copy() for image in three[:4]]
        loud[2][45, 0], loud[3][45, 0] = 0.7 * 2.0**80, 2.0**80
        cases["2**80 counts in a pixel"] = (tuple(loud) + (1.0,), {})
        # A wedge has every transmission and no level.
        ramp = np.tile(np.linspace(0.1, 0.9, 256), (256, 1))
        rng = np.random.default_rng(5)
        flat_on, flat_off = (rng.poisson(level, ramp.shape).astype(float) for level in (OPEN_ON, OPEN_OFF))
        cases["a wedge image"] = ((rng.poisson(OPEN_ON * ramp).astype(float), flat_on, flat_off, flat_off, 1.0), {})
        refusals, results = [], {}
        for label, (images, options) in cases.items():
            theirs = _outcome(lambda: oracle.foil_region_from_images(*images, **options))
            results[label] = _outcome(lambda: foil_region_from_images(*images, **options))
            _same(label, results[label], theirs)
            if isinstance(theirs, tuple):
                assert theirs[0] == "ValueError", (label, theirs)
                refusals.append(theirs[1])
        for label in ("three stripes", "excluded band of bytes 255"):
            assert not isinstance(results[label], tuple), (label, results[label])
        assert results["three stripes"].margin == 1 and results["three stripes"].pixels[0].any()
        assert np.array_equal(results["excluded band of bytes 255"].pixels, results["excluded band"].pixels)
        missed = [phrase for phrase in REFUSALS if not any(phrase in text for text in refusals)]
        assert not missed and len(refusals) < len(cases), missed

        # A cube whose counts are not whole numbers: the sums must be taken in the reference's order.
        sample, open_, (*_, charge_ratio), foil = _cube()
        dead = np.zeros(foil.shape, dtype=bool)
        dead[10, 10] = True
        spoiled = open_.copy()
        spoiled[100, 5, 5] = -1.0
        # Detector sums that differ in the last place by the order of their pixels.
        ordered_sample = np.full((100, 1, 9), 4e15)
        ordered_sample[0, 0] = [1e16, 1, 1, 1, 1, 1, 1, 1, 1]
        ordered_sample[1, 0], ordered_sample[2, 0] = 0.0, 0.0
        ordered_sample[1, 0, 1], ordered_sample[2, 0, 1] = 1e16 + 4, 1e16 + 2
        for label, arguments, options in (
            ("cube", (sample, open_, charge_ratio), {}),
            ("cube, sums by pixel order", (ordered_sample, np.ones((100, 1, 9)), 1.0), {}),
            ("cube, excluded pixel", (sample, open_, charge_ratio), {"excluded": dead, "tolerance": 0.05}),
            ("cube, 50 bins", (sample[:50], open_[:50], charge_ratio), {}),
            ("cube, another shape", (sample, open_[:, :64], charge_ratio), {}),
            ("cube, an image", (sample[0], open_[0], charge_ratio), {}),
            ("cube, excluded of another shape", (sample, open_, charge_ratio), {"excluded": np.ones((300, 300), dtype=bool)}),
            ("cube, negative count", (sample, spoiled, charge_ratio), {}),
            ("cube, no pixel", (np.zeros((100, 0, 5)), np.zeros((100, 0, 5)), charge_ratio), {}),
        ):
            theirs = _outcome(lambda: oracle.foil_region(*arguments, **options))
            _same(label, _outcome(lambda: foil_region(*arguments, **options)), theirs)


def test_every_private_native_function_is_called_by_the_package_or_a_test():
    sources = [*Path(nereids.__file__).parent.glob("*.py"), *Path(__file__).parent.glob("test_*.py")]
    called = set(re.findall(r"_native\._\w+", "".join(source.read_text() for source in sources)))
    private = {f"_native.{name}" for name in dir(nereids.nereids) if re.fullmatch(r"_[a-z]\w*", name)}
    assert private and private <= called, sorted(private - called)
