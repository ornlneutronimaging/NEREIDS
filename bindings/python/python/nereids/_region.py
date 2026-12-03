"""The pixels behind a foil alone, found from a sample and open-beam pair."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

# Share of the time bins, lowest in detector-summed transmission, taken as on resonance.
ON_SHARE = 0.02
# Share of the time bins, highest in detector-summed transmission, taken as off resonance.
OFF_SHARE = 0.25
# Side in pixels of the box whose counts are summed before pixels are classed.
BOX = 5
# Share of the foil's pixels, the innermost, whose transmission is the plateau.
PLATEAU_SHARE = 0.25
# Largest histogram count at a cut, over the smaller of the two peaks beside it.
VALLEY = 0.5
# Histogram bins of the on-resonance transmission.
BINS = 200
# Largest standard deviation of the region's on-resonance transmission, over its step to the nearer level.
SPREAD = 0.1
# Time bins summed at once when a cube is reduced to images.
CHUNK = 64
# Robust standard deviations of the foil's boxes by which one box's transmission may leave their median.
OUTLIER = 8.0


@dataclass(frozen=True)
class FoilRegion:
    """The pixels behind a foil alone, and how they were found."""

    pixels: NDArray[np.bool_]
    """The region, in (row, column)."""
    foil: NDArray[np.bool_]
    """The foil's pixels before the edge was trimmed."""
    depth: NDArray[np.int64]
    """Each foil pixel's distance in pixels to the nearest pixel with counts that is off the foil; 0 off the foil."""
    margin: int
    """Least distance in pixels kept from a pixel with counts that is off the foil, a spot, and outside the image."""
    cuts: tuple[float, float]
    """On-resonance transmissions that part the frame, the foil and the open beam."""
    levels: tuple[float, float, float]
    """Mean on-resonance transmission of the frame, the foil and the open beam."""
    plateau: tuple[float, float]
    """Transmission of the foil's innermost pixels, on and off resonance."""
    tolerance: float
    """Largest departure of the outermost kept ring from the plateau, as a share of the step to the frame."""


def _box_sum(image: NDArray[np.float64], size: int) -> NDArray[np.float64]:
    half = size // 2
    padded = np.pad(image, half)
    total = np.pad(padded.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    return total[size:, size:] - total[:-size, size:] - total[size:, :-size] + total[:-size, :-size]


def _refusal(detail: str) -> ValueError:
    return ValueError(
        "the pair does not show three levels of transmission at resonance "
        f"(a frame, the foil and the open beam): {detail}; pass region"
    )


def _cuts(values: NDArray[np.float64]) -> tuple[float, float]:
    """Two cuts in the valleys between three levels of the values (Otsu 1979, three classes)."""
    span = tuple(np.percentile(values, [0.05, 99.95]))
    if not span[1] > span[0]:
        raise _refusal("every pixel has the same transmission")
    hist, edges = np.histogram(values, bins=BINS, range=span)
    mids = 0.5 * (edges[:-1] + edges[1:])
    share = hist / hist.sum()
    weight = np.concatenate([[0.0], np.cumsum(share)])
    moment = np.concatenate([[0.0], np.cumsum(share * mids)])
    low, high = np.triu_indices(BINS + 1, k=1)
    keep = (low > 0) & (high < BINS)
    low, high = low[keep], high[keep]
    w0, w1, w2 = weight[low], weight[high] - weight[low], 1.0 - weight[high]
    populated = (w0 > 0) & (w1 > 0) & (w2 > 0)
    m0 = moment[low] / np.where(populated, w0, 1.0)
    m1 = (moment[high] - moment[low]) / np.where(populated, w1, 1.0)
    m2 = (moment[-1] - moment[high]) / np.where(populated, w2, 1.0)
    mean = moment[-1]
    between = np.where(populated, w0 * (m0 - mean) ** 2 + w1 * (m1 - mean) ** 2 + w2 * (m2 - mean) ** 2, -1.0)
    best = int(np.argmax(between))
    if between[best] < 0:
        raise _refusal("the transmissions do not fill three classes")
    first, second = int(low[best]), int(high[best])
    peaks = (
        int(np.argmax(hist[:first])),
        first + int(np.argmax(hist[first:second])),
        second + int(np.argmax(hist[second:])),
    )
    cuts = []
    for below, above in zip(peaks[:2], peaks[1:]):
        gap = hist[below + 1 : above]
        if len(gap) == 0:
            raise _refusal(f"the levels at {mids[below]:.3f} and {mids[above]:.3f} touch")
        lowest = np.nonzero(gap == gap.min())[0]
        valley = below + 1 + int(lowest[len(lowest) // 2])
        if hist[valley] > VALLEY * min(hist[below], hist[above]):
            raise _refusal(
                f"between {mids[below]:.3f} and {mids[above]:.3f} the histogram falls only to {hist[valley]} "
                f"pixels per bin, from peaks of {hist[below]} and {hist[above]}"
            )
        cuts.append(float(mids[valley]))
    return cuts[0], cuts[1]


def _largest_part(mask: NDArray[np.bool_]) -> NDArray[np.bool_]:
    """The largest set of True pixels joined edge to edge."""
    labels = np.where(mask, np.arange(1, mask.size + 1).reshape(mask.shape), 0)
    while True:
        grown = labels.copy()
        grown[1:, :] = np.maximum(grown[1:, :], labels[:-1, :])
        grown[:-1, :] = np.maximum(grown[:-1, :], labels[1:, :])
        grown[:, 1:] = np.maximum(grown[:, 1:], labels[:, :-1])
        grown[:, :-1] = np.maximum(grown[:, :-1], labels[:, 1:])
        grown[~mask] = 0
        if np.array_equal(grown, labels):
            break
        labels = grown
    ids, sizes = np.unique(labels[mask], return_counts=True)
    if len(ids) == 0:
        return np.zeros_like(mask)
    return labels == ids[np.argmax(sizes)]


def _grown(mask: NDArray[np.bool_], pixels: int) -> NDArray[np.bool_]:
    """The pixels within the given distance of a True one, diagonals counted as 1."""
    padded = np.pad(mask, 1)
    for _ in range(pixels):
        wider = padded.copy()
        for rows, cols in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
            wider |= np.roll(padded, (rows, cols), axis=(0, 1))
        wider[0, :] = wider[-1, :] = wider[:, 0] = wider[:, -1] = False
        padded = wider
    return padded[1:-1, 1:-1]


def _shrunk(mask: NDArray[np.bool_]) -> NDArray[np.bool_]:
    """The True pixels whose eight neighbours are True; the image's border counts as False."""
    padded = np.pad(mask, 1)
    inner = padded.copy()
    for rows, cols in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
        inner &= np.roll(padded, (rows, cols), axis=(0, 1))
    return inner[1:-1, 1:-1]


def _depth(mask: NDArray[np.bool_]) -> NDArray[np.int64]:
    """Each True pixel's distance to the nearest False one, in pixels, diagonals counted as 1."""
    depth = np.zeros(mask.shape, dtype=np.int64)
    current = mask.copy()
    while current.any():
        depth += current
        current = _shrunk(current)
    return depth


def _checked(name: str, image: NDArray[np.float64], shape: tuple[int, ...] | None) -> NDArray[np.float64]:
    image = np.asarray(image, dtype=float)
    if image.ndim != 2 or (shape is not None and image.shape != shape):
        raise ValueError(f"{name} must be an image of the shape of the others")
    if image.size == 0:
        raise ValueError(f"{name} must hold at least one pixel")
    if not np.all(np.isfinite(image)) or image.min() < 0:
        raise ValueError(f"{name} must hold finite counts of at least 0")
    return image


def foil_region_from_images(
    sample_on: NDArray[np.float64],
    open_on: NDArray[np.float64],
    sample_off: NDArray[np.float64],
    open_off: NDArray[np.float64],
    charge_ratio: float,
    excluded: NDArray[np.bool_] | None = None,
    tolerance: float = 0.01,
) -> FoilRegion:
    """Find the pixels behind a foil alone from counts images on and off resonance.

    The foil is the largest joined set of pixels between the frame's and the open
    beam's on-resonance transmission, trimmed to the first depth within
    ``tolerance`` of its plateau, and as far from spots.

    Parameters
    ----------
    sample_on, open_on : ndarray
        Counts per pixel of the sample and open-beam runs, summed over the time
        bins on resonance, in (row, column).
    sample_off, open_off : ndarray
        The same, summed over time bins off resonance.
    charge_ratio : float
        Proton charge of the sample run over the open-beam run; above 0.
    excluded : ndarray of bool, optional
        Pixels left out, such as dead or hot ones. A pixel with no open-beam
        counts in either image is left out as well.
    tolerance : float
        Largest departure of the outermost kept ring's pooled transmission from
        the plateau, as a share of the step from the frame; above 0 and below 1.
        A spot smaller than the 5 by 5 box can stay in the region.

    Returns
    -------
    FoilRegion
        The region and the numbers that fixed it.

    Raises
    ------
    ValueError
        If an input is invalid, the images do not show a frame, a foil and open
        beam as three levels of on-resonance transmission, the plateau's counts
        cannot show the tolerance, no depth short of the foil's innermost
        quarter reaches the plateau, or the foil is not uniform.
    """
    sample_on = _checked("sample_on", sample_on, None)
    open_on = _checked("open_on", open_on, sample_on.shape)
    sample_off = _checked("sample_off", sample_off, sample_on.shape)
    open_off = _checked("open_off", open_off, sample_on.shape)
    if not (np.isfinite(charge_ratio) and charge_ratio > 0):
        raise ValueError(f"the charge ratio must be finite and above 0, got {charge_ratio}")
    if not 0 < tolerance < 1:
        raise ValueError(f"the tolerance must be above 0 and below 1, got {tolerance}")
    good = np.ones(sample_on.shape, dtype=bool)
    if excluded is not None:
        excluded = np.asarray(excluded, dtype=bool)
        if excluded.shape != sample_on.shape:
            raise ValueError("excluded must have the shape of the images")
        good = ~excluded
    live = good & (open_on > 0) & (open_off > 0)
    if not live.any():
        raise ValueError("no pixel has open-beam counts on and off resonance")
    boxes = [_box_sum(np.where(live, image, 0.0), BOX) for image in (sample_on, open_on, sample_off, open_off)]
    smooth = np.where(live, boxes[0] / (charge_ratio * np.where(live, boxes[1], 1.0)), np.nan)
    smooth_off = np.where(live, boxes[2] / (charge_ratio * np.where(live, boxes[3], 1.0)), np.nan)
    cuts = _cuts(smooth[live])
    frame = live & (smooth < cuts[0])
    middle = live & (smooth >= cuts[0]) & (smooth < cuts[1])
    beam = live & (smooth >= cuts[1])
    foil = _largest_part(middle)
    # A pixel without counts is not the foil's edge.
    depth = _depth(foil | ~live)

    def transmission(mask: NDArray[np.bool_], sample: NDArray[np.float64], open_: NDArray[np.float64]) -> float:
        return float(sample[mask].sum() / (charge_ratio * open_[mask].sum()))

    levels = (
        transmission(frame, sample_on, open_on),
        transmission(foil, sample_on, open_on),
        transmission(beam, sample_on, open_on),
    )
    deepest = int(depth[foil].max())
    depths = np.arange(1, deepest + 1)
    pixels = np.bincount(depth[foil], minlength=deepest + 1)[1:]
    sums = np.stack(
        [
            np.bincount(depth[foil], weights=image[foil], minlength=deepest + 1)[1:]
            for image in (sample_on, open_on, sample_off, open_off)
        ],
        axis=1,
    )
    inner = np.cumsum(pixels[::-1])[::-1] <= PLATEAU_SHARE * pixels.sum()
    if not inner.any():
        raise _refusal(f"the {int(foil.sum())} pixels between the cuts have no interior")
    core_depth = int(depths[inner].min())
    core = foil & (depth >= core_depth)
    plateau = (transmission(core, sample_on, open_on), transmission(core, sample_off, open_off))
    steps = (
        abs(plateau[0] - levels[0]),
        abs(plateau[1] - transmission(frame, sample_off, open_off)),
    )
    def spread(sample: NDArray[np.float64], open_: NDArray[np.float64]) -> float:
        # Counting sd of the core's transmission; at least one sample count, so a dark core is not exact.
        counted, opened = max(float(sample[core].sum()), 1.0), float(open_[core].sum())
        return math.sqrt(counted * (1.0 + counted / opened)) / (charge_ratio * opened)

    # The plateau must be counted well enough, on both images, for the tolerance to mean something.
    counting = max(
        spread(sample, open_) / step if step > 0 else math.inf
        for step, sample, open_ in zip(steps, (sample_on, sample_off), (open_on, open_off))
    )
    if counting > tolerance / 2:
        raise _refusal(
            f"the counts of the innermost quarter of the {int(foil.sum())} pixels between the cuts fix its "
            f"transmission to {counting:.4f} of the step from the frame, and the tolerance is {tolerance:g}"
        )
    # Each ring's departure from the plateau, as a share of the step from the frame; a depth can hold no pixel.
    with np.errstate(divide="ignore", invalid="ignore"):
        away = (
            np.abs(sums[:, 0] / (charge_ratio * sums[:, 1]) - plateau[0]) / steps[0],
            np.abs(sums[:, 2] / (charge_ratio * sums[:, 3]) - plateau[1]) / steps[1],
        )
    reached = np.nonzero((away[0] <= tolerance) & (away[1] <= tolerance) & (depths < core_depth))[0]
    if len(reached) == 0:
        raise _refusal(
            f"no depth into the {int(foil.sum())} pixels between the cuts {cuts[0]:.3f} and {cuts[1]:.3f} reaches "
            f"their innermost transmission ({plateau[0]:.4f} on resonance, {plateau[1]:.4f} off) within "
            f"{tolerance:g} of the step from the frame"
        )
    margin = int(depths[reached[0]])
    kept = foil & (depth >= margin)
    # A box far from the others of its ring, or of the kept pixels, is a spot. Pixel noise can be above counting noise.
    spots = np.zeros_like(kept)
    floors = [np.sqrt(1.0 / np.maximum(boxes[k], 1.0) + 1.0 / np.maximum(boxes[k + 1], 1.0)) for k in (0, 2)]
    for group in [foil & (depth == k) for k in range(1, margin)] + [kept]:
        if not group.any():
            continue
        for image, floor in zip((smooth, smooth_off), floors):
            centre = np.median(image[group])
            scale = max(1.4826 * np.median(np.abs(image[group] - centre)), centre * np.median(floor[group]))
            spots |= group & (np.abs(image - centre) > OUTLIER * scale)
    open_step = abs(levels[2] - plateau[0])
    region = kept & ~_grown(spots, margin - 1)
    if not region.any():
        raise _refusal("no pixel of the foil is far enough from its edge and from its spots")
    spread = float(np.std(smooth[region]))
    if spread > SPREAD * min(steps[0], open_step):
        raise ValueError(
            f"the foil is not uniform: its transmission at resonance has a standard deviation of {spread:.3f} "
            f"about {plateau[0]:.3f}, with the frame at {levels[0]:.3f} and open beam at {levels[2]:.3f}; "
            "pass region"
        )
    return FoilRegion(
        pixels=region,
        foil=foil,
        depth=np.where(foil, depth, 0),
        margin=margin,
        cuts=cuts,
        levels=levels,
        plateau=plateau,
        tolerance=tolerance,
    )


def _bands(sample_sum: NDArray[np.float64], open_sum: NDArray[np.float64]) -> tuple[NDArray, NDArray]:
    """The time bins on resonance and off it, by the detector-summed transmission of each bin."""
    counted = np.nonzero(open_sum > 0)[0]
    if len(counted) < 100:
        raise ValueError(f"only {len(counted)} time bins have open-beam counts")
    order = counted[np.argsort(sample_sum[counted] / open_sum[counted], kind="stable")]
    on = np.sort(order[: max(round(ON_SHARE * len(order)), 1)])
    off = np.sort(order[len(order) - max(round(OFF_SHARE * len(order)), 1) :])
    return on, off


def foil_region(
    sample_counts: NDArray[np.float64],
    open_counts: NDArray[np.float64],
    charge_ratio: float,
    excluded: NDArray[np.bool_] | None = None,
    tolerance: float = 0.01,
) -> FoilRegion:
    """Find the pixels behind a foil alone from the counts of a sample and open-beam pair.

    Time bins are ranked by the detector-summed transmission: the lowest 2 %
    are taken as on resonance and the highest 25 % as off resonance.

    Parameters
    ----------
    sample_counts, open_counts : ndarray
        Raw counts of the two runs in (time bin, row, column), on the same bins.
    charge_ratio : float
        Proton charge of the sample run over the open-beam run.
    excluded : ndarray of bool, optional
        Pixels left out, in (row, column).
    tolerance : float
        Passed to :func:`foil_region_from_images`.

    Returns
    -------
    FoilRegion
        The region and the numbers that fixed it.

    Raises
    ------
    ValueError
        If the two runs differ in shape, a count is negative or not finite,
        fewer than 100 time bins have open-beam counts, or
        :func:`foil_region_from_images` refuses.
    """
    if sample_counts.shape != open_counts.shape or sample_counts.ndim != 3:
        raise ValueError("the two runs must share (time bin, row, column)")
    if sample_counts.size == 0:
        raise ValueError("the runs must hold at least one time bin and one pixel")
    shape = sample_counts.shape[1:]
    left_out = np.zeros(shape, dtype=bool) if excluded is None else np.asarray(excluded, dtype=bool)
    if left_out.shape != shape:
        raise ValueError("excluded must have the shape of one time bin")
    kept = ~left_out
    bins = sample_counts.shape[0]
    sample_sum, open_sum = np.empty(bins), np.empty(bins)
    for start in range(0, bins, CHUNK):
        stop = min(start + CHUNK, bins)
        for cube, total in ((sample_counts, sample_sum), (open_counts, open_sum)):
            block = cube[start:stop]
            if not np.isfinite(block).all() or block.min() < 0:
                raise ValueError(f"time bins {start} to {stop - 1} hold a count that is negative or not finite")
            total[start:stop] = block[:, kept].sum(axis=1)
    on, off = _bands(sample_sum, open_sum)

    def image(cube: NDArray[np.float64], chosen: NDArray[np.int64]) -> NDArray[np.float64]:
        total = np.zeros(shape)
        for start in range(0, len(chosen), CHUNK):
            total += cube[chosen[start : start + CHUNK]].sum(axis=0)
        return total

    return foil_region_from_images(
        image(sample_counts, on),
        image(open_counts, on),
        image(sample_counts, off),
        image(open_counts, off),
        charge_ratio,
        excluded,
        tolerance,
    )
