"""The pixels behind a foil alone, found from a sample and open-beam pair."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from . import nereids as _native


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
    """The limit given on the outermost kept ring's departure from the plateau, as a share of the step to the frame."""


def _counts(counts: NDArray[np.float64]) -> NDArray[np.float64]:
    # The core reads the array in place, which needs float64 values at aligned addresses.
    return np.require(counts, dtype=np.float64, requirements="A")


def _in_place(counts: object) -> bool:
    # The core reads such an array where it lies.
    return isinstance(counts, np.ndarray) and counts.dtype == np.float64 and bool(counts.flags.aligned)


def _slices(counts: NDArray[np.generic]) -> tuple[tuple[int, ...], Callable[[list[int]], NDArray[np.float64]]]:
    """The shape of `counts` and a function from time bins to their counts as float64."""
    cube = np.asarray(counts)

    def read(bins: list[int]) -> NDArray[np.float64]:
        # Adjacent bins are taken as a view, so the float64 values are their only copy.
        adjacent = bins[-1] - bins[0] + 1 == len(bins)
        part = cube[bins[0] : bins[-1] + 1] if adjacent else cube[bins]
        return np.require(part, dtype=np.float64, requirements="A")

    return cube.shape, read


def _bits(mask: NDArray[np.bool_]) -> NDArray[np.uint8]:
    # A boolean array can hold bytes other than 0 and 1, which the core must not read as booleans.
    return np.require(mask, dtype=bool, requirements="A").view(np.uint8)


def _mask(excluded: NDArray[np.bool_] | None) -> NDArray[np.uint8] | None:
    return None if excluded is None else _bits(excluded)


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
    images = [_counts(image) for image in (sample_on, open_on, sample_off, open_off)]
    return FoilRegion(**_native._foil_region_from_images(*images, charge_ratio, _mask(excluded), tolerance))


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
        Counts that are not aligned float64 arrays are converted 64 time bins
        at a time.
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
    cubes = (sample_counts, open_counts)
    if all(_in_place(counts) for counts in cubes):
        return FoilRegion(**_native._foil_region(*cubes, charge_ratio, _mask(excluded), tolerance))
    readers = [part for counts in cubes for part in _slices(counts)]
    return FoilRegion(**_native._foil_region_in_slices(*readers, charge_ratio, _mask(excluded), tolerance))
