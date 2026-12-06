"""The three raw-run calls in Python: the reference of the raw-run parity case."""

from __future__ import annotations

import dataclasses

import numpy as np
from numpy.typing import NDArray

from nereids.thermometry import FoilCalibration, FoilRegion, Pooled, Reading
from oracle_thermometry.calibration import FLIGHT_PATH_M, calibrate_pooled
from oracle_thermometry.pooling import _pooled
from oracle_thermometry.reading import _require_usable, read_pooled
from oracle_thermometry.region import foil_region
from oracle_thermometry.runs import _load_pair, _thermocouple_sd


def pool(
    sample: tuple[str, str],
    open_beam: tuple[str, str],
    region: NDArray[np.bool_] | None = None,
) -> tuple[Pooled, FoilRegion | None]:
    """Pool the counts of the pixels behind the foil in a raw Timepix-1 sample and open-beam pair.

    Beam pulses are the charge-log entries with charge, at most 0.07 % above the
    pulses the camera exposed in the runs this was measured on.

    Parameters
    ----------
    sample, open_beam : tuple of str
        Each run's frame folder and the NeXus file that holds its charge log.
    region : ndarray of bool, optional
        The pixels to pool, in (row, column). None finds them from the pair.

    Returns
    -------
    tuple
        The pooled counts with live fractions, and the found region or None.

    Raises
    ------
    ValueError
        If the two runs differ in bins or pixels, a charge log is empty, lost
        entries or holds a negative charge, no pixel is left, or the region
        cannot be found.
    """
    pair = _load_pair(sample, open_beam)
    if region is not None:
        return _pooled(pair, region), None
    found = foil_region(pair.sample_counts, pair.open_counts, pair.charge_ratio, excluded=pair.bad)
    return _pooled(pair, found.pixels), found


def calibrate(
    sample: tuple[str, str],
    open_beam: tuple[str, str],
    material: str,
    thickness_mm: float,
    temperature_k: float,
    *,
    region: NDArray[np.bool_] | None = None,
    flight_path_m: float = FLIGHT_PATH_M,
    flight_path_rule: str = "zero_gap",
    temperature_sd_k: float | None = None,
) -> FoilCalibration:
    """Calibrate the instrument on a raw reference pair of a foil of known temperature.

    The resonance data are read from the ENDF cache or downloaded. A host the
    data service refuses (HTTP 403) needs ``NEREIDS_ENDF_CACHE`` set to a
    folder that holds the file.

    Parameters
    ----------
    sample, open_beam : tuple of str
        Each run's frame folder and the NeXus file that holds its charge log.
    material : str
        Element symbol of the foil.
    thickness_mm : float
        Foil thickness in mm.
    temperature_k : float
        The foil's temperature in K.
    region : ndarray of bool, optional
        The pixels behind the foil alone. None finds them from the pair.
    flight_path_m : float
        Start of the fitted flight path in m; it also places the window. The
        default is the VENUS nominal.
    flight_path_rule : str
        ``"zero_gap"`` holds the flight path where the reference reads its
        temperature; ``"fitted"`` keeps the free fit.
    temperature_sd_k : float, optional
        The sd of the reference temperature in K. None takes, under the zero-gap
        rule, the sd, n - 1 weighted, of the time-weighted means over the run of
        the reference run's foil thermocouple logs, `FOIL_THERMOCOUPLES`.

    Returns
    -------
    FoilCalibration
        The fit, usable or not.

    Raises
    ------
    ValueError
        If the runs cannot be pooled, a foil thermocouple log is missing while
        `temperature_sd_k` is None, or :func:`calibrate_pooled` refuses.
    """
    if temperature_sd_k is None:
        temperature_sd_k = _thermocouple_sd(sample[1], temperature_k) if flight_path_rule == "zero_gap" else 0.0
    pair, found = pool(sample, open_beam, region)
    return calibrate_pooled(
        pair,
        material,
        thickness_mm,
        temperature_k,
        flight_path_m=flight_path_m,
        flight_path_rule=flight_path_rule,
        temperature_sd_k=temperature_sd_k,
        region=found,
    )


def read_temperature(
    calibration: FoilCalibration,
    sample: tuple[str, str],
    open_beam: tuple[str, str],
    *,
    region: NDArray[np.bool_] | None = None,
) -> Reading:
    """Read the foil's temperature from a raw sample pair with the calibrated instrument.

    The sd adds the fit's, the File 32 resonance covariance where `nuclear_data_included`
    says so (`nuclear_data_note` names what is left out), the calibration's instrument
    covariance, and under the zero-gap rule the flight path's. Model errors are not in it.

    Parameters
    ----------
    calibration : FoilCalibration
        A usable calibration of the same instrument and foil.
    sample, open_beam : tuple of str
        Each run's frame folder and the NeXus file that holds its charge log.
    region : ndarray of bool, optional
        The pixels behind the foil alone. None finds them from the pair.

    Returns
    -------
    Reading
        The temperature, its sd, and the fit's convergence, bounds, pulls and deviance.

    Raises
    ------
    ValueError
        If the runs cannot be pooled or :func:`read_pooled` refuses.
    """
    _require_usable(calibration)
    pair, found = pool(sample, open_beam, region)
    reading = read_pooled(calibration, pair, region=found)
    if found is None or calibration.region is None:
        return reading
    shift = tuple(
        float(np.mean(here) - np.mean(there))
        for here, there in zip(np.nonzero(found.pixels), np.nonzero(calibration.region.pixels))
    )
    return dataclasses.replace(reading, region_shift=shift)
