from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import nereids

from .manifest import (
    _array_stats,
    _finite_float_or_none,
    _get_data_config,
    _get_fit_config,
    _get_isotope_entries,
    _load_energy_grid,
    _measured_edges,
    _normalise_kind,
    _normalise_mode,
    _npz_arrays,
    _require_npz_keys,
    _require_same_shape,
    _resolve_path,
    _validate_array,
    _workflow_config,
    _SAFE_KEY,
)

def _load_isotopes(
    entries: list[Any],
    base: Path,
    default_library: str | None = None,
) -> tuple[list[tuple[nereids.ResonanceData, float]], list[str]]:
    """Load isotope entries from ENDF files, ENDF cache/retrieval, or synthetic specs."""
    loaded: list[tuple[nereids.ResonanceData, float]] = []
    names: list[str] = []
    if not entries:
        raise ValueError("at least one isotope must be configured")

    for raw_entry in entries:
        entry = {"isotope": raw_entry} if isinstance(raw_entry, str) else dict(raw_entry)
        isotope = entry.get("isotope") or entry.get("name")
        library = entry.get("library", default_library)
        initial_density = float(
            entry.get("initial_density", entry.get("density", 0.001))
        )
        synthetic = entry.get("synthetic_resonance") or entry.get("resonance_data")
        endf_file = entry.get("endf_file") or entry.get("endf_path")
        if synthetic is not None:
            spec = dict(synthetic)
            if isotope and ("z" not in spec or "a" not in spec):
                parsed = nereids.parse_isotope_str(str(isotope))
                if parsed is not None:
                    spec.setdefault("z", parsed[0])
                    spec.setdefault("a", parsed[1])
            resonances = spec.get("resonances")
            if resonances is None:
                resonance = spec.get("resonance")
                resonances = [resonance] if resonance is not None else None
            if resonances is None:
                raise ValueError(f"synthetic isotope {isotope!r} needs resonances")
            data = nereids.create_resonance_data(
                z=int(spec["z"]),
                a=int(spec["a"]),
                awr=float(spec["awr"]),
                scattering_radius=float(spec["scattering_radius"]),
                resonances=[tuple(map(float, r)) for r in resonances],
                target_spin=float(spec.get("target_spin", 0.0)),
                formalism=spec.get("formalism"),
            )
        elif endf_file is not None:
            path = _resolve_path(base, endf_file)
            if path is None or not path.exists():
                raise FileNotFoundError(f"ENDF file not found for {isotope}: {path}")
            data = nereids.load_endf_file(str(path))
        else:
            parsed = None
            if isotope:
                parsed = nereids.parse_isotope_str(str(isotope))
            if parsed is None and "z" in entry and "a" in entry:
                parsed = (int(entry["z"]), int(entry["a"]))
            if parsed is None:
                raise ValueError(
                    f"Cannot parse isotope entry {entry!r}; provide isotope, z/a, "
                    "endf_file, or synthetic_resonance"
                )
            data = nereids.load_endf(parsed[0], parsed[1], library=library)

        name = str(isotope or f"{nereids.element_symbol(data.z)}-{data.a}")
        loaded.append((data, initial_density))
        names.append(name)
    return loaded, names


def _resolution_kwargs(base: Path, config: dict[str, Any]) -> dict[str, Any]:
    """Build NEREIDS resolution keyword arguments from manifest config."""
    resolution_config = config.get("resolution") or {}
    if not resolution_config:
        return {}
    if isinstance(resolution_config, str):
        resolution_config = {"kind": resolution_config}
    if not isinstance(resolution_config, dict):
        raise ValueError("resolution must be an object")

    kind = _normalise_kind(resolution_config.get("kind", "none"), "none")
    if kind in {"none", "disabled", "false"}:
        return {}
    if kind in {"gaussian", "sammy_gaussian"}:
        return {
            "flight_path_m": float(resolution_config["flight_path_m"]),
            "delta_t_us": float(resolution_config["delta_t_us"]),
            "delta_l_m": float(resolution_config["delta_l_m"]),
            "delta_e_us": float(resolution_config.get("delta_e_us", 0.)),
        }
    if kind in {"tabulated", "file", "resolution_file"}:
        path = _resolve_path(base, resolution_config.get("path"))
        if path is None:
            raise ValueError("tabulated resolution requires a path")
        flight_path_m = float(resolution_config["flight_path_m"])
        return {"resolution": nereids.load_resolution(str(path), flight_path_m)}
    raise ValueError(f"unknown resolution kind: {kind}")


def _components(config, entries, base):
    library = config.get("library")
    if not config.get("groups"):
        isotopes, names = _load_isotopes(entries, base, library)
        return {"isotopes": isotopes}, names
    groups, names, initial = [], [], []
    if entries:
        single, labels = _load_isotopes(entries, base, library)
        for (data, density), name in zip(single, labels):
            groups.append(nereids.IsotopeGroup.from_data(name, [(data, 1.0)]))
            names.append(name)
            initial.append(density)
    for spec in config["groups"]:
        members = []
        for entry in spec["members"]:
            loaded, _ = _load_isotopes([entry], base, library)
            members.append((loaded[0][0], float(entry["fraction"])))
        name = str(spec["name"])
        groups.append(nereids.IsotopeGroup.from_data(name, members))
        names.append(name)
        initial.append(float(spec.get("initial_density", spec.get("density", 0.001))))
    return {"groups": groups, "initial_densities": initial}, names


def _counts_array(name, values, ndim=None):
    from nereids.counts import _integers

    counts = _integers(values)
    if not counts.size or (ndim is not None and counts.ndim != ndim):
        raise nereids.CountsFitError(f"invalid {name} shape {counts.shape}")
    return counts


def _sum_detector(counts):
    total = counts.sum(axis=(1, 2), dtype=object)
    if any(value > 2**64 - 1 for value in total):
        raise nereids.CountsFitError("summed detector counts exceed the uint64 range")
    return total.astype(np.uint64)


def _counts_edges(data, arrays):
    edges = _measured_edges(data, arrays)
    if edges is None:
        raise nereids.CountsFitError("measured detector time-bin edges in microseconds are required")
    return _validate_array("bin_edges_us", edges, ndim=1)


def _counts_kwargs(fit, instrument, data):
    kwargs = dict(fit)
    if "fit_energy_range" in kwargs:
        kwargs["fit_energy_range"] = _fit_energy_range(kwargs["fit_energy_range"])
    kwargs.update(instrument)
    if "calibration" not in kwargs and "resolution" not in kwargs and "flight_path_m" not in kwargs:
        if "flight_path_m" not in data:
            raise ValueError("counts calibration requires flight_path_m")
        kwargs["flight_path_m"] = data["flight_path_m"]
    if "calibration" not in kwargs:
        kwargs.setdefault("t0_us", data.get("delay_us", 0.0))
    return kwargs


def _counts_energies(edges, kwargs):
    if "calibration" in kwargs:
        c = kwargs["calibration"]
        return np.asarray(nereids.tof_to_energy_centers(edges, c["flight_path_m"], c["t0_us"]))[::-1]
    path = kwargs.get("flight_path_m")
    if path is None:
        path = kwargs["resolution"].flight_path_m
    return np.asarray(nereids.tof_to_energy_centers(edges, path, kwargs["t0_us"]))[::-1]


def _fit_energy_range(value: Any) -> tuple[float, float] | None:
    if value is None:
        return None
    if isinstance(value, dict):
        value = (value.get("min_ev"), value.get("max_ev"))
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError("fit_energy_range must be [min_ev, max_ev]")
    return (float(value[0]), float(value[1]))


def _transmission_arguments(energies, fit, instrument, data, arrays=None):
    kwargs = dict(instrument) | dict(fit)
    calibration = kwargs.get("calibration")
    if calibration is not None:
        calibrated = nereids.Calibration.from_dict(calibration)
        nominal_path = data.get("flight_path_m", calibrated.flight_path_m)
        delay = data.get("delay_us", calibrated.t0_us)
    else:
        nominal_path = data.get("flight_path_m", kwargs.get("flight_path_m"))
        if nominal_path is None and "resolution" in kwargs:
            nominal_path = kwargs["resolution"].flight_path_m
        if nominal_path is None:
            raise ValueError("supply flight_path_m with an energy axis")
        delay = data.get("delay_us", 0.)
        if "resolution" not in kwargs:
            kwargs.setdefault("flight_path_m", nominal_path)
        kwargs.setdefault("t0_us", delay)
    times = [nereids.energy_to_tof(e, nominal_path) + delay for e in energies]
    tiff = _normalise_kind(data.get("kind"), "") in {"transmission_tiff", "tiff"}
    if tiff and not np.all(np.diff(times) > 0):
        raise ValueError("set energy_grid in frame order with descending energies (start_ev > stop_ev)")
    edges = _measured_edges(data, arrays)
    if edges is not None:
        if len(edges) != len(times) + 1:
            raise ValueError("measured bin edges and spectrum differ in length")
        if tiff and not np.all(np.diff(edges) > 0):
            raise ValueError("supply measured time-bin edges in ascending TIFF frame order")
        if len(times) > 1 and (times[-1] > times[0]) != (edges[-1] > edges[0]):
            edges = edges[::-1]
        kwargs["bin_edges_us"] = edges
    if "fit_energy_range" in kwargs:
        kwargs["fit_energy_range"] = _fit_energy_range(kwargs["fit_energy_range"])
    return times, kwargs


def _safe_npz_key(name: str) -> str:
    key = _SAFE_KEY.sub("_", name).strip("_")
    return key or "isotope"


def _apply_roi(cube: np.ndarray, roi: dict[str, Any] | None) -> np.ndarray:
    if not roi:
        return cube
    x0 = int(roi.get("x0", roi.get("x", 0)))
    y0 = int(roi.get("y0", roi.get("y", 0)))
    width = int(roi.get("width", cube.shape[2] - x0))
    height = int(roi.get("height", cube.shape[1] - y0))
    if x0 < 0 or y0 < 0 or width <= 0 or height <= 0:
        raise ValueError(f"invalid ROI: {roi}")
    if x0 + width > cube.shape[2] or y0 + height > cube.shape[1]:
        raise ValueError(f"ROI {roi} exceeds cube bounds {cube.shape[1:]}")
    return np.ascontiguousarray(cube[:, y0 : y0 + height, x0 : x0 + width])


def _limit_pixels(
    cube: np.ndarray, max_pixels: int | None
) -> tuple[np.ndarray, dict[str, Any] | None]:
    if max_pixels is None or cube.shape[1] * cube.shape[2] <= max_pixels:
        return cube, None
    if max_pixels < 1:
        raise ValueError("max_pixels must be positive")
    h, w = cube.shape[1], cube.shape[2]
    side = max(1, int(math.sqrt(max_pixels)))
    new_h = min(h, side)
    new_w = min(w, max(1, max_pixels // new_h))
    cropped = np.ascontiguousarray(cube[:, :new_h, :new_w])
    return cropped, {
        "original_shape": [int(cube.shape[0]), int(h), int(w)],
        "cropped_shape": [int(cropped.shape[0]), int(new_h), int(new_w)],
        "reason": f"max_pixels={max_pixels}",
    }


def _fit_result_summary(result: Any, names: list[str]) -> dict[str, Any]:
    densities = np.asarray(result.densities, dtype=float)
    uncertainties = np.asarray(result.uncertainties, dtype=float)
    entries = []
    for i, name in enumerate(names):
        entries.append(
            {
                "isotope": name,
                "density_atoms_per_barn": _finite_float_or_none(densities[i]),
                "uncertainty_atoms_per_barn": _finite_float_or_none(uncertainties[i])
                if i < len(uncertainties)
                else None,
            }
        )
    summary: dict[str, Any] = {
        "density_fits": entries,
        "converged": bool(getattr(result, "converged", True)),
        "iterations": int(result.iterations),
        "refinement_level": result.refinement_level,
        "max_grid_shift": result.max_grid_shift,
        "temperature_k": None
        if result.temperature_k is None
        else _finite_float_or_none(result.temperature_k),
    }
    summary.update(statistic=result.statistic, degrees_of_freedom=result.degrees_of_freedom, normalization=result.normalization,
                   reference_energy_ev=result.reference_energy_ev)
    if hasattr(result, "half_deviance"):
        summary.update(beam_shape_held=result.beam_shape_held, half_deviance=result.half_deviance, fitted_background=result.fitted_background)
    else:
        summary.update(undetermined=result.undetermined, dropped_infinite_sigma=result.dropped_infinite_sigma,
                       bin_averaged=result.bin_averaged, chi_square=result.chi_square,
                       reduced_chi_squared=_finite_float_or_none(result.chi_square/result.degrees_of_freedom)
                       if result.degrees_of_freedom else None,
                       background=result.background, t0_us=result.t0_us, flight_path_m=result.flight_path_m)
    return summary


def _process_single_spectrum(
    base: Path,
    manifest: dict[str, Any],
    output_dir: Path | None,
) -> dict[str, Any]:
    frontmatter = manifest["frontmatter"]
    config = _workflow_config(manifest)
    data_config = _get_data_config(config)
    fit_config = _get_fit_config(config, base)
    data_path = _resolve_path(base, data_config.get("path"))
    if data_path is None:
        raise ValueError("single_spectrum workflow requires data.path")

    kind = _normalise_kind(data_config.get("kind"), "counts_npz")
    arrays = _npz_arrays(data_path) if data_path.suffix == ".npz" else None
    if arrays is None:
        loaded = np.loadtxt(data_path, delimiter=data_config.get("delimiter", None))
        if loaded.ndim != 2 or loaded.shape[1] < 2:
            raise ValueError("spectrum text input must have at least two columns")
        arrays = {
            "energies_ev": loaded[:, int(data_config.get("energy_column", 0))],
            "transmission": loaded[:, int(data_config.get("transmission_column", 1))],
        }
        if loaded.shape[1] > 2:
            arrays["uncertainty"] = loaded[:, int(data_config.get("uncertainty_column", 2))]
        kind = "transmission_npz"

    entries = _get_isotope_entries(config, frontmatter)
    components, names = _components(config, entries, base)
    resolution = _resolution_kwargs(base, config)

    if kind in {"counts_npz", "counts"}:
        sample_key = data_config.get("sample_key", "sample_counts")
        open_beam_key = data_config.get("open_beam_key", "open_beam_counts")
        _require_npz_keys(
            arrays,
            [sample_key, open_beam_key],
            context="single_spectrum counts data",
        )
        sample = _counts_array("sample_counts", arrays[sample_key])
        open_beam = _counts_array("open_beam_counts", arrays[open_beam_key])
        _require_same_shape("sample_counts", sample, ("open_beam_counts", open_beam))
        edges = _counts_edges(data_config, arrays)
        if sample.ndim == 3:
            sample = _sum_detector(sample)
            open_beam = _sum_detector(open_beam)
        if sample.ndim != 1 or open_beam.ndim != 1:
            raise ValueError("single_spectrum counts arrays must be 1D or 3D")
        c = float(data_config.get("pc_ratio", arrays.get("pc_ratio", 1.0)))
        kwargs = _counts_kwargs(fit_config, resolution, data_config)
        energies = _counts_energies(edges, kwargs)
        kwargs["c"] = float(fit_config.get("c", c))
        result = nereids.fit_counts(
            sample_counts=sample,
            open_beam_counts=open_beam,
            bin_edges_us=edges,
            **(components | kwargs),
        )
        transmission = sample / np.maximum(kwargs["c"] * open_beam, 1.0)
        uncertainty = transmission * np.sqrt(
            1.0 / np.maximum(sample, 1.0) + 1.0 / np.maximum(open_beam, 1.0)
        )

    elif kind in {"transmission_npz", "transmission", "spectrum"}:
        trans_key = data_config.get("transmission_key", "transmission")
        unc_key = data_config.get("uncertainty_key", "uncertainty")
        _require_npz_keys(
            arrays,
            [trans_key],
            context="single_spectrum transmission data",
        )
        transmission = _validate_array("transmission", arrays[trans_key])
        if unc_key in arrays:
            uncertainty = _validate_array("uncertainty", arrays[unc_key])
        else:
            uncertainty = np.full_like(
                transmission, float(data_config.get("uncertainty", 0.01))
            )
        _require_same_shape("transmission", transmission, ("uncertainty", uncertainty))
        energies = _load_energy_grid(base, data_config, arrays, n_expected=transmission.shape[0])
        if len(energies) != len(transmission):
            raise ValueError("energy axis and transmission lengths differ")
        if transmission.ndim == 3:
            from ..nereids import _region_spectrum
            roi = data_config.get("roi") or config.get("roi")
            transmission, uncertainty, missing = _region_spectrum(
                _apply_roi(transmission, roi), _apply_roi(uncertainty, roi))
            transmission = np.asarray(transmission)
            if any(missing):
                fit_config = dict(fit_config, excluded=np.logical_or(fit_config.get("excluded", False), missing))
        if transmission.ndim != 1:
            raise ValueError("single_spectrum transmission arrays must be 1D or 3D")
        times, kwargs = _transmission_arguments(energies, fit_config, resolution, data_config, arrays)
        result = nereids.fit_transmission(times, transmission, uncertainty, **(components | kwargs))
    else:
        raise ValueError(f"unsupported single_spectrum data kind: {kind}")

    if output_dir is None:
        return {}
    output_dir.mkdir(parents=True, exist_ok=True)
    result_npz = output_dir / "nereids_spectrum_fit.npz"
    np.savez_compressed(
        result_npz,
        energies_ev=energies,
        transmission=transmission,
        uncertainty=uncertainty,
        fitted_densities=np.asarray(result.densities),
        density_uncertainties=np.asarray(result.uncertainties, dtype=float),
        isotope_names=np.asarray(names),
    )
    summary = _fit_result_summary(result, names)
    summary.update(
        {
            "mode": "single_spectrum",
            "data_path": str(data_path),
            "output_npz": str(result_npz),
            "energy_range_ev": [float(energies.min()), float(energies.max())],
            "n_energy": int(energies.size),
        }
    )
    return summary


def _process_density_map(
    base: Path,
    manifest: dict[str, Any],
    output_dir: Path | None,
    max_pixels: int | None,
) -> dict[str, Any]:
    frontmatter = manifest["frontmatter"]
    config = _workflow_config(manifest)
    data_config = _get_data_config(config)
    fit_config = _get_fit_config(config, base)
    kind = _normalise_kind(data_config.get("kind"), "transmission_npz")

    arrays: dict[str, np.ndarray] | None = None
    path = _resolve_path(base, data_config.get("path"))
    if path is not None and path.suffix == ".npz":
        arrays = _npz_arrays(path)

    if kind in {"transmission_npz", "transmission"}:
        if arrays is None:
            raise ValueError("transmission_npz data requires a .npz data.path")
        trans_key = data_config.get("transmission_key", "transmission")
        unc_key = data_config.get("uncertainty_key", "uncertainty")
        _require_npz_keys(
            arrays,
            [trans_key],
            context="density_map transmission data",
        )
        transmission = _validate_array("transmission", arrays[trans_key], ndim=3)
        if unc_key in arrays:
            uncertainty = _validate_array("uncertainty", arrays[unc_key], ndim=3)
        else:
            uncertainty = np.full_like(
                transmission, float(data_config.get("uncertainty", 0.01))
            )
        _require_same_shape("transmission", transmission, ("uncertainty", uncertainty))
        energies = _load_energy_grid(
            base, data_config, arrays, n_expected=transmission.shape[0]
        )
        if len(energies) != len(transmission):
            raise ValueError("energy axis and transmission lengths differ")
        transmission = _apply_roi(transmission, data_config.get("roi") or config.get("roi"))
        uncertainty = _apply_roi(uncertainty, data_config.get("roi") or config.get("roi"))
        transmission, crop = _limit_pixels(transmission, max_pixels)
        uncertainty = uncertainty[:, : transmission.shape[1], : transmission.shape[2]]
        input_kind = "transmission"
        c = None
    elif kind in {"transmission_tiff", "tiff"}:
        if path is None:
            raise ValueError("transmission_tiff data requires data.path")
        transmission = _validate_array(
            "transmission",
            nereids.load_tiff_stack(str(path), pixel_policy="allow"),
            ndim=3,
        )
        uncertainty_path = _resolve_path(base, data_config.get("uncertainty_path"))
        if uncertainty_path is not None:
            uncertainty = _validate_array(
                "uncertainty",
                nereids.load_tiff_stack(str(uncertainty_path), pixel_policy="allow"),
                ndim=3,
            )
        else:
            uncertainty = np.full_like(
                transmission, float(data_config.get("uncertainty", 0.01))
            )
        _require_same_shape("transmission", transmission, ("uncertainty", uncertainty))
        energies = _load_energy_grid(base, data_config, None, n_expected=transmission.shape[0])
        if len(energies) != len(transmission):
            raise ValueError("energy axis and transmission lengths differ")
        transmission = _apply_roi(transmission, data_config.get("roi") or config.get("roi"))
        uncertainty = _apply_roi(uncertainty, data_config.get("roi") or config.get("roi"))
        transmission, crop = _limit_pixels(transmission, max_pixels)
        uncertainty = uncertainty[:, : transmission.shape[1], : transmission.shape[2]]
        input_kind = "transmission"
        c = None
    elif kind in {"counts_npz", "counts"}:
        if arrays is None:
            raise ValueError("counts_npz data requires a .npz data.path")
        sample_key = data_config.get("sample_key", "sample_counts")
        open_beam_key = data_config.get("open_beam_key", "open_beam_counts")
        _require_npz_keys(
            arrays,
            [sample_key, open_beam_key],
            context="density_map counts data",
        )
        sample = _counts_array(
            "sample_counts", arrays[sample_key], ndim=3
        )
        open_beam = _counts_array(
            "open_beam_counts",
            arrays[open_beam_key],
            ndim=3,
        )
        _require_same_shape("sample_counts", sample, ("open_beam_counts", open_beam))
        edges = _counts_edges(data_config, arrays)
        sample = _apply_roi(sample, data_config.get("roi") or config.get("roi"))
        open_beam = _apply_roi(open_beam, data_config.get("roi") or config.get("roi"))
        sample, crop = _limit_pixels(sample, max_pixels)
        open_beam = open_beam[:, : sample.shape[1], : sample.shape[2]]
        input_kind = "counts"
        c = float(data_config.get("pc_ratio", arrays.get("pc_ratio", 1.0)))
    elif kind in {"nexus_histogram", "nexus"}:
        sample_path = _resolve_path(base, data_config.get("sample_path"))
        open_beam_path = _resolve_path(base, data_config.get("open_beam_path"))
        if sample_path is None or open_beam_path is None:
            raise ValueError("nexus data requires sample_path and open_beam_path")
        sample_data = nereids.load_nexus_histogram(str(sample_path), multi_angle_mode="error")
        ob_data = nereids.load_nexus_histogram(str(open_beam_path), multi_angle_mode="error")
        sample = _counts_array("sample_counts", sample_data.counts, ndim=3)
        open_beam = _counts_array("open_beam_counts", ob_data.counts, ndim=3)
        if sample_data.tof_edges_us is None or ob_data.tof_edges_us is None:
            raise ValueError("NeXus counts require measured time-bin edges; the file supplies centers")
        sample_tof_edges = _validate_array(
            "sample_tof_edges_us", sample_data.tof_edges_us, ndim=1
        )
        open_beam_tof_edges = _validate_array(
            "open_beam_tof_edges_us", ob_data.tof_edges_us, ndim=1
        )
        nereids.require_matching_edges(sample_tof_edges, open_beam_tof_edges)
        _require_same_shape("sample_counts", sample, ("open_beam_counts", open_beam))
        flight_path = data_config.get("flight_path_m")
        if flight_path is None:
            flight_path = sample_data.flight_path_m
        if flight_path is None:
            flight_path = ob_data.flight_path_m
        if flight_path is None or not math.isfinite(float(flight_path)) or float(flight_path) <= 0:
            raise ValueError("NeXus data requires a positive flight_path_m in metadata or the manifest")
        flight_path = float(flight_path)
        delay_us = float(data_config.get("delay_us", 0.0))
        edges = sample_tof_edges
        data_config = dict(data_config, flight_path_m=flight_path, delay_us=delay_us)
        sample = _apply_roi(sample, data_config.get("roi") or config.get("roi"))
        open_beam = _apply_roi(open_beam, data_config.get("roi") or config.get("roi"))
        sample, crop = _limit_pixels(sample, max_pixels)
        open_beam = open_beam[:, : sample.shape[1], : sample.shape[2]]
        input_kind = "counts"
        c = float(data_config.get("pc_ratio", 1.0))
    else:
        raise ValueError(f"unsupported density_map data kind: {kind}")

    entries = _get_isotope_entries(config, frontmatter)
    components, names = _components(config, entries, base)
    if input_kind == "counts":
        kwargs = _counts_kwargs(fit_config, _resolution_kwargs(base, config), data_config)
        kwargs.setdefault("c", c)
        energies = _counts_energies(edges, kwargs)
        result = nereids.map_counts(sample, open_beam, edges, **(components | kwargs))
    else:
        times, kwargs = _transmission_arguments(energies, fit_config, _resolution_kwargs(base, config), data_config, arrays)
        result = nereids.map_transmission(times, transmission, uncertainty, **(components | kwargs))

    if output_dir is None:
        return {}
    output_dir.mkdir(parents=True, exist_ok=True)
    result_npz = output_dir / "nereids_density_map.npz"
    arrays_to_save: dict[str, Any] = {
        "statistic_map": result.statistic_map,
        "degrees_of_freedom_map": result.degrees_of_freedom_map,
        "energies_ev": energies,
        "converged_map": np.asarray(result.converged_map),
        "refinement_level_map": result.refinement_level_map,
        "max_grid_shift_map": result.max_grid_shift_map,
        "fit_errors": np.asarray([str(e) if e is not None else "" for e in result.errors.flat]).reshape(result.errors.shape),
        "isotope_names": np.asarray(names),
    }
    if input_kind == "transmission":
        arrays_to_save["bin_averaged"] = kwargs.get("bin_edges_us") is not None
        if arrays_to_save["bin_averaged"]:
            arrays_to_save["bin_edges_us"] = kwargs["bin_edges_us"]
    if input_kind == "counts":
        arrays_to_save.update(bin_edges_us=edges, half_deviance_map=result.half_deviance_map,
                              beam_shape_held_map=result.beam_shape_held_map)
        if fit_config.get("keep_map_spectra"):
            for field in ("expected_open", "expected_sample"):
                cube = np.full(sample.shape, np.nan)
                for y, x in zip(*np.nonzero(result.converged_map)):
                    cube[:, y, x] = getattr(result.fits[y, x], field)
                arrays_to_save[field] = cube
        if fit_config.get("fit_temperature"):
            arrays_to_save.update(temperature_map=result.temperature_map,
                                  temperature_uncertainty_map=result.temperature_uncertainty_map)
    else:
        arrays_to_save["chi_squared_map"] = np.asarray(result.chi_squared_map)
        arrays_to_save["dropped_infinite_sigma_map"] = result.dropped_infinite_sigma_map
        roles = result.undetermined_map
        arrays_to_save["undetermined_map"] = np.array([json.dumps(v) for v in roles.flat]).reshape(roles.shape)
    density_stats = []
    for name, density_map, uncertainty_map in zip(
        names, result.density_maps, result.uncertainty_maps
    ):
        key = _safe_npz_key(name)
        density_arr = np.asarray(density_map)
        uncertainty_arr = np.asarray(uncertainty_map)
        arrays_to_save[f"density_{key}"] = density_arr
        arrays_to_save[f"uncertainty_{key}"] = uncertainty_arr
        density_stats.append(
            {
                "isotope": name,
                "density_atoms_per_barn": _array_stats(density_arr),
                "uncertainty_atoms_per_barn": _array_stats(uncertainty_arr),
            }
        )

    fit_param_stats = {}
    if input_kind == "transmission":
        for key in ("background", "normalization", "temperature_k", "t0_us", "flight_path_m"):
            if key not in fit_config and not (key == "temperature_k" and fit_config.get("fit_temperature")) and not (key in ("t0_us", "flight_path_m") and fit_config.get("fit_energy_scale")):
                continue
            size = {"background": 5, "normalization": 3}.get(key)
            array = result._field(key, size)
            arrays_to_save[key + "_map"] = array
            fit_param_stats[key] = _array_stats(array)
    np.savez_compressed(result_npz, **arrays_to_save)

    summary: dict[str, Any] = {
        "mode": "density_map",
        "complete": result.complete,
        "input_kind": input_kind,
        "data_path": None if path is None else str(path),
        "output_npz": str(result_npz),
        "energy_range_ev": [float(energies.min()), float(energies.max())],
        "n_energy": int(energies.size),
        "map_shape": list(np.asarray(result.converged_map).shape),
        "n_converged": int(result.n_converged),
        "n_total": int(result.n_total),
        "n_failed": int(result.n_failed),
        "density_maps": density_stats,
        "crop": crop,
    }
    if fit_param_stats:
        summary["fit_param_stats"] = fit_param_stats
    return summary


def _execute(manifest, output_dir, max_pixels=None):
    base = Path(manifest["dataset_path"])
    config = _workflow_config(manifest)
    frontmatter = manifest["frontmatter"]
    tool = frontmatter.get("tool", config.get("tool", "nereids")).lower()
    if tool not in {"nereids", "nereids-mcp", "smcp-nereids"}:
        raise ValueError(f"unsupported manifest tool {tool!r}")
    for section in (frontmatter, config):
        if any(k in section for k in ("solver", "fit_domain")):
            raise ValueError("choose the fitting path with data.kind")
    mode = _normalise_mode(config.get("mode", config.get("analysis_mode")))
    if mode in {"single_spectrum", "fit_spectrum", "spectrum"}:
        return _process_single_spectrum(base, manifest, output_dir)
    if mode in {"density_map", "spatial_map"}:
        return _process_density_map(base, manifest, output_dir, max_pixels)
    raise ValueError(f"unsupported analysis mode {mode!r}")


def _output_directory(manifest, override=None):
    base = Path(manifest["dataset_path"])
    config = _workflow_config(manifest)
    configured = config.get("output_dir")
    if configured is None and isinstance(config.get("output"), dict):
        configured = config["output"].get("directory")
    out = _resolve_path(base, override or configured or "output")
    for path in (out, *out.parents):
        if path.exists() and not path.is_dir():
            raise NotADirectoryError(str(path))
    return out.resolve()


def _validate_workflow(manifest, max_pixels=None, output_dir=None):
    result = {"manifest_path": manifest["manifest_path"], "dataset_path": manifest["dataset_path"],
              "warnings": [], "errors": []}
    try:
        config = _workflow_config(manifest)
        data = _get_data_config(config)
        mode = _normalise_mode(config.get("mode", config.get("analysis_mode")))
        default = "counts_npz" if mode in {"single_spectrum", "fit_spectrum", "spectrum"} else "transmission_npz"
        paths = []
        for key in ("path", "sample_path", "open_beam_path", "uncertainty_path"):
            if path := _resolve_path(Path(manifest["dataset_path"]), data.get(key)):
                paths.append({"key": key, "path": str(path), "exists": path.exists()})
        result.update(mode=mode, data_kind=_normalise_kind(data.get("kind"), default), data_paths=paths,
                      isotopes=_get_isotope_entries(config, manifest["frontmatter"]))
        _output_directory(manifest, output_dir)
        _execute(manifest, None, max_pixels)
    except (ValueError, RuntimeError, TypeError, OSError, KeyError, IndexError) as exc:
        result["errors"].append(str(exc))
    result["valid"] = not result["errors"]
    return result
