from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import nereids
from nereids.analysis import SpectrumData, _flight_path, _json, _policy, defaults, fit, map as fit_map
from .._adapters import _role
from .settings import _parameter, check_options, detector_selection, inputs, ratio

from .manifest import (
    _Fields,
    _present,
    _archive,
    _measured_edges,
    _array_stats,
    _finite_float_or_none,
    _get_data_config,
    _get_fit_config,
    _get_isotope_entries,
    _nuclide,
    _load_energy_grid,
    _aliases,
    _one,
    _normalise_kind,
    _normalise_mode,
    _npz_arrays,
    _require_npz_keys,
    _resolve_path,
    _workflow_config,
    _SAFE_KEY,
)

def _load_isotopes(
    entries: list[Any],
    base: Path,
    default_library: str | None = None,
    *, member=False,
) -> tuple[list[tuple[nereids.ResonanceData, float]], list[str]]:
    """Load isotope entries from ENDF files, ENDF cache/retrieval, or synthetic specs."""
    loaded: list[tuple[nereids.ResonanceData, float]] = []
    names: list[str] = []
    if not entries:
        raise ValueError("at least one isotope must be configured")

    for raw_entry in entries:
        entry = {"isotope": raw_entry} if isinstance(raw_entry, str) else _present(raw_entry)
        isotope, label = entry.get("isotope"), entry.get("name")
        isotope = isotope or label
        parsed = nereids.parse_isotope_str(str(isotope))
        # Validate any density on a member, but only the group's density enters the fit.
        initial_density = float(_aliases(entry, "initial_density", "density", default=defaults.density))
        if member and isinstance(entry, _Fields):
            entry.ignore("initial_density", "density")
        synthetic = _aliases(entry, "synthetic_resonance", "resonance_data")
        endf_file = _aliases(entry, "endf_file", "endf_path")
        _one({"synthetic_resonance": synthetic, "endf_file": endf_file})
        if synthetic is not None:
            spec = _present(synthetic)
            if parsed is not None:
                spec.setdefault("z", parsed[0])
                spec.setdefault("a", parsed[1])
            single = spec.get("resonance")
            resonances = _one({"resonances": spec.get("resonances"),
                               "resonance": [single] if single is not None else None}, exact=True)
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
            if parsed is None and "z" in entry and "a" in entry:
                parsed = (int(entry["z"]), int(entry["a"]))
            if parsed is None:
                raise ValueError(
                    f"Cannot parse isotope entry {entry!r}; provide isotope, z/a, "
                    "endf_file, or synthetic_resonance"
                )
            data = nereids.load_endf(parsed[0], parsed[1], library=entry.get("library", default_library))

        for requested in (isotope, label):
            if _nuclide(requested) not in (None, (data.z, data.a)):
                found = f"{nereids.element_symbol(data.z)}-{data.a}"
                raise ValueError(f"Requested {requested}, but the resonance data contain {found}.")
        for key, value in (("z", data.z), ("a", data.a)):
            if entry.get(key) is not None and float(entry[key]) != value:
                raise ValueError(f"Declared {key}={entry[key]}, but the resonance data contain {key}={value}.")
        name = str(isotope or f"{nereids.element_symbol(data.z)}-{data.a}")
        loaded.append((data, initial_density))
        names.append(name)
    return loaded, names


def _resolution_kwargs(base, resolution_config, fit=None, data_path=None, files=None, warnings=None):
    """Check nominal lengths before constructing a response or applying a calibration."""
    options = dict(fit or {})
    resolution_config = resolution_config or {}
    if isinstance(resolution_config, str):
        resolution_config = {"kind": resolution_config}
    if not isinstance(resolution_config, dict):
        raise ValueError("resolution must be an object")

    path = options.get("flight_path_m")
    if options.get("calibration") is not None and path is not None:
        raise ValueError("With a calibration, use data.flight_path_m for a nominal length, not fit.flight_path_m.")
    disabled = _normalise_kind(resolution_config.get("kind"), "") in {"none", "disabled", "false"}
    correct = data_path is not None or np.isscalar(path)
    length = _flight_path({
        "nominal_path": options.get("nominal_path"),
        "fit": _parameter(path).start if path is not None else None,
        "data": data_path, "resolution": None if disabled else resolution_config.get("flight_path_m"),
    }, files, correct=correct, warnings=warnings)
    if options.get("calibration") is not None:
        options["nominal_path"] = length
    elif path is None and length is not None and fit is not None:
        options["flight_path_m"] = length
    if not resolution_config:
        return options
    instrument = _instrument_kwargs(base, resolution_config, length)
    if duplicate := options.keys() & instrument.keys():
        raise ValueError(f"Duplicate resolution settings: {sorted(duplicate)}")
    if fit is None and "delta_t_us" in instrument:
        instrument["flight_path_m"] = length
    return options | instrument


def _instrument_kwargs(base, resolution_config, length):
    kind = _normalise_kind(resolution_config.get("kind"), "")
    if kind in {"none", "disabled", "false"}:
        return {"family": "none"}
    if length is None:
        raise ValueError("Supply flight_path_m for the instrument response.")
    if kind in {"gaussian", "sammy_gaussian"}:
        return {
            "delta_t_us": float(resolution_config["delta_t_us"]),
            "delta_l_m": float(resolution_config["delta_l_m"]),
            **({"delta_e_us": float(resolution_config["delta_e_us"])} if resolution_config.get("delta_e_us") is not None else {}),
        }
    if kind in {"tabulated", "file", "resolution_file"}:
        path = _resolve_path(base, resolution_config.get("path"))
        if path is None:
            raise ValueError("tabulated resolution requires a path")
        return {"resolution": nereids.load_resolution(str(path), length)}
    raise ValueError(f"unknown resolution kind: {kind}")


def _components(config, entries, base, options=None):
    if options is not None:
        groups = config.get("groups") or []
        for key, declared in (("isotopes", entries), ("groups", groups)):
            _one({key: declared, f"fit.{key}": options.pop(key, None)})
        densities = options.get("initial_densities")
        if densities is not None:
            if len(densities) != len(entries) + len(groups):
                raise ValueError("Supply one density per isotope or group.")
            for i, entry in enumerate([*entries, *groups]):
                if isinstance(entry, dict):
                    _one({f"fit.initial_densities[{i}]": densities[i],
                          "density": _aliases(entry, "initial_density", "density")})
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
            loaded, _ = _load_isotopes([entry], base, library, member=True)
            members.append((loaded[0][0], float(entry["fraction"])))
        name = str(spec["name"])
        groups.append(nereids.IsotopeGroup.from_data(name, members))
        names.append(name)
        initial.append(float(_aliases(spec, "initial_density", "density", default=defaults.density)))
    return {"groups": groups, "initial_densities": initial}, names


def _fit_energy_range(value: Any) -> tuple[float, float] | None:
    if value is None:
        return None
    if isinstance(value, dict):
        value = (value.get("min_ev"), value.get("max_ev"))
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError("fit_energy_range must be [min_ev, max_ev]")
    return (float(value[0]), float(value[1]))


def _safe_npz_key(name: str) -> str:
    key = _SAFE_KEY.sub("_", name).strip("_")
    return key or "isotope"


_NO_DOF = "no residual degrees of freedom"


def _errors(rows, report):
    fallback = _NO_DOF if report.errors_scaled_by_residual_variance and not report.degrees_of_freedom else "unavailable"
    errors, reasons = {}, {}
    for name, value, state in rows:
        errors[name] = None if value is None else _finite_float_or_none(value)
        if errors[name] is None:
            reasons[name] = {"Lower": "lower limit", "Upper": "upper limit", "Fixed": "held",
                             "Undetermined": "not determined"}.get(state, fallback)
    return dict(standard_errors=errors, missing_error_reasons=reasons)


def _state(e, report):
    return "Undetermined" if e.bound == "Free" and e.name in report.undetermined else e.bound


def _fit_errors(result):
    return _errors(((e.name, e.standard_error, _state(e, result)) for e in result.estimates), result)


def _fit_result_summary(result: Any, names: list[str]) -> dict[str, Any]:
    groups = result.provenance.settings.spectrum.groups
    estimates = {_role(e.name, groups): e.value for e in result.estimates}
    termination = result.termination_code
    entries = []
    for i, name in enumerate(names):
        entries.append(
            {
                "isotope": name,
                "density_atoms_per_barn": _finite_float_or_none(result.estimates[i].value),
                "uncertainty_atoms_per_barn": result.estimates[i].standard_error,
            }
        )
    provenance = result.provenance.as_dict()
    summary: dict[str, Any] = {
        "density_fits": entries,
        **_fit_errors(result),
        "bound_parameters": result.bound_parameters,
        "errors_conditional": result.errors_conditional,
        "provenance": provenance,
        **({"calibration_note": _policy["calibration_note"]} if result.provenance.calibration is not None else {}),
        "scattering_limit": provenance["scattering_limit"],
        **({"warnings": list(provenance["warnings"])} if "warnings" in provenance else {}),
        **({"stop_message": result.stop_message} if getattr(result, "stop_message", None) else {}),
        "termination": termination,
        "converged": termination != "roundoff",
        "iterations": int(result.iterations),
        "refinement_level": result.grid.level,
        "max_grid_shift": result.grid.max_shift,
        "temperature_k": _finite_float_or_none(estimates["Temperature"]),
    }
    summary.update(exposure_source=result.exposure_source, detected_count=result.detected_count,
                   errors_scaled_by_residual_variance=getattr(result, "errors_scaled_by_residual_variance", False),
                   statistic=result.statistic, degrees_of_freedom=result.degrees_of_freedom, normalization=[estimates[f"Normalization({i})"] for i in range(3)],
                   reference_energy_ev=result.reference_energy_ev, background=[estimates[f"Background({i})"] for i in range(5)])
    if result.region_warning:
        summary["region_warning"] = result.region_warning
    if result.counts is not None:
        if (errors := result.count_errors) is not None:
            sensitivity = result.counts.sensitivity
            summary["count_errors"] = dict(estimates=errors, bins=sensitivity.bins,
                pairs=sensitivity.pairs, note=sensitivity.note)
        summary["provenance"]["flux_weighting"] = result.provenance.flux_weighting
        summary.update(flux_weighting=result.provenance.flux_weighting, uniform_fallback_bins=result.grid.uniform_fallback_bins,
                       half_deviance=result.counts.half_deviance,
                       fitted_background=[estimates.get(k) for k in ("OpenBackground", "SampleBackground")])
    else:
        summary.update(undetermined=[k for e, k in zip(result.estimates, result.parameter_names or [e.name for e in result.estimates]) if e.name in result.undetermined],
                       dropped_infinite_sigma=result.dropped_bins,
                       bin_averaged=result.grid.bin_averaged, chi_square=result.statistic,
                       reduced_chi_squared=result._reduced,
                       t0_us=estimates["TimeZero"], flight_path_m=estimates["FlightPath"])
    return summary


def _pixel_masks(base, meta, arrays, options, files, shape, warnings):
    def mask(sources):
        masks = {k: np.asarray(v) for k, v in sources.items() if v is not None}
        if any(m.shape != shape or m.dtype.kind not in "biu" or ((m != 0) & (m != 1)).any() for m in masks.values()):
            raise ValueError(f"Supply a pixel mask of shape {shape} with booleans or integers 0 and 1.")
        return _one(masks).astype(bool, copy=False) if masks else None

    path = _resolve_path(base, meta.get("mask_path"))
    user = mask({"data.pixel_mask": meta.get("pixel_mask"), "data.dead_pixels": meta.get("dead_pixels"),
                 "fit.dead_pixels": options.get("dead_pixels"), "data.mask_path": np.load(path, allow_pickle=False) if path else None})
    keys = [meta["mask_key"]] if arrays and meta.get("mask_key") is not None else ["dead_pixels", "pixel_mask"]
    stored = _archive("archive mask", lambda: mask({f"NPZ.{k}": arrays.get(k) for k in keys}), user, warnings)
    user = _one({"manifest mask": user}, {"archive mask": stored}, warnings)
    declared = [m for m in (*files, user) if m is not None]
    options["dead_pixels"] = np.logical_or.reduce(declared) if declared else None
    detected = mask({"data.detected_dead_pixels": meta.get("detected_dead_pixels"),
                     "fit.detected_pixels": options.get("detected_pixels")})
    stored = _archive("archive detected mask", lambda: mask({"NPZ.detected_dead_pixels": arrays.get("detected_dead_pixels")}),
                      detected, warnings)
    options["detected_pixels"] = _one({"manifest detected mask": detected}, {"archive detected mask": stored}, warnings)


def _inputs(base, manifest, spatial, max_pixels=None, notes=None):
    config = _workflow_config(manifest)
    data = _get_data_config(config)
    check_options(data, data=True)
    meta = _present(data)
    path = _resolve_path(base, meta.get("path"))
    kind = _normalise_kind(meta.get("kind"), "transmission_npz" if spatial else "counts_npz")
    npz = path is not None and path.suffix == ".npz"
    edge_key = meta.get("edges_key") if npz and not kind.startswith("nexus") else None
    arrays = _npz_arrays(path, edge_key) if npz else {}
    if not spatial and path and not npz:
        table = np.loadtxt(path, delimiter=meta.get("delimiter"))
        if table.ndim != 2 or table.shape[1] < 2:
            raise ValueError("Spectrum text input must have at least two columns.")
        arrays = dict(energies_ev=table[:, int(meta.get("energy_column", 0))],
                      transmission=table[:, int(meta.get("transmission_column", 1))])
        if table.shape[1] > 2:
            arrays["uncertainty"] = table[:, int(meta.get("uncertainty_column", 2))]
        kind = "transmission"
    if npz:
        keys = ["mask_key"] if kind.startswith("nexus") else ["mask_key", "edges_key"]
        _require_npz_keys(arrays, [meta[k] for k in keys if meta.get(k) is not None], context="data")
    fit_config = _get_fit_config(config, base)
    options = {k: fit_config[k] for k in fit_config}
    check_options(options)
    warnings = notes["overrides"] if notes is not None else []
    options["endf_library"] = _one({"fit.endf_library": options.get("endf_library"),
                                    "endf_library": config.get("endf_library")}, default=config.get("library"))

    def scalar(key, replacement):
        def read():
            value = arrays[key]
            switch = key in {"detect_pixels", "unweighted"}
            if value.size != 1 or value.dtype.kind not in ("b" if switch else "fiu"):
                expected = "true or false" if switch else "one number"
                raise ValueError(f"{path.name}: {key}, shape {value.shape}, must contain {expected}.")
            return value.item()

        if key in arrays:
            return _archive(f"NPZ.{key}", read, replacement, warnings)

    def setting(key, option):
        sources = {f"data.{key}": meta.get(key), f"fit.{option}": options.pop(option, None)}
        if key == "pc_ratio":
            sources = {k: ratio(v) for k, v in sources.items()}
        value = _one(sources, {f"NPZ.{key}": scalar(key, _one(sources))}, warnings)
        if value is not None:
            options[option] = value

    keep = options.pop("keep_map_spectra", False)
    if "fit_energy_range" in options:
        options["fit_energy_range"] = _fit_energy_range(options["fit_energy_range"])
    paths = {}
    if "flight_path_m" in arrays:
        length = options.get("flight_path_m")
        stored = scalar("flight_path_m", length if np.isscalar(length) else meta.get("flight_path_m"))
        if stored is not None:
            paths["NPZ"] = float(stored)
    files = ()
    edge_keys = (edge_key,) if edge_key is not None else ("tof_edges_us", "bin_edges_us")
    recorded = {f"NPZ.{k}": arrays.get(k) for k in edge_keys}
    if kind in {"nexus_histogram", "nexus", "counts_npz", "counts"}:
        input_kind = "counts"
        if kind.startswith("nexus"):
            if npz and "sample_counts" in arrays:
                warnings.append("NeXus counts come from sample_path and open_beam_path. data.path cannot replace them.")

            def load(key, name):
                arm = nereids.load_nexus_histogram(str(_resolve_path(base, meta[key])), multi_angle_mode="error")
                if notes is not None and arm.time_note:
                    notes["time"].append(f"{name}. {arm.time_note}")
                return arm
            sample = load("sample_path", "Sample")
            beam = load("open_beam_path", "Open beam")
            if sample.tof_edges_us is None or beam.tof_edges_us is None:
                raise ValueError("NeXus counts require measured time-bin edges.")
            nereids.require_matching_edges(sample.tof_edges_us, beam.tof_edges_us)
            recorded = {"NeXus edges": sample.tof_edges_us}
            for name, arm in (("NeXus sample", sample), ("NeXus open beam", beam)):
                for group, value in arm._flight_paths:
                    paths[f"{name} {group}"] = value
            values, other = sample.counts, beam.counts
            files = sample.dead_pixels, beam.dead_pixels
        else:
            keys = [meta.get("sample_key", "sample_counts"), meta.get("open_beam_key", "open_beam_counts")]
            _require_npz_keys(arrays, keys, context="paired counts")
            values, other = [arrays[k] for k in keys]
        setting("pc_ratio", "c")
        pair = options.get("proton_charges")
        if pair is not None and (isinstance(pair, str) or len(pair) != 2):
            raise ValueError("Supply both sample and open-beam proton charges.")
        sample, beam = [_one({f"data.{k}": meta.get(k), f"fit.proton_charges[{i}]": pair[i] if pair else None},
                             {f"NPZ.{k}": scalar(k, pair[i] if pair else meta.get(k))}, warnings)
                        for i, k in enumerate(("proton_charge_sample", "proton_charge_ob"))]
        if (sample is None) != (beam is None):
            raise ValueError("Supply both sample and open-beam proton charges.")
        if sample is not None:
            options["proton_charges"] = (float(sample), float(beam))
            if beam:
                _one({"exposure ratio": options.get("c")}, {"charge ratio": float(sample) / float(beam)}, warnings)
    elif kind in {"transmission_npz", "transmission", "spectrum", "transmission_tiff", "tiff"}:
        input_kind = "transmission"
        tiff = kind in {"transmission_tiff", "tiff"}
        if tiff:
            values = nereids.load_tiff_stack(str(path), pixel_policy="allow")
            sigma_path = _resolve_path(base, meta.get("uncertainty_path"))
            other = nereids.load_tiff_stack(str(sigma_path), pixel_policy="allow") if sigma_path else None
        else:
            key = meta.get("transmission_key", "transmission")
            keys = [key, meta["uncertainty_key"]] if "uncertainty_key" in meta else [key]
            _require_npz_keys(arrays, keys, context="transmission")
            values = arrays[key]
            other = arrays.get(meta.get("uncertainty_key", "uncertainty"))
        if other is None and "uncertainty" in meta:
            other = np.full(values.shape, float(meta["uncertainty"]))
        setting("unweighted", "unweighted")
    else:
        raise ValueError(f"Unsupported data kind: {kind}")
    edges = _measured_edges(meta, options, recorded, warnings)
    if input_kind == "counts" and edges is None:
        raise ValueError("Supply measured detector time-bin edges in microseconds.")
    if input_kind == "transmission":
        energies = _load_energy_grid(base, meta, arrays, len(values), edges, options, warnings)
        if tiff and energies is not None and any(a <= b for a, b in zip(energies, energies[1:])):
            raise ValueError("Set energy_grid in frame order with descending energies.")
        if tiff and edges is not None and any(a >= b for a, b in zip(edges, edges[1:])):
            raise ValueError("Supply ascending time-bin edges in frame order.")
        options.update(bin_edges_us=edges, energies_ev=energies)
    if spatial and values.ndim != 3:
        raise ValueError("A density map requires a detector cube.")
    if input_kind == "counts":
        setting("detect_pixels", "detect_pixels")
    options = _resolution_kwargs(base, config.get("resolution"), options, meta.get("flight_path_m"),
                                 paths, warnings)
    t0 = options.get("t0_us")
    times = {"data.delay_us": meta.get("delay_us"), "fit.nominal_time": options.get("nominal_time"),
             "fit.t0_us": _parameter(t0).start if t0 is not None else None}
    nominal = _one(times, exact=True)
    time = _one(times, {f"NPZ.{k}": scalar(k, nominal) for k in ("delay_us", "t0_us")}, warnings, exact=True)
    if options.get("calibration") is not None:
        options["nominal_time"] = time
    else:
        if kind.startswith("nexus") and options.get("flight_path_m") is None:
            raise ValueError("Supply flight_path_m in metadata or the manifest.")
        if t0 is None:
            options["t0_us"] = time
    _pixel_masks(base, meta, arrays if npz else {}, options, files, values.shape[1:] or (1, 1), warnings)
    roi = _one({"data.roi": meta.get("roi"), "roi": config.get("roi")})
    selection, crop = detector_selection(values.shape, roi, max_pixels)
    entries = _get_isotope_entries(config, manifest["frontmatter"])
    components, names = _components(config, entries, base, options)
    excluded = options.pop("excluded") if spatial and np.ndim(options.get("excluded")) == 3 else None
    args = inputs("map" if spatial else "fit", input_kind, values, other,
                   edges if input_kind == "counts" else None, components | options, selection)
    if isinstance(fit_config, _Fields):
        if options.get("fix_densities"):
            fit_config.ignore("density_bounds")
        if not options.get("fit_temperature"):
            fit_config.ignore("temperature_bounds")
        if input_kind == "counts":
            fit_config.ignore("energies_ev")
    if input_kind == "counts" and "energies_ev" in arrays and notes is not None:
        notes.setdefault("unused", set()).add("NPZ.energies_ev")
    if isinstance(record := options.get("calibration"), _Fields):
        for key in args[4].as_dict():
            record.get(key)
        record.get("resolution_path_m")  # Omitted on save when equal to flight_path_m.
    if len(args[2]) != len(names):
        raise ValueError("Supply one density per isotope or group.")
    return args, names, path, input_kind, edges, fit_config, keep, crop, excluded


def _fit_observations(args, *, spatial=False):
    data, selection, _, settings, calibration = args
    energies, observed = data._data.fit_observations(
        _json(settings), calibration, None if spatial else _json(selection))
    return np.asarray(energies), None if spatial else SpectrumData(**observed)


def _process_single_spectrum(base, manifest, output_dir, notes=None):
    args, names, data_path, *_ = _inputs(base, manifest, False, notes=notes)
    result = fit(*args)
    energies, observed = _fit_observations(args)
    energies = np.where(np.isfinite(energies), result.energies_ev, np.nan)
    if output_dir is None:
        summary = dict(warnings=getattr(result.provenance, "warnings", []), termination=result.termination_code)
        if result.region_warning:
            summary["region_warning"] = result.region_warning
        return summary
    densities = result.estimates[:len(names)]
    output_dir.mkdir(parents=True, exist_ok=True)
    result_npz = output_dir / "nereids_spectrum_fit.npz"
    limit = result.provenance.scattering_limit
    np.savez_compressed(
        result_npz,
        **({"scattering_warning": limit.warning} if limit is not None else {}),
        energies_ev=energies,
        transmission=np.where(observed.missing, np.nan, observed.values),
        uncertainty=observed.uncertainty,
        fitted_densities=np.asarray([e.value for e in densities]),
        density_uncertainties=np.asarray([e.standard_error for e in densities], dtype=float),
        isotope_names=np.asarray(names),
    )
    used = energies[np.isfinite(result.residuals.values)]
    summary = _fit_result_summary(result, names)
    summary.update(
        {
            "mode": "single_spectrum",
            "data_path": str(data_path),
            "output_npz": str(result_npz),
            "energy_range_ev": [float(used.min()), float(used.max())],
            "n_energy": int(energies.size),
        }
    )
    return summary


def _process_density_map(base, manifest, output_dir, max_pixels, notes=None):
    args, names, path, input_kind, edges, fit_config, keep, crop, excluded = _inputs(base, manifest, True, max_pixels, notes)
    keys = [_safe_npz_key(name) for name in names]
    if len(set(keys)) != len(keys):
        raise ValueError(f"Choose distinct archive names for the density maps: {list(zip(names, keys))}.")
    data = args[0]
    result = fit_map(*args, excluded=excluded)
    region = args[1].Region[0]

    def crop_plane(plane):
        return plane[..., region.y_start:region.y_end, region.x_start:region.x_end]

    failed = result.failed
    statuses = result.status_counts.as_dict()
    statuses["masked"] -= result.status.size - crop_plane(result.status).size
    warnings = list(getattr(result.provenance, "warnings", []))
    outcome = dict(status_counts=statuses, n_failed=int(failed.sum()), warnings=warnings)
    if result.region_warning:
        outcome["region_warning"] = result.region_warning
    if not statuses.get("fitted"):
        warnings.append("No pixels were fitted. Check the mask and selected region.")
    errors = np.full(result.status.shape, "", dtype=object) if output_dir is not None else None
    for y, x in zip(*np.nonzero(failed)):
        try:
            result.pixel(y, x)
        except nereids.AnalysisError as exc:
            if "first_failure" not in outcome:
                outcome["first_failure"] = dict(
                    detector=dict(row=int(y), column=int(x)),
                    archive=dict(row=int(y) - region.y_start, column=int(x) - region.x_start),
                    message=str(exc),
                )
                warnings.append(f"Failed pixels: {outcome['n_failed']}. At detector row {y}, column {x}: {exc}")
            if errors is None:
                break
            errors[y, x] = str(exc)
    energies, _ = _fit_observations(args, spatial=True)
    if output_dir is None:
        return outcome
    if result.domain_excluded.shape == energies.shape:
        energies[result.domain_excluded] = np.nan
    output_dir.mkdir(parents=True, exist_ok=True)
    result_npz = output_dir / "nereids_density_map.npz"
    groups = result.provenance.settings.spectrum.groups
    planes = {_role(name, groups): plane for name, plane in result.estimates.items()}
    converged = result.converged

    def estimate(role, field="value"):
        if role not in planes:
            return np.full(result.status.shape, np.nan)
        return getattr(planes[role], field)

    def stack(role, size, field="value"):
        return [estimate(f"{role}({i})", field) for i in range(size)]

    arrays_to_save: dict[str, Any] = {
        "statistic_map": result.statistic,
        "status": result.status,
        "degrees_of_freedom_map": np.where(result.fitted, result.degrees_of_freedom, np.nan),
        "energies_ev": energies,
        "converged_map": converged,
        "refinement_level_map": np.where(result.fitted, result.refinement_level, np.nan),
        "max_grid_shift_map": result.max_shift,
        "fit_errors": errors.astype(str),
        "isotope_names": np.asarray(names),
        "temperature_model": result.provenance.temperature_model,
    }
    if result.provenance.scattering_limit is not None:
        arrays_to_save["scattering_warning"] = result.provenance.scattering_limit.warning
    if input_kind == "transmission":
        arrays_to_save["bin_averaged"] = edges is not None
        if arrays_to_save["bin_averaged"]:
            arrays_to_save["bin_edges_us"] = edges
    if input_kind == "counts":
        arrays_to_save.update(bin_edges_us=edges, half_deviance_map=result.half_deviance,
                              uniform_fallback_bins_map=result.uniform_fallback_bins, flux_weighting=result.provenance.flux_weighting)
        if keep:
            arrays_to_save["expected_open"] = np.full(data.values.shape, np.nan)
            arrays_to_save["expected_sample"] = np.full(data.values.shape, np.nan)
            for y, x in zip(*np.nonzero(result.fitted)):
                counts = result.pixel(y, x, data).counts
                arrays_to_save["expected_open"][:, y, x] = counts.expected_open
                arrays_to_save["expected_sample"][:, y, x] = counts.expected_sample
        if fit_config.get("fit_temperature"):
            arrays_to_save.update(temperature_map=estimate("Temperature"),
                                  temperature_uncertainty_map=estimate("Temperature", "standard_error"))
    else:
        arrays_to_save["dropped_infinite_sigma_map"] = np.where(result.fitted, result.dropped_bins, np.nan)
        roles = np.full(result.status.shape, None, dtype=object)
        for p in zip(*np.nonzero(result.fitted)):
            roles[p] = [k for k, v in planes.items() if not v.determined[p]]
        arrays_to_save["undetermined_map"] = np.array([json.dumps(v) for v in roles.flat]).reshape(roles.shape)
    if result.estimates:
        estimates = list(result.estimates.values())
        arrays_to_save.update(parameter_names=np.array(list(result.estimates)),
                              standard_errors=np.stack([e.standard_error for e in estimates]),
                              at_limit=np.stack([e.at_limit for e in estimates]),
                              error_status_labels=np.array(["available", "lower limit", "upper limit", "held",
                                                            "not determined", "unavailable", "not fitted", _NO_DOF]),
                              error_status=np.stack([np.select(
                                  [~result.fitted, np.isfinite(e.standard_error), e.bound != 0, e.determined == 0,
                                   result.unweighted & (result.degrees_of_freedom == 0)],
                                  [6, 0, e.bound.astype(int), 4, 7], default=5).astype(np.uint8) for e in estimates]))

    for key, plane in arrays_to_save.items():
        if isinstance(plane, np.ndarray) and plane.ndim >= 2:
            arrays_to_save[key] = crop_plane(plane)
    limit_counts = {name: int(crop_plane(e.at_limit).sum()) for name, e in result.estimates.items()}
    density_stats = []
    for name, key, density_map, uncertainty_map in zip(
        names, keys, stack("Density", len(groups)), stack("Density", len(groups), "standard_error")
    ):
        density_arr = crop_plane(density_map)
        uncertainty_arr = crop_plane(uncertainty_map)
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
    if input_kind == "counts" and "background" in fit_config:
        arrays_to_save["background_map"] = crop_plane(np.stack(stack("Background", 5)))
        fit_param_stats["background"] = _array_stats(arrays_to_save["background_map"])
    if input_kind == "transmission":
        for key in ("background", "normalization", "temperature_k", "t0_us", "flight_path_m"):
            if key not in fit_config and not (key == "temperature_k" and fit_config.get("fit_temperature")) and not (key in ("t0_us", "flight_path_m") and fit_config.get("fit_energy_scale")):
                continue
            size = {"background": 5, "normalization": 3}.get(key)
            role = {"temperature_k": "Temperature", "t0_us": "TimeZero", "flight_path_m": "FlightPath"}.get(key)
            array = crop_plane(np.stack(stack(key.title(), size)) if size else estimate(role))
            arrays_to_save[key + "_map"] = array
            fit_param_stats[key] = _array_stats(array)
    if "temperature_map" in arrays_to_save:
        fit_param_stats["temperature_k"] = _array_stats(arrays_to_save["temperature_map"])
    temperature = result.provenance.settings.spectrum.temperature
    if temperature is not None:
        stats = fit_param_stats.setdefault("temperature_k", {})
        stats.update(mean=None, std=None, mean_count=0)
        if any(name == "temperature" for name, _, _ in result.held_nuisance):
            e = next(e for e in result.region_fit.estimates if e.name == "temperature")
            stats.update(source="region", value=e.value, state=_state(e, result.region_fit))
        elif not temperature.vary:
            stats.update(source="fixed", value=temperature.start, state="Fixed")
        elif (t := planes.get("Temperature")) is not None:
            unknown = result.fitted & (t.bound == 0) & (t.determined == 0)
            valid = converged & (t.bound == 0) & (t.determined != 0) & np.isfinite(t.value)
            measured = crop_plane(t.value)[crop_plane(valid)]
            stats.update(excluded_at_limit=limit_counts["temperature"], excluded_undetermined=int(crop_plane(unknown).sum()),
                         mean_count=int(measured.size))
            if measured.size:
                stats.update(mean=float(measured.mean()), std=float(measured.std()))
        else:
            stats.update(excluded_at_limit=0, excluded_undetermined=0)
    status = arrays_to_save["status"]
    np.savez_compressed(result_npz, **arrays_to_save)

    provenance = result.provenance.as_dict()
    summary: dict[str, Any] = {
        "mode": "density_map",
        "provenance": provenance,
        **({"calibration_note": _policy["calibration_note"]} if result.provenance.calibration is not None else {}),
        "scattering_limit": provenance["scattering_limit"],
        **outcome,
        "detected_count": result.detected_count,
        "exposure_source": result.exposure_source,
        "complete": result.complete,
        "threads_used": result.threads_used,
        "errors_scaled_by_residual_variance": result.unweighted,
        "input_kind": input_kind,
        "data_path": None if path is None else str(path),
        "output_npz": str(result_npz),
        "energy_range_ev": [float(np.nanmin(energies)), float(np.nanmax(energies))],
        "n_energy": int(energies.size),
        "map_shape": list(status.shape),
        "n_converged": int(converged.sum()),
        "n_total": int(result.fitted.sum() + result.failed.sum()),
        "density_maps": density_stats,
        "limit_counts": limit_counts,
        "crop": crop,
    }
    if input_kind == "counts":
        summary["provenance"]["flux_weighting"] = result.provenance.flux_weighting
        summary["uniform_fallback_bins"] = int(np.nansum(result.uniform_fallback_bins))
    if result.region_fit is not None:
        summary["region_fit"] = _fit_errors(result.region_fit)
    if fit_param_stats:
        summary["fit_param_stats"] = fit_param_stats
    return summary


def _execute(manifest, output_dir, max_pixels=None):
    base = Path(manifest["dataset_path"])
    config = _workflow_config(manifest)
    frontmatter = manifest["frontmatter"]
    tool = (frontmatter["tool"] if "tool" in frontmatter else config.get("tool", "nereids")).lower()
    if tool not in {"nereids", "nereids-mcp", "smcp-nereids"}:
        raise ValueError(f"unsupported manifest tool {tool!r}")
    for section in (frontmatter, config):
        if any(k in section for k in ("solver", "fit_domain")):
            raise ValueError("choose the fitting path with data.kind")
    mode = _normalise_mode(_aliases(config, "mode", "analysis_mode"))
    notes = {"time": [], "overrides": []}
    try:
        if mode in {"single_spectrum", "fit_spectrum", "spectrum"}:
            result = _process_single_spectrum(base, manifest, output_dir, notes)
        elif mode in {"density_map", "spatial_map"}:
            result = _process_density_map(base, manifest, output_dir, max_pixels, notes)
        else:
            raise ValueError(f"unsupported analysis mode {mode!r}")
    except (ValueError, RuntimeError, TypeError, OSError, KeyError, IndexError) as exc:
        if messages := notes["time"] + notes["overrides"]:
            raise ValueError(" ".join([*messages, str(exc)])) from exc
        raise
    if notes["overrides"]:
        result["warnings"] = notes["overrides"] + result.get("warnings", [])
    unused = set(frontmatter.unused()) - {"name", "physics"} if isinstance(frontmatter, _Fields) else set()
    unused.update(notes.get("unused", ()))
    if unused:
        result.setdefault("warnings", []).append("Not used: " + ", ".join(sorted(unused)))
    if notes["time"]:
        if output_dir is None:
            result["warnings"] = notes["time"] + result["warnings"]
        else:
            result["provenance"]["time_notes"] = notes["time"]
    return result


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
        mode = _normalise_mode(_aliases(config, "mode", "analysis_mode"))
        default = "counts_npz" if mode in {"single_spectrum", "fit_spectrum", "spectrum"} else "transmission_npz"
        paths = []
        for key in ("path", "sample_path", "open_beam_path", "uncertainty_path", "mask_path"):
            value = dict.get(data, key)
            if isinstance(value, str):
                path = _resolve_path(Path(manifest["dataset_path"]), value)
                paths.append({"key": key, "path": str(path), "exists": path.exists()})
        result.update(mode=mode, data_kind=_normalise_kind(data.get("kind"), default), data_paths=paths,
                      isotopes=_get_isotope_entries(config, manifest["frontmatter"]))
        _output_directory(manifest, output_dir)
        result.update(_execute(manifest, None, max_pixels))
    except (ValueError, RuntimeError, TypeError, OSError, KeyError, IndexError) as exc:
        result["errors"].append(str(exc))
    result["valid"] = not result["errors"]
    return result
