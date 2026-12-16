from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import nereids
from nereids.analysis import defaults, fit, map as fit_map, spectrum
from nereids._adapters import detector_selection, prepare, legacy_fit, legacy_map

from .manifest import (
    _array_stats,
    _finite_float_or_none,
    _get_data_config,
    _get_fit_config,
    _get_isotope_entries,
    _json_safe,
    _load_energy_grid,
    _measured_edges,
    _normalise_kind,
    _normalise_mode,
    _npz_arrays,
    _require_npz_keys,
    _resolve_path,
    _workflow_config,
    _SAFE_KEY,
)

def _number(name, value, *, minimum=None, positive=False):
    try:
        value = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"Supply a finite number for {name}.") from None
    if not np.isfinite(value):
        raise ValueError(f"Supply a finite number for {name}.")
    if positive and value <= 0:
        raise ValueError(f"{name} must be positive.")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be at least {minimum}.")
    return value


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
        initial_density = _number(
            "initial_density", entry.get("initial_density", entry.get("density", defaults.density))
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

    kind = _normalise_kind(resolution_config.get("kind"), "")
    if kind in {"none", "disabled", "false"}:
        return {"family": "none"}
    if kind in {"gaussian", "sammy_gaussian"}:
        for key in ("flight_path_m", "delta_t_us", "delta_l_m"):
            if key not in resolution_config:
                raise ValueError(f"Gaussian resolution requires {key}.")
        return {
            "flight_path_m": float(resolution_config["flight_path_m"]),
            "delta_t_us": float(resolution_config["delta_t_us"]),
            "delta_l_m": float(resolution_config["delta_l_m"]),
            **({"delta_e_us": float(resolution_config["delta_e_us"])} if "delta_e_us" in resolution_config else {}),
        }
    if kind in {"tabulated", "file", "resolution_file"}:
        path = _resolve_path(base, resolution_config.get("path"))
        if path is None:
            raise ValueError("tabulated resolution requires a path")
        flight_path_m = float(resolution_config["flight_path_m"])
        return {"resolution": nereids.load_resolution(
            str(path), flight_path_m, extend_response_nearest=resolution_config.get("extend_response_nearest", False))}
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
        initial.append(_number("initial_density", spec.get("initial_density", spec.get("density", defaults.density))))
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


def _fit_notes(notes, errors):
    shown = notes["cautions"] + notes["details"]
    return dict(result_notes=notes, error_summary={
        **errors, "cautions": [s for s in errors["cautions"] if s not in shown],
    })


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
        "error_notes": result.error_notes,
        "default_bound_parameters": result.default_bound_parameters,
        **_fit_notes(result.result_notes, result.error_summary),
        "bound_parameters": result.bound_parameters,
        "errors_conditional": result.errors_conditional,
        **({"stop_message": result.stop_message} if getattr(result, "stop_message", None) else {}),
        "termination": result.termination,
        "converged": result.termination != "roundoff",
        "iterations": int(result.iterations),
        "refinement_level": result.refinement_level,
        "max_grid_shift": result.max_grid_shift,
        "temperature_k": None
        if result.temperature_k is None
        else _finite_float_or_none(result.temperature_k),
    }
    summary.update(exposure_source=result.exposure_source, detected_count=result.detected_count,
                   errors_scaled_by_residual_variance=getattr(result, "errors_scaled_by_residual_variance", False),
                   statistic=result.statistic, degrees_of_freedom=result.degrees_of_freedom, normalization=result.normalization,
                   reference_energy_ev=result.reference_energy_ev, background=result.background)
    if hasattr(result, "half_deviance"):
        summary.update(flux_weighting=result.flux_weighting, uniform_fallback_bins=result.uniform_fallback_bins,
                       half_deviance=result.half_deviance, fitted_background=result.fitted_background)
    else:
        if result.low_count_warning:
            summary["low_count_warning"] = result.low_count_warning
        summary["weight_warning"] = result.weight_warning
        if result.region_warning:
            summary["region_warning"] = result.region_warning
        summary.update(undetermined=result.undetermined, dropped_infinite_sigma=result.dropped_infinite_sigma,
                       bin_averaged=result.bin_averaged, chi_square=result.chi_square,
                       reduced_chi_squared=result._report._reduced,
                       t0_us=result.t0_us, flight_path_m=result.flight_path_m)
    return summary


def _source_kind(meta, path, spatial, arrays):
    text = not spatial and path is not None and path.suffix.lower() != ".npz"
    default = "transmission_npz"
    if "sample_path" in meta or "open_beam_path" in meta:
        if not meta.get("sample_path") or not meta.get("open_beam_path") or path:
            raise ValueError("Provide both NeXus count paths without a separate spectrum.")
        default = "nexus_histogram"
    elif path is not None and path.suffix.lower() == ".npz":
        sample = meta.get("sample_key", "sample_counts")
        beam = meta.get("open_beam_key", "open_beam_counts")
        if not all(isinstance(k, str) and k for k in (sample, beam)) or sample == beam:
            raise ValueError("Supply distinct sample and open-beam keys.")
        declared = str(arrays.get("input_kind", ""))
        if declared not in {"", "counts", "transmission"}:
            raise ValueError("Unknown input_kind in NPZ file.")
        paired = (any(k in arrays for k in ("sample_counts", "open_beam_counts", sample, beam))
                  or "sample_key" in meta or "open_beam_key" in meta)
        if paired or declared == "counts":
            if declared == "transmission":
                raise ValueError("Paired counts conflict with the recorded transmission source.")
            default = "counts_npz"
    if text:
        default = "transmission_text"
    kind = _normalise_kind(meta.get("kind"), default)
    aliases = {"counts": "counts_npz", "nexus": "nexus_histogram", "tiff": "transmission_tiff",
               "transmission": "transmission_text" if text else "transmission_npz",
               "spectrum": "transmission_text" if text else "transmission_npz"}
    source = aliases.get(kind, kind)
    if text and source == "transmission_npz":
        warnings.warn("Reading a text table. Use transmission_text for this file.", stacklevel=2)
        source = "transmission_text"
    if default == "counts_npz" and source != default:
        raise ValueError("This file contains paired counts. Use counts_npz with measured bin edges.")
    if source == "nexus_histogram" and default != source:
        raise ValueError("Specify both NeXus count paths.")
    if source == "transmission_tiff" and path is not None and path.suffix.lower() == ".npz":
        raise ValueError("Choose an NPZ input kind for an NPZ file.")
    keys = {"kind", "roi", "dead_pixels", "pixel_mask", "detected_dead_pixels", "detect_pixels",
            "flight_path_m", "delay_us"}
    if source in {"counts_npz", "nexus_histogram"}:
        keys.update(("pc_ratio", "proton_charge_sample", "proton_charge_ob"))
    elif source in {"transmission_npz", "transmission_text", "transmission_tiff"}:
        keys.update(("uncertainty", "unweighted"))
    else:
        raise ValueError(f"Unsupported data kind: {kind}")
    if source == "nexus_histogram":
        keys.update(("sample_path", "open_beam_path", "sample_tof_unit", "open_beam_tof_unit"))
    else:
        keys.update(("path", "bin_edges_us"))
        if path is None:
            raise ValueError(f"Supply data.path for {source}.")
        if source.endswith("_npz"):
            if path.suffix.lower() != ".npz":
                raise ValueError(f"{kind} requires an NPZ file. For a text table choose transmission_text.")
            keys.update(("edges_key", "mask_key"))
        if source == "counts_npz":
            keys.update(("sample_key", "open_beam_key"))
        elif source == "transmission_text":
            if not text:
                raise ValueError("transmission_text requires a single-spectrum text table.")
            for field in ("energy_key", "transmission_key", "uncertainty_key"):
                if field in meta:
                    raise ValueError(f"Text tables use columns. Replace {field} with {field[:-4]}_column.")
            keys.update(("delimiter", "energy_column", "transmission_column", "uncertainty_column"))
        else:
            keys.update(("energy_grid", "energies", "energy_min_ev", "energy_max_ev", "n_points"))
            if source == "transmission_tiff":
                keys.add("uncertainty_path")
            else:
                keys.update(("transmission_key", "uncertainty_key", "energy_key", "energies_key"))
    unused = sorted(set(meta) - keys)
    if unused:
        raise ValueError(f"{source} does not use data fields {', '.join(unused)}.")
    return source


def _counts_options(options):
    unused = sorted(options.keys() & {"uncertainty", "uncertainty_key", "uncertainty_path", "unweighted"})
    if unused:
        raise ValueError(f"Paired counts do not use {', '.join(unused)}.")


def _exposure(data):
    fields = {"exposure_source": data.exposure_source}
    if data.exposure_ratio is not None:
        fields["pc_ratio"] = data.exposure_ratio
    if data.proton_charges is not None:
        fields["proton_charge_sample"], fields["proton_charge_ob"] = data.proton_charges
    return fields


def _warn_count_arrays(meta, arrays, values):
    def integers(a):
        return (a.dtype.kind in "iuf" and a.size and np.isfinite(a).all()
                and a.min() >= 0 and (a.dtype.kind in "iu" or np.equal(a, np.floor(a)).all()))

    if integers(values) and values.max() >= 10:
        warnings.warn("Transmission contains only nonnegative integers and reaches at least 10. "
                      "Check for raw counts and supply both arms for a counts fit.", stacklevel=3)
    used = {meta.get(f"{name}_key", name) for name in ("transmission", "uncertainty")}
    used.update({"energies_ev", "tof_edges_us", "dead_pixels", "pixel_mask", "detected_dead_pixels"})
    used.update(v for k, v in meta.items() if k.endswith("_key"))
    candidates = [k for k, v in arrays.items() if k not in used and v.shape == values.shape and integers(v)]
    if len(candidates) >= 2:
        warnings.warn(f"Possible paired counts in {candidates}. Using transmission. "
                      "For counts set sample_key and open_beam_key.", stacklevel=3)


def _inputs(base, manifest, spatial, max_pixels=None, *, crop_to_max_pixels=False):
    config = _workflow_config(manifest)
    meta = _get_data_config(config)
    if any("mask_path" in section for section in (manifest["frontmatter"], config, meta)):
        raise ValueError("mask_path is unsupported. Supply data.dead_pixels or store the mask in the NPZ file.")
    used = {}
    path = _resolve_path(base, meta.get("path"))
    arrays = _npz_arrays(path) if path and path.suffix.lower() == ".npz" else {}
    kind = _source_kind(meta, path, spatial, arrays)
    from .inputs import count_roles, text_columns
    used["data_kind"] = kind
    for field in meta:
        if field.endswith("_key") and field != "edges_key":
            _require_npz_keys(arrays, [meta[field]], context=field)
    if kind == "transmission_text":
        table = np.loadtxt(path, delimiter=meta.get("delimiter"))
        if table.ndim != 2 or table.shape[1] < 2:
            raise ValueError("Spectrum text input must have at least two columns.")
        arrays = text_columns(table, meta)
    fit_config = _get_fit_config(config, base)
    options = _resolution_kwargs(base, config) | fit_config
    options.setdefault("endf_library", config.get("endf_library", config.get("library")))
    keep = options.pop("keep_map_spectra", False)
    if not isinstance(keep, bool):
        raise ValueError("keep_map_spectra must be a Boolean.")
    keep = keep and spatial and kind in {"counts_npz", "nexus_histogram"}
    inspect = options.pop("inspect_cached_lines", False)
    if not isinstance(inspect, bool) or (inspect and spatial):
        raise ValueError("Use inspect_cached_lines=true only for a single spectrum.")
    if inspect:
        used["inspect_cached_lines"] = True
    if "fit_energy_range" in options:
        options["fit_energy_range"] = _fit_energy_range(options["fit_energy_range"])
    length = meta.get("flight_path_m")
    edges = _measured_edges(meta, arrays)
    if kind.endswith("_npz") and "bin_edges_us" not in meta:
        key = meta.get("edges_key", "tof_edges_us" if "tof_edges_us" in arrays else "bin_edges_us")
        if key in arrays:
            used["edges_key"] = key
    if kind in {"nexus_histogram", "counts_npz"}:
        _counts_options(options)
        input_kind = "counts"
        if kind.startswith("nexus"):
            for key, unit in meta.items():
                if isinstance(key, str) and key.endswith(("tof_unit", "tof_units")):
                    if key not in {"sample_tof_unit", "open_beam_tof_unit"}:
                        raise ValueError(f"Unknown {key}. Use sample_tof_unit or open_beam_tof_unit.")
                    if not isinstance(unit, str) or unit.strip().lower() not in {
                        "ns", "nanosecond", "nanoseconds", "us", "µs", "μs", "microsecond",
                        "microseconds", "ms", "millisecond", "milliseconds", "s", "sec",
                        "second", "seconds",
                    }:
                        raise ValueError(f"Invalid {key}. Choose ns, us, ms or s.")
            paths = [_resolve_path(base, meta.get(k)) for k in ("sample_path", "open_beam_path")]
            if None in paths or paths[0] == paths[1] or (all(p.exists() for p in paths) and paths[0].samefile(paths[1])):
                raise ValueError("Choose different sample and open-beam files.")
            sample, beam = [
                nereids.load_nexus_histogram(
                    str(_resolve_path(base, meta[f"{key}_path"])),
                    multi_angle_mode="error", tof_unit=meta.get(f"{key}_tof_unit"),
                ) for key in ("sample", "open_beam")
            ]
            used["multi_angle_mode"] = "error"
            for role, arm in [("sample", sample), ("open_beam", beam)]:
                used[f"{role}_path"] = str(_resolve_path(base, meta[f"{role}_path"]))
                used[f"{role}_tof_unit"] = arm.time_unit
                used[f"{role}_offset_us"] = arm.applied_offset_us
                used[f"{role}_tof_unit_override"] = meta.get(f"{role}_tof_unit")
            edges = sample.tof_edges_us
            if edges is None or beam.tof_edges_us is None:
                raise ValueError("NeXus counts require measured time-bin edges.")
            nereids.require_matching_edges(edges, beam.tof_edges_us)
            if length is None:
                length = sample.flight_path_m if sample.flight_path_m is not None else beam.flight_path_m
            if length is None and not any(k in options for k in ("flight_path_m", "calibration", "resolution")):
                raise ValueError("Supply flight_path_m in metadata or the manifest.")
            values, other = sample.counts, beam.counts
        else:
            keys = [meta.get("sample_key", "sample_counts"), meta.get("open_beam_key", "open_beam_counts")]
            if keys[0] == keys[1]:
                raise ValueError("Supply distinct sample and open-beam keys.")
            _require_npz_keys(arrays, keys, context="paired counts")
            used.update(sample_key=keys[0], open_beam_key=keys[1])
            values, other = [arrays[k] for k in keys]
        count_roles(meta, arrays, options)
        charges = [meta.get(k, arrays.get(k)) for k in ("proton_charge_sample", "proton_charge_ob")]
        if any(v is not None for v in charges) and None in charges:
            raise ValueError("Supply both sample and open-beam proton charges.")
        if all(v is not None for v in charges):
            options.setdefault("proton_charges", tuple(float(v) for v in charges))
    else:
        input_kind = "transmission"
        tiff = kind == "transmission_tiff"
        if tiff:
            values = nereids.load_tiff_stack(str(path), pixel_policy="allow")
            sigma_path = _resolve_path(base, meta.get("uncertainty_path"))
            used["uncertainty_path"] = str(sigma_path) if sigma_path else None
            other = nereids.load_tiff_stack(str(sigma_path), pixel_policy="allow") if sigma_path else None
        else:
            key = meta.get("transmission_key", "transmission")
            _require_npz_keys(arrays, [key], context="transmission")
            if kind == "transmission_text":
                used.update(energy_column=int(meta.get("energy_column", 0)),
                            transmission_column=int(meta.get("transmission_column", 1)))
            else:
                used["transmission_key"] = key
            values = arrays[key]
            key = meta.get("uncertainty_key", "uncertainty")
            if key == meta.get("transmission_key", "transmission"):
                raise ValueError("Supply distinct transmission and uncertainty keys.")
            other = arrays.get(key)
            if other is not None:
                if kind == "transmission_text":
                    used["uncertainty_column"] = int(meta.get("uncertainty_column", 2))
                else:
                    used["uncertainty_key"] = key
        _warn_count_arrays(meta, arrays, values)
        if other is None and "uncertainty" in meta:
            if isinstance(meta["uncertainty"], bool):
                raise ValueError("Supply a numeric uncertainty.")
            used["uncertainty_per_pixel_per_bin"] = _number("uncertainty", meta["uncertainty"], positive=True)
            other = np.full(values.shape, used["uncertainty_per_pixel_per_bin"])
        if "unweighted" in meta:
            options["unweighted"] = meta["unweighted"]
        energies = _load_energy_grid(base, meta, arrays, n_expected=len(values))
        if tiff and energies is not None and any(a <= b for a, b in zip(energies, energies[1:])):
            raise ValueError("Set energy_grid in frame order with descending energies.")
        if tiff and edges is not None and any(a >= b for a, b in zip(edges, edges[1:])):
            raise ValueError("Supply ascending time-bin edges in frame order.")
        options.update(bin_edges_us=edges, energies_ev=energies)
    if spatial and values.ndim != 3:
        raise ValueError("A density map requires a detector cube.")
    if "detect_pixels" in meta:
        options.setdefault("detect_pixels", meta["detect_pixels"])
    if "calibration" in options:
        options.update(nominal_path=length, nominal_time=meta.get("delay_us"))
    else:
        options.setdefault("flight_path_m", length)
        options.setdefault("t0_us", meta.get("delay_us"))
    mask_key = meta.get("mask_key", "dead_pixels" if "dead_pixels" in arrays else "pixel_mask")
    masks = [section[key] for section, key in (
        (meta, "dead_pixels"), (meta, "pixel_mask"), (fit_config, "dead_pixels")
    ) if key in section]
    if len(masks) + ("mask_key" in meta) > 1:
        raise ValueError("Choose one of data.mask_key, data.dead_pixels, data.pixel_mask or fit.dead_pixels.")
    if not masks and mask_key in arrays:
        used["mask_key"] = mask_key
        masks.append(arrays[mask_key])
    options["dead_pixels"] = masks[0] if masks else None
    options.setdefault("detected_pixels", meta.get("detected_dead_pixels", arrays.get("detected_dead_pixels")))
    if kind.startswith("nexus"):
        from .inputs import declared_mask
        options["dead_pixels"] = declared_mask(sample, beam, options["dead_pixels"])
    selection, crop = detector_selection(values.shape, meta.get("roi") or config.get("roi"), max_pixels,
                                         crop_to_max_pixels=crop_to_max_pixels)
    components, names = _components(config, _get_isotope_entries(config, manifest["frontmatter"]), base)
    if spatial:
        labels = {}
        for name in names:
            key = _safe_npz_key(name)
            if key in labels:
                raise ValueError(f"Map labels {labels[key]!r} and {name!r} share the NPZ key {key!r}. Rename one.")
            labels[key] = name
    args = prepare("map" if spatial else "fit", input_kind, values, other,
                   edges if input_kind == "counts" else None, selection=selection, **(components | options))
    data = args[0]
    mask = data.pixel_mask
    used.update(selection=selection.as_dict(), crop=crop, max_pixels=max_pixels,
                crop_to_max_pixels=crop_to_max_pixels, keep_map_spectra=keep,
                masked_pixels_on_detector=int(np.count_nonzero(mask)), detected_count=data.detected_count,
                detect_pixels=data._detect_pixels, exposure_source=data.exposure_source,
                unweighted=data.unweighted)
    used["initial_densities"] = [
        {"component": name, "atoms_per_barn": group.density.start, "fixed": not group.density.vary}
        for name, group in zip(names, args[3].spectrum.groups, strict=True)
    ]
    return args, names, path, input_kind, edges, fit_config, keep, crop, used


def _choices(energies, result, used):
    provenance = result._report.provenance.as_dict()
    return _json_safe(dict(inputs_used=used, data_kind=used["data_kind"], crop=used["crop"],
                           provenance=provenance, scattering_limit=provenance["scattering_limit"],
                           n_energy=len(energies), energy_range_ev=[np.nanmin(energies), np.nanmax(energies)]))


def _process_single_spectrum(base, manifest, output_dir, max_pixels=None, *, crop_to_max_pixels=False):
    args, names, data_path, input_kind, edges, *_, used = _inputs(base, manifest, False, max_pixels, crop_to_max_pixels=crop_to_max_pixels)
    result = legacy_fit(fit(*args))
    if result._report.region_warning:
        warnings.warn(result._report.region_warning, stacklevel=2)
    if result.termination == "roundoff":
        warnings.warn(result._report.termination, stacklevel=2)
    data, selection = args[:2]
    observed = spectrum(data, selection)
    if data.sigma is not None:
        area = np.s_[:, :]
        if hasattr(selection, "Region"):
            rect, = selection.Region
            area = np.s_[rect.y_start:rect.y_end, rect.x_start:rect.x_end]
        counts = []
        for values, sigma in zip(data.values, data.sigma, strict=True):
            valid = np.isfinite(values[area]) & np.isfinite(sigma[area]) & (sigma[area] > 0)
            if data.pixel_mask is not None:
                valid &= ~data.pixel_mask[area]
            counts.append(int(np.count_nonzero(valid)))
        used["pixels_averaged"] = counts
        used["spectrum_uncertainty"] = [_finite_float_or_none(v) for v in observed.uncertainty]
    energies = data.energies_ev
    choices = _choices(energies, result, used)
    choices["input_kind"] = input_kind
    if output_dir is None:
        return choices
    output_dir.mkdir(parents=True, exist_ok=True)
    result_npz = output_dir / "nereids_spectrum_fit.npz"
    limit = result._report.provenance.scattering_limit
    source = {"input_kind": input_kind}
    if edges is not None:
        source["tof_edges_us"] = edges
    if input_kind == "counts":
        from .inputs import measured_arms
        source.update(**measured_arms(observed, result._report), **_exposure(data))
    np.savez_compressed(
        result_npz,
        **({"scattering_warning": limit.warning} if limit is not None else {}),
        **source,
        energies_ev=energies,
        transmission=np.where(observed.missing, np.nan, observed.values),
        uncertainty=observed.uncertainty,
        fitted_densities=np.asarray(result.densities),
        density_uncertainties=np.asarray(result.uncertainties, dtype=float),
        isotope_names=np.asarray(names),
    )
    summary = _fit_result_summary(result, names)
    if used.get("inspect_cached_lines") and result.provenance.residual_screen.deficit is not None:
        summary["cached_lines"] = nereids.analysis.residual_coincidences(result)
    summary.update(
        {
            "mode": "single_spectrum",
            **choices,
            "data_path": None if data_path is None else str(data_path),
            "output_npz": str(result_npz),
        }
    )
    return summary


def _process_density_map(base, manifest, output_dir, max_pixels, *, crop_to_max_pixels=False):
    args, names, path, input_kind, edges, fit_config, keep, crop, used = _inputs(
        base, manifest, True, max_pixels, crop_to_max_pixels=crop_to_max_pixels)
    data = args[0]
    result = legacy_map(fit_map(*args), keep, data)
    exclusions = getattr(args[3], "_pixel_exclusions", None)
    if exclusions is not None:
        from hashlib import sha256
        used["pixel_exclusions"] = dict(shape=list(exclusions.shape), axes=["bin", "row", "column"],
                                        count=int(exclusions.sum()), npz_key="pixel_exclusions",
                                        sha256=sha256(exclusions.tobytes(order="C")).hexdigest())
    if result._report.region_warning:
        warnings.warn(result._report.region_warning, stacklevel=2)
    stopped = int(np.count_nonzero(result._report.fitted & ~result.converged_map))
    if stopped:
        unit = "pixel" if stopped == 1 else "pixels"
        warnings.warn(f"{stopped} {unit} stopped at deviance round-off before convergence.", stacklevel=2)
    energies = data.energies_ev
    choices = _choices(energies, result, used)
    choices["input_kind"] = input_kind
    choices["threads_used"] = result.threads_used
    if output_dir is None:
        return choices
    output_dir.mkdir(parents=True, exist_ok=True)
    result_npz = output_dir / "nereids_density_map.npz"
    arrays_to_save: dict[str, Any] = {
        "input_kind": input_kind,
        "statistic_map": result.statistic_map,
        "status": result._report.status,
        "degrees_of_freedom_map": result.degrees_of_freedom_map,
        "energies_ev": energies,
        "converged_map": np.asarray(result.converged_map),
        "refinement_level_map": result.refinement_level_map,
        "max_grid_shift_map": result.max_grid_shift_map,
        "fit_errors": np.asarray([str(e) if e is not None else "" for e in result.errors.flat]).reshape(result.errors.shape),
        "isotope_names": np.asarray(names),
        "temperature_model": result._report.provenance.temperature_model,
    }
    if result._report.provenance.scattering_limit is not None:
        arrays_to_save["scattering_warning"] = result._report.provenance.scattering_limit.warning
    if input_kind == "transmission":
        arrays_to_save["bin_averaged"] = edges is not None
        if arrays_to_save["bin_averaged"]:
            arrays_to_save["bin_edges_us"] = edges
    if input_kind == "counts":
        arrays_to_save.update(**_exposure(data), bin_edges_us=edges, half_deviance_map=result.half_deviance_map,
                              uniform_fallback_bins_map=result.uniform_fallback_bins_map, flux_weighting=result.flux_weighting)
        if keep:
            for field in ("expected_open", "expected_sample"):
                cube = np.full(data.values.shape, np.nan)
                for y, x in zip(*np.nonzero(result._report.fitted)):
                    cube[:, y, x] = getattr(result.fits[y, x], field)
                arrays_to_save[field] = cube
        if fit_config.get("fit_temperature"):
            arrays_to_save.update(temperature_map=result.temperature_map,
                                  temperature_uncertainty_map=result.temperature_uncertainty_map)
    else:
        arrays_to_save["dropped_infinite_sigma_map"] = result.dropped_infinite_sigma_map
        roles = result.undetermined_map
        arrays_to_save["undetermined_map"] = np.array([json.dumps(v) for v in roles.flat]).reshape(roles.shape)
    for key in ("held_bound_parameters", "held_default_bound_parameters"):
        choices[key] = getattr(result._report, key)
        arrays_to_save[key] = np.asarray(choices[key], dtype=str)
    region = args[1].Region[0]
    def crop_plane(plane):
        return plane[..., region.y_start:region.y_end, region.x_start:region.x_end]

    conditional = np.zeros(result._report.status.shape, dtype=bool)
    usable = np.zeros_like(conditional)
    for name, estimate in result._report.estimates.items():
        active = (estimate.bound == 1) | (estimate.bound == 2)
        conditional |= active
        usable |= np.isfinite(estimate.standard_error) & (estimate.standard_error > 0.)
        if name in result.default_bound_parameters:
            arrays_to_save["default_bound_" + _safe_npz_key(name)] = active
    arrays_to_save["errors_conditional"] = conditional & usable
    for key, plane in arrays_to_save.items():
        if isinstance(plane, np.ndarray) and plane.ndim >= 2:
            arrays_to_save[key] = crop_plane(plane)
    if exclusions is not None:
        arrays_to_save["pixel_exclusions"] = exclusions

    def map_stats(plane):
        return _array_stats(np.where(arrays_to_save["converged_map"], plane, np.nan))

    density_stats = []
    for name, density_map, uncertainty_map in zip(
        names, result.density_maps, result.uncertainty_maps
    ):
        key = _safe_npz_key(name)
        density_arr = crop_plane(density_map)
        uncertainty_arr = crop_plane(uncertainty_map)
        arrays_to_save[f"density_{key}"] = density_arr
        arrays_to_save[f"uncertainty_{key}"] = uncertainty_arr
        density_stats.append(
            {
                "isotope": name,
                "density_atoms_per_barn": map_stats(density_arr),
                "uncertainty_atoms_per_barn": map_stats(uncertainty_arr),
            }
        )

    fit_param_stats = {}
    if input_kind == "counts" and "background" in fit_config:
        arrays_to_save["background_map"] = crop_plane(result.background_maps)
        fit_param_stats["background"] = map_stats(arrays_to_save["background_map"])
    if input_kind == "transmission":
        for key in ("background", "normalization", "temperature_k", "t0_us", "flight_path_m"):
            if key not in fit_config and not (key == "temperature_k" and fit_config.get("fit_temperature")) and not (key in ("t0_us", "flight_path_m") and fit_config.get("fit_energy_scale")):
                continue
            size = {"background": 5, "normalization": 3}.get(key)
            array = crop_plane(result._field(key, size))
            arrays_to_save[key + "_map"] = array
            fit_param_stats[key] = map_stats(array)
    status = arrays_to_save["status"]
    counts = result._report.status_counts.as_dict()
    counts["masked"] -= result._report.status.size - status.size
    np.savez_compressed(result_npz, **arrays_to_save)

    summary: dict[str, Any] = {
        "mode": "density_map",
        **choices,
        "detected_count": result.detected_count,
        "exposure_source": result.exposure_source,
        "complete": result.complete,
        "pixels_with_conditional_errors": int(arrays_to_save["errors_conditional"].sum()),
        "default_bound_parameters": result.default_bound_parameters,
        "weight_warning": result._report.weight_warning,
        "errors_scaled_by_residual_variance": result._report.unweighted,
        "status_counts": counts,
        "error_summary": result.error_summary,
        "result_notes": result.result_notes,
        "data_path": None if path is None else str(path),
        "output_npz": str(result_npz),
        "map_shape": list(status.shape),
        "n_converged": int(result.n_converged),
        "n_total": int(result.n_total),
        "n_failed": int(result.n_failed),
        "density_maps": density_stats,
    }
    if input_kind == "counts":
        summary["uniform_fallback_bins"] = int(np.nansum(result.uniform_fallback_bins_map))
    if result._report.region_fit is not None:
        region = result._report.region_fit
        summary["region_fit"] = _fit_notes(region.result_notes.as_dict(), region.error_summary)
    if fit_param_stats:
        summary["fit_param_stats"] = fit_param_stats
    return summary


def _execute(manifest, output_dir, max_pixels=None, *, crop_to_max_pixels=False):
    base = Path(manifest["dataset_path"])
    config = _workflow_config(manifest)
    frontmatter = manifest["frontmatter"]
    tool = frontmatter.get("tool", config.get("tool", "nereids")).lower()
    if tool not in {"nereids", "nereids-mcp", "smcp-nereids"}:
        raise ValueError(f"unsupported manifest tool {tool!r}")
    for section in (frontmatter, config):
        if any(k in section for k in ("solver", "fit_domain")):
            raise ValueError("The input measurement determines the fitting path.")
    mode = _normalise_mode(config.get("mode", config.get("analysis_mode")))
    if mode in {"single_spectrum", "fit_spectrum", "spectrum"}:
        return _process_single_spectrum(base, manifest, output_dir, max_pixels, crop_to_max_pixels=crop_to_max_pixels)
    if mode in {"density_map", "spatial_map"}:
        return _process_density_map(base, manifest, output_dir, max_pixels, crop_to_max_pixels=crop_to_max_pixels)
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


def _validate_workflow(manifest, max_pixels=None, output_dir=None, *, crop_to_max_pixels=False):
    result = {"manifest_path": manifest["manifest_path"], "dataset_path": manifest["dataset_path"],
              "warnings": [], "errors": []}
    try:
        config = _workflow_config(manifest)
        data = _get_data_config(config)
        mode = _normalise_mode(config.get("mode", config.get("analysis_mode")))
        paths = []
        for key in ("path", "sample_path", "open_beam_path", "uncertainty_path"):
            if path := _resolve_path(Path(manifest["dataset_path"]), data.get(key)):
                paths.append({"key": key, "path": str(path), "exists": path.exists()})
        result.update(mode=mode, data_paths=paths,
                      isotopes=_get_isotope_entries(config, manifest["frontmatter"]))
        result["output_dir"] = str(_output_directory(manifest, output_dir))
        result.update(_execute(manifest, None, max_pixels, crop_to_max_pixels=crop_to_max_pixels))
    except (ValueError, RuntimeError, TypeError, OSError, KeyError, IndexError) as exc:
        result["errors"].append(str(exc))
    result["valid"] = not result["errors"]
    return result
