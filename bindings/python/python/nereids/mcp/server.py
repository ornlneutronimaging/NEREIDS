"""FastMCP server exposing NEREIDS nuclear data tools."""

from __future__ import annotations

import json
import warnings
from functools import wraps
from pathlib import Path
from threading import Lock

try:
    from fastmcp import FastMCP
except ModuleNotFoundError as exc:
    raise ModuleNotFoundError(
        "fastmcp is required for the MCP server. "
        "Install it with: pip install 'nereids[mcp]'"
    ) from exc

import nereids
from nereids import nereids as _native
from nereids.analysis import defaults, energy_grid
from .manifest import (
    _check_version,
    _json_safe,
    _read_manifest,
)
from .workflow import (
    _components,
    _counts_options,
    _number,
    _execute,
    _output_directory,
    _resolution_kwargs,
    _validate_workflow,
)

mcp = FastMCP("nereids")

_registry: dict[str, nereids.ResonanceData] = {}
_capture_lock = Lock()


def _tool(function):
    @wraps(function)
    def call(*args, **kwargs):
        # Python warning filters and native fit workers share process state.
        with _capture_lock, warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            nereids.nereids._warning_log(True)
            try:
                try:
                    response = function(*args, **kwargs)
                finally:
                    native, bound = nereids.nereids._warning_log(False)
                    messages = [str(w.message) for w in caught] + native
                    if bound:
                        for i, text in enumerate(messages):
                            if "stopped at deviance round-off" in text:
                                messages[i] = f"{text} {bound}"
                                break
                        else:
                            messages.append(bound)
            except Exception as exc:
                if messages:
                    exc.warnings = messages
                    exc.args = (f"{exc}\nWarnings: {'; '.join(messages)}", *exc.args[1:])
                raise
        if response.get("fit_statistics", {}).get("termination") == "roundoff":
            messages.append("Calibration stopped at deviance round-off before convergence.")
        response.setdefault("warnings", []).extend(messages)
        if "validation" in response:
            response["validation"]["warnings"] = response["warnings"]
        if "summary_json" in response:
            response["validation_warnings"] = response["warnings"]
            path = Path(response.pop("summary_json"))
            try:
                path.write_text(json.dumps(response, indent=2, allow_nan=False))
            except (OSError, ValueError, TypeError) as exc:
                dataset = args[0] if args else kwargs["dataset_path"]
                return {"success": False, "error": str(exc), "dataset_path": str(Path(dataset).expanduser()),
                        "warnings": response["warnings"], "output_npz": response["results"]["output_npz"]}
            response["summary_json"] = str(path)
        return response

    return mcp.tool()(call)


def _isotope_key(z: int, a: int) -> str:
    """Build a registry key like 'Fe-56'."""
    symbol = nereids.element_symbol(z) or f"Z{z}"
    return f"{symbol}-{a}"


def _reference_options(isotopes, config):
    options = dict(config)
    for component in [*isotopes, *options.get("groups", [])]:
        if not isinstance(component, dict) or not {"initial_density", "density"}.intersection(component):
            raise ValueError("each reference isotope or group requires initial_density or density in atoms/barn")
    components, _ = _components({"groups": options.pop("groups", []), "library": options.pop("library", None)},
                                isotopes, Path.cwd())
    resolution = options.pop("resolution", None)
    if resolution:
        instrument = _resolution_kwargs(Path.cwd(), {"resolution": resolution})
        for key, value in instrument.items():
            if key == "flight_path_m" and key in options:
                continue
            if key in options:
                raise ValueError(f"duplicate resolution setting {key}")
            options[key] = value
    return components | options


@_tool
def sample_temperature(effective_k: float, debye_k: float, lines: list[tuple[float, float, float]]) -> dict:
    """Convert free-gas effective temperature to a sample temperature in kelvin.

    Near the 3/8 Debye floor, invert both interval endpoints. Flag intervals
    reaching or crossing the floor as lacking a positive lower bound.

    Parameters
    ----------
    effective_k : float
        Free-gas effective temperature above the floor, in kelvin.
    debye_k : float
        Positive Debye temperature in kelvin.
    lines : sequence
        One (energy in eV, natural width in eV, target-to-neutron mass ratio)
        triple per resonance.

    Returns
    -------
    dict
        Read the caution and weak_binding_ratios in input order alongside the estimate.
    """
    return nereids.analysis.sample_temperature(effective_k, debye_k, lines).as_dict()


@_tool
def count_correlations(sample_counts: list[list[list[int]]], open_beam_counts: list[list[list[int]]],
                       bin_edges_us: list[float], rectangles: list[tuple[int, int, int, int]],
                       windows: list[tuple[int, int]], mask: list[bool] | None = None,
                       pixel_mask: list[list[bool]] | None = None, detect_pixels: bool = True) -> dict:
    """Measure neighbour and temporal correlations on a homogeneous patch of paired raw counts.

    Supply bin, row, column cubes. Rectangles use row start, row end, column start, column end.
    Ends are exclusive. True mask entries exclude time bins or detector pixels.
    """
    from nereids import analysis
    data = analysis.Dataset.counts(sample_counts, open_beam_counts, bin_edges_us,
                                   pixel_mask=pixel_mask, detect_pixels=detect_pixels, exposure_ratio=1.)
    region = analysis.Selection.region(rectangles)
    return _json_safe(analysis.count_correlations(data, region, windows, mask).as_dict())


@_tool
def calibrate_counts(sample_counts: list[int], open_beam_counts: list[int], bin_edges_us: list[float],
                     isotopes: list[dict], config: dict) -> dict:
    """Calibrate paired counts on measured bin edges in microseconds.

    Supply initial_density or density in atoms/barn. Fit scalar geometry and widths. Triples hold companion
    scalars. Gaussian timing requires positive starts. Tables start as measured. Resolution objects stay
    constant. Vary a parameter. Moderator calibration is unavailable."""
    _counts_options(config)
    calibration, statistics = nereids.calibrate_counts(sample_counts, open_beam_counts, bin_edges_us,
                                   **_reference_options(isotopes, config))
    return {"calibration": calibration.as_dict(), "fit_statistics": statistics}


@_tool
def calibrate_transmission(times_us: list[float], transmission: list[float], sigma: list[float] | None,
                           isotopes: list[dict], config: dict) -> dict:
    """Calibrate transmission on detector times in microseconds.

    Supply sigma or config.unweighted=true with null sigma. Supply initial_density or density in atoms/barn.
    Fit scalar geometry and widths. Triples hold companion scalars. Gaussian timing requires positive starts.
    Tables start as measured. Resolution objects stay constant."""
    calibration, statistics = nereids.calibrate_transmission(times_us, transmission, sigma,
                                         **_reference_options(isotopes, config))
    return {"calibration": calibration.as_dict(), "fit_statistics": statistics}


@_tool
def list_isotopes(z: int) -> dict:
    """List naturally occurring isotopes for element Z with their abundances.

    Parameters
    ----------
    z: Atomic number (e.g., 26 for iron).

    Returns
    -------
    The isotopes list gives z, a, symbol and abundance."""
    if not isinstance(z, int) or z < 1 or z > 118:
        raise ValueError(f"z must be an integer between 1 and 118, got {z}")
    symbol = nereids.element_symbol(z) or f"Z{z}"
    isotopes = nereids.natural_isotopes(z)
    return {"isotopes": [
        {"z": z, "a": za[1], "symbol": f"{symbol}-{za[1]}", "abundance": ab}
        for (za, ab) in isotopes
    ]}


@_tool
def load_endf(
    isotope: str,
    library: str | None = None,
) -> dict:
    """Load ENDF resonance data for an isotope and store it in the registry.

    Parameters
    ----------
    isotope: Isotope string like "Fe-56", "U-238", "Pu-239".
    library: ENDF library name (default: "endf8.1").

    Returns
    -------
    Summary dict with keys: isotope, z, a, n_resonances, scattering_radius,
    target_spin, l_values, endf_library."""
    parsed = nereids.parse_isotope_str(isotope)
    if parsed is None:
        raise ValueError(f"Cannot parse isotope string: {isotope!r}")
    z, a = parsed
    data = nereids.load_endf(z, a, library=library)
    key = _isotope_key(z, a)
    _registry[key] = data
    return {
        "isotope": key,
        "endf_library": data.endf_library,
        "evaluation": data.evaluation,
        "z": data.z,
        "a": data.a,
        "n_resonances": data.n_resonances,
        "scattering_radius": data.scattering_radius,
        "target_spin": data.target_spin,
        "l_values": data.l_values,
    }


@_tool
def get_resonance_parameters(isotope: str) -> dict:
    """Get resonance parameters for a loaded isotope.

    Parameters
    ----------
    isotope: Isotope key (e.g., "Fe-56"). Must be loaded first via load_endf.

    Returns
    -------
    Dict with keys: isotope, z, a, awr, target_spin, scattering_radius,
    n_resonances, l_values, endf_library."""
    data = _registry.get(isotope)
    if data is None:
        raise ValueError(f"Isotope {isotope!r} not loaded. Call load_endf first.")
    return {
        "isotope": isotope,
        "evaluation": data.evaluation,
        "endf_library": data.endf_library,
        "z": data.z,
        "a": data.a,
        "awr": data.awr,
        "target_spin": data.target_spin,
        "scattering_radius": data.scattering_radius,
        "n_resonances": data.n_resonances,
        "l_values": data.l_values,
    }


@_tool
def compute_cross_sections(
    isotope: str,
    energy_min: float = defaults.energy_min,
    energy_max: float = defaults.energy_max,
    n_points: int = defaults.points,
) -> dict:
    """Compute unbroadened cross-sections for a loaded isotope.

    Parameters
    ----------
    isotope: Isotope key (e.g., "Fe-56"). Must be loaded first.
    energy_min: Minimum energy in eV.
    energy_max: Maximum energy in eV.
    n_points: Number of energy points.

    Returns
    -------
    Energy grid, energies, total, elastic, capture and fission arrays."""
    data = _registry.get(isotope)
    if data is None:
        raise ValueError(f"Isotope {isotope!r} not loaded. Call load_endf first.")
    energies, grid = _grid(energy_min, energy_max, n_points)
    xs = nereids.cross_sections(energies, data)
    return {
        "energy_grid": grid,
        "energies": energies.tolist(),
        "provenance": xs["total"].provenance,
        "scattering_limit": xs["total"].provenance["scattering_limit"],
        "total": xs["total"].tolist(),
        "elastic": xs["elastic"].tolist(),
        "capture": xs["capture"].tolist(),
        "fission": xs["fission"].tolist(),
    }


def _grid(low, high, n):
    if not isinstance(n, int) or n < 2:
        raise ValueError("n_points must be an integer of at least 2.")
    spacing = "linear"
    energies = energy_grid(low, high, n, spacing)
    return energies, {"spacing": spacing, "start_ev": float(energies[0]), "stop_ev": float(energies[-1]),
                      "n_points": len(energies)}


def _prediction_response(resolution):
    options = _resolution_kwargs(Path.cwd(), {"resolution": resolution})
    if "family" in options:
        options["resolution"] = options.pop("family")
    return options


@_tool
def compute_transmission(
    isotope: str,
    thickness: float,
    energy_min: float = defaults.energy_min,
    energy_max: float = defaults.energy_max,
    n_points: int = defaults.points,
    temperature_k: float = defaults.temperature_k,
    resolution: str | dict | None = None,
) -> dict:
    """Compute transmission spectrum for a single isotope.

    Parameters
    ----------
    isotope: Isotope key (e.g., "Fe-56"). Must be loaded first.
    thickness: Areal density in atoms/barn.
    energy_min: Minimum energy in eV.
    energy_max: Maximum energy in eV.
    n_points: Number of energy points.
    temperature_k: Free-gas effective temperature in kelvin (0 = no Doppler broadening).
    resolution: Gaussian or tabulated response settings, or "none" for no broadening.

    Returns
    -------
    Energy grid, energies, transmission, temperature_k and provenance."""
    data = _registry.get(isotope)
    if data is None:
        raise ValueError(f"Isotope {isotope!r} not loaded. Call load_endf first.")
    energies, grid = _grid(energy_min, energy_max, n_points)
    temperature_k = _number("temperature_k", temperature_k, minimum=0)
    thickness = _number("thickness", thickness, minimum=0)
    t = nereids.forward_model(
        energies, [(data, thickness)], temperature_k=temperature_k, **_prediction_response(resolution)
    )
    return {
        "energy_grid": grid,
        "energies": energies.tolist(),
        "temperature_k": temperature_k,
        "transmission": t.tolist(),
        "provenance": t.provenance,
    }


@_tool
def forward_model(
    isotopes: list[dict],
    energy_min: float = defaults.energy_min,
    energy_max: float = defaults.energy_max,
    n_points: int = defaults.points,
    temperature_k: float = defaults.temperature_k,
    resolution: str | dict | None = None,
) -> dict:
    """Compute multi-isotope transmission forward model.

    Parameters
    ----------
    isotopes: List of dicts, each with keys "isotope" (str) and "thickness"
              (float in atoms/barn).
              Example: [{"isotope": "Fe-56", "thickness": 0.01}]
    energy_min: Minimum energy in eV.
    energy_max: Maximum energy in eV.
    n_points: Number of energy points.
    temperature_k: Free-gas effective temperature in kelvin (0 = no Doppler broadening).
    resolution: Gaussian or tabulated response settings, or "none" for no broadening.

    Returns
    -------
    Energy grid, energies, transmission, temperature_k and provenance."""
    iso_list = []
    for entry in isotopes:
        key = entry.get("isotope")
        if key is None:
            raise ValueError(f"Missing 'isotope' key in isotope entry: {entry}")
        thickness = entry.get("thickness")
        if thickness is None:
            raise ValueError(f"Missing 'thickness' key in isotope entry: {entry}")
        data = _registry.get(key)
        if data is None:
            raise ValueError(f"Isotope {key!r} not loaded. Call load_endf first.")
        iso_list.append((data, _number("thickness", thickness, minimum=0)))
    energies, grid = _grid(energy_min, energy_max, n_points)
    temperature_k = _number("temperature_k", temperature_k, minimum=0)
    t = nereids.forward_model(energies, iso_list, temperature_k=temperature_k, **_prediction_response(resolution))
    return {
        "energy_grid": grid,
        "energies": energies.tolist(),
        "temperature_k": temperature_k,
        "transmission": t.tolist(),
        "provenance": t.provenance,
    }


@_tool
def detect_isotopes(
    matrix_isotope: str,
    matrix_density: float,
    trace_isotopes: list[str],
    trace_ppm: float = 100.0,
    energy_min: float = defaults.energy_min,
    energy_max: float = defaults.energy_max,
    n_points: int = defaults.points,
    i0: float = defaults.incident,
    temperature_k: float = defaults.temperature_k,
    snr_threshold: float = defaults.threshold,
    resolution: str | dict | None = None,
) -> dict:
    """Analyze detectability of trace isotopes in a matrix.

    Parameters
    ----------
    matrix_isotope: Matrix isotope key (e.g., "Fe-56"). Must be loaded.
    matrix_density: Matrix areal density in atoms/barn.
    trace_isotopes: List of trace isotope keys. Must be loaded.
    trace_ppm: Trace concentration in ppm.
    energy_min: Minimum energy in eV.
    energy_max: Maximum energy in eV.
    n_points: Number of energy points.
    i0: Neutron fluence (counts per bin).
    temperature_k: Free-gas effective temperature in kelvin.
    snr_threshold: Detection requires peak SNR strictly above this threshold.
    resolution: Gaussian or tabulated response settings, or "none" for no broadening.

    Returns
    -------
    Includes energy_grid, trace_ppm, i0, snr_threshold and temperature_k.
    The results list gives isotope, detectable, peak_snr, peak_energy_ev,
    peak_delta_t_per_ppm, opaque_fraction."""
    matrix = _registry.get(matrix_isotope)
    if matrix is None:
        raise ValueError(f"Matrix isotope {matrix_isotope!r} not loaded.")

    traces = []
    for key in trace_isotopes:
        data = _registry.get(key)
        if data is None:
            raise ValueError(f"Trace isotope {key!r} not loaded.")
        traces.append(data)

    energies, grid = _grid(energy_min, energy_max, n_points)
    matrix_density = _number("matrix_density", matrix_density, positive=True)
    temperature_k = _number("temperature_k", temperature_k, minimum=0)
    results = nereids.trace_detectability_survey(
        matrix,
        matrix_density,
        traces,
        trace_ppm,
        energies,
        i0,
        temperature_k=temperature_k,
        snr_threshold=snr_threshold,
        **_prediction_response(resolution),
    )
    survey = [
        {
            "isotope": name,
            "provenance": report.provenance,
            "detectable": report.detectable,
            "peak_snr": report.peak_snr,
            "peak_energy_ev": report.peak_energy_ev,
            "peak_delta_t_per_ppm": report.peak_delta_t_per_ppm,
            "opaque_fraction": report.opaque_fraction,
        }
        for name, report in results
    ]
    return {
        "energy_grid": grid,
        "trace_ppm": trace_ppm,
        "temperature_k": temperature_k,
        "i0": i0,
        "snr_threshold": snr_threshold,
        "results": survey,
    }


@_tool
def extract_resonance_manifest(dataset_path: str) -> dict:
    """Extract a NEREIDS sMCP manifest without running analysis.

    Parameters
    ----------
    dataset_path: Dataset directory or manifest path.

    Returns
    -------
    Dict containing the manifest path, parsed frontmatter, and body preview."""
    manifest = _read_manifest(dataset_path)
    body = manifest["body"]
    return {
        "dataset_path": manifest["dataset_path"],
        "manifest_path": manifest["manifest_path"],
        "frontmatter": _json_safe(manifest["frontmatter"]),
        "body_preview": body[:800] + "..." if len(body) > 800 else body,
    }


def _validation(report, details):
    if details:
        return report
    series = {}

    def compact(value, path):
        if isinstance(value, dict):
            return {k: compact(v, f"{path}.{k}") for k, v in value.items()}
        if isinstance(value, list):
            if len(value) > 128 and all(v is None or isinstance(v, (int, float)) for v in value):
                series[path] = len(value)
                return None
            return [compact(v, f"{path}[{i}]") for i, v in enumerate(value)]
        return value

    for key in ("inputs_used", "provenance"):
        if key in report:
            report[key] = compact(report[key], key)
    if series:
        report["omitted_arrays"] = series
        report["details_hint"] = "Set details=true for all per-bin values."
    return report


@_tool
def validate_resonance_dataset(dataset_path: str, details: bool = False) -> dict:
    """Validate a NEREIDS sMCP dataset before processing.

    Supply transmission uncertainties or explicitly select data.unweighted=true for residual-scaled errors.

    Parameters
    ----------
    dataset_path: Dataset directory or manifest path.
    details: Include numeric arrays longer than 128 entries.

    Returns
    -------
    Validation report with errors, warnings, mode, paths and inputs_used."""
    try:
        manifest = _read_manifest(dataset_path)
        return _validation(_validate_workflow(manifest), details)
    except Exception as exc:
        return {
            "valid": False,
            "errors": [str(exc)],
            "warnings": [],
            "dataset_path": str(Path(dataset_path).expanduser()),
        }


@_tool
def process_resonance_dataset(
    dataset_path: str,
    output_dir: str | None = None,
    max_pixels: int | None = None,
    dry_run: bool = False,
    crop_to_max_pixels: bool = False,
    details: bool = False,
) -> dict:
    """Run a manifest-driven NEREIDS resonance analysis workflow.

    Supply transmission uncertainties or explicitly select data.unweighted=true for residual-scaled errors.

    Parameters
    ----------
    dataset_path: Dataset directory or manifest path.
    output_dir: Optional output directory. Defaults to `<dataset>/output`.
    max_pixels: Maximum pixels in a map or a region pooled into one spectrum.
    dry_run: Validate the fit without writing output files.
    crop_to_max_pixels: Allow cropping an oversized region at its origin.
    details: Include long numeric arrays in dry runs.

    Returns
    -------
    Summary with results.inputs_used or validation.inputs_used for a dry run,
    plus paths to `.npz` artifacts on execution."""
    try:
        manifest = _read_manifest(dataset_path)
        if dry_run:
            validation = _validate_workflow(manifest, max_pixels, output_dir, crop_to_max_pixels=crop_to_max_pixels)
            return {"success": validation["valid"], "dry_run": True, "validation": _validation(validation, details)}

        out = _output_directory(manifest, output_dir)
        summary_path = out / "nereids_mcp_result.json"
        if summary_path.is_file():
            previous = json.loads(summary_path.read_text())
            _check_version(previous)
            unknown = previous.keys() - {"schema_version", "writer_version", "success", "message",
                                         "manifest_path", "output_dir", "results", "warnings", "validation_warnings"}
            if unknown:
                raise ValueError(f"Unsupported summary keys {sorted(unknown)}. Choose another output directory.")
        result = _execute(manifest, out, max_pixels, crop_to_max_pixels=crop_to_max_pixels)
        summary = _json_safe({
            "schema_version": _native._schema_version,
            "writer_version": _native._writer_version,
            "success": True,
            "message": "NEREIDS resonance workflow completed",
            "manifest_path": manifest["manifest_path"],
            "output_dir": str(out),
            "results": result,
        })
        summary["summary_json"] = str(summary_path)
        return summary
    except Exception as exc:
        return {
            "success": False,
            "error": str(exc),
            "dataset_path": str(Path(dataset_path).expanduser()),
        }
