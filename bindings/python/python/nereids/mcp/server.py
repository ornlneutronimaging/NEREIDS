"""FastMCP server exposing NEREIDS nuclear data tools."""

from __future__ import annotations

import math
import re
from pathlib import Path

try:
    from fastmcp import FastMCP
    from pydantic import StrictBool
except ModuleNotFoundError as exc:
    raise ModuleNotFoundError(
        "fastmcp is required for the MCP server. "
        "Install it with: pip install 'nereids[mcp]'"
    ) from exc

import nereids
from nereids.analysis import defaults, energy_grid
from .manifest import (
    _Fields,
    _json_safe,
    _read_manifest,
)
from .output import publish
from .settings import check_options, inputs
from .workflow import (
    _components,
    _errors,
    _execute,
    _output_directory,
    _resolution_kwargs,
    _validate_workflow,
)

mcp = FastMCP("nereids")

_registry: dict[str, nereids.ResonanceData] = {}

def _isotope_key(z: int, a: int) -> str:
    """Build a registry key like 'Fe-56'."""
    symbol = nereids.element_symbol(z) or f"Z{z}"
    return f"{symbol}-{a}"


def _reference_options(isotopes, config):
    arguments = _Fields(dict(isotopes=isotopes, config=config))
    isotopes, config = arguments["isotopes"], arguments["config"]
    options = {k: config[k] for k in config}
    check_options(options)
    for component in [*isotopes, *options.get("groups", [])]:
        fields = component if isinstance(component, dict) else {}
        values = [fields[k] for k in ("initial_density", "density") if fields.get(k) is not None]
        if not values or any(type(v) not in (int, float) or not math.isfinite(v) for v in values):
            raise ValueError("each reference isotope or group requires a finite number for initial_density or density in atoms/barn")
    components, _ = _components({"groups": options.pop("groups", []), "library": options.pop("library", None)},
                                isotopes, Path.cwd(), options)
    resolution = options.pop("resolution", None)
    prepared = components | _resolution_kwargs(Path.cwd(), resolution, options)
    if isinstance(selection := options.get("selection"), _Fields):
        for rect in selection.get("Region", []):
            if isinstance(rect, dict):
                for key in ("x_start", "x_end", "y_start", "y_end"):
                    rect.get(key)
        selection.get("Pixel")
        selection.get("Map")
    unused = sorted(arguments.unused())
    # A reference can reuse isotope entries with redundant individual densities.
    member_density = r"config\.groups\[\d+\]\.members\[\d+\]\.(initial_)?density"
    if unknown := [k for k in unused if not re.fullmatch(member_density, k)]:
        raise ValueError("Not used: " + ", ".join(unknown))
    return prepared, unused


@mcp.tool()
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


def _reference(path, values, other, axis, prepared):
    options, unused = prepared
    if path == "counts":
        bound = {"sample_counts", "open_beam_counts", "bin_edges_us", "mode", "path", "values", "other", "axis"}
        if duplicate := bound.intersection(options):
            raise TypeError(f"Duplicate calibration arguments {sorted(duplicate)}")
        if "t0_us" not in options:
            raise TypeError("Supply t0_us in config.")
        if "energies" in options:
            raise nereids.analysis._input("Measured detector time-bin edges in microseconds are required.")
    progress = options.pop("progress", None)
    options.pop("keep_map_spectra", None)
    options.pop("prediction", None)
    data, selection, items, settings, _ = inputs("calibrate", path, values, other, axis, options)
    report = nereids.analysis.calibrate(data, selection, items, settings, progress)
    key = "chi_square" if report.statistic_kind == "ChiSquare" else "deviance"
    provenance = report.provenance.as_dict()
    statistics = {"provenance": provenance, key: report.statistic,
        **({"warnings": provenance["warnings"]} if "warnings" in provenance else {}),
        "degrees_of_freedom": report.degrees_of_freedom,
        "bound_parameters": report.bound_parameters, "errors_conditional": report.errors_conditional,
        **({"stop_message": report.stop_message} if getattr(report, "stop_message", None) else {}),
        "termination": report.termination, "iterations": report.iterations, "threads_used": report.threads_used,
        "flux_weighting": report.flux_weighting, "uniform_fallback_bins": report.grid.uniform_fallback_bins,
        "max_pre_origin_fraction": report.grid.max_pre_origin_fraction,
        "refinement_level": report.grid.level, "max_grid_shift": report.grid.max_shift,
        "reference_energy_ev": report.reference_energy_ev,
        "errors_scaled_by_residual_variance": report.errors_scaled_by_residual_variance,
        "exposure_source": report.exposure_source, "detected_count": report.detected_count}
    if report.region_warning:
        statistics["region_warning"] = report.region_warning
    calibration = report.calibration.as_dict()
    rows = zip(calibration["covariance_roles"], report.standard_errors, calibration["active_bounds"], strict=True)
    statistics.update(_errors(rows, report))
    if unused:
        statistics["warnings"] = statistics.get("warnings", []) + ["Not used: " + ", ".join(unused)]
    return {"calibration": calibration, "fit_statistics": statistics}


@mcp.tool()
def calibrate_counts(sample_counts: list[int], open_beam_counts: list[int], bin_edges_us: list[float],
                     isotopes: list[dict], config: dict) -> dict:
    """Calibrate paired counts on measured bin edges in microseconds.

    Supply initial_density or density in atoms/barn. Gaussian timing (µs) and path (m) use W = √2 σ
    in exp(−x²/W²). Scalar inputs free geometry and timing (positive start). Geometry triples hold
    scalar widths constant.

    Parameters
    ----------
    config : dict
        Measured tables stay constant by default. To fit scale and exponent, set family="tabulated"
        with two (start, lower, upper) triples in shape. For family="moderator", supply six shape
        values. Set family and shape outside resolution."""
    return _reference("counts", sample_counts, open_beam_counts, bin_edges_us,
                      _reference_options(isotopes, config))


@mcp.tool()
def calibrate_transmission(times_us: list[float], transmission: list[float], sigma: list[float] | None,
                           isotopes: list[dict], config: dict) -> dict:
    """Calibrate transmission on detector times in microseconds.

    Supply sigma or config.unweighted=true with null sigma. Give initial_density or density in atoms/barn.
    Gaussian timing (µs) and path (m) use W = √2 σ in exp(−x²/W²). Scalars free geometry and timing
    (positive start). Geometry triples fix scalar widths."""
    return _reference("transmission", transmission, sigma, times_us,
                      _reference_options(isotopes, config))


@mcp.tool()
def list_isotopes(z: int) -> list[dict]:
    """List naturally occurring isotopes for element Z with their abundances.

    Parameters
    ----------
    z: Atomic number (e.g., 26 for iron).

    Returns
    -------
    List of dicts with keys: z, a, symbol, abundance."""
    if not isinstance(z, int) or z < 1 or z > 118:
        raise ValueError(f"z must be an integer between 1 and 118, got {z}")
    symbol = nereids.element_symbol(z) or f"Z{z}"
    isotopes = nereids.natural_isotopes(z)
    return [
        {"z": z, "a": za[1], "symbol": f"{symbol}-{za[1]}", "abundance": ab}
        for (za, ab) in isotopes
    ]


@mcp.tool()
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


@mcp.tool()
def get_resonance_parameters(isotope: str) -> dict:
    """Get resonance parameters for a loaded isotope.

    Parameters
    ----------
    isotope: Isotope key (e.g., "Fe-56"). Must be loaded first via load_endf.

    Returns
    -------
    Dict with keys: isotope, z, a, awr, target_spin, scattering_radius,
    n_resonances, l_values."""
    data = _registry.get(isotope)
    if data is None:
        raise ValueError(f"Isotope {isotope!r} not loaded. Call load_endf first.")
    return {
        "isotope": isotope,
        "evaluation": data.evaluation,
        "z": data.z,
        "a": data.a,
        "awr": data.awr,
        "target_spin": data.target_spin,
        "scattering_radius": data.scattering_radius,
        "n_resonances": data.n_resonances,
        "l_values": data.l_values,
    }


@mcp.tool()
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
    Dict with keys: energies, total, elastic, capture, fission (all as lists)."""
    data = _registry.get(isotope)
    if data is None:
        raise ValueError(f"Isotope {isotope!r} not loaded. Call load_endf first.")
    energies = energy_grid(energy_min, energy_max, n_points)
    xs = nereids.cross_sections(energies, data)
    return {
        "energies": energies.tolist(),
        "provenance": xs["total"].provenance,
        "scattering_limit": xs["total"].provenance["scattering_limit"],
        "total": xs["total"].tolist(),
        "elastic": xs["elastic"].tolist(),
        "capture": xs["capture"].tolist(),
        "fission": xs["fission"].tolist(),
    }


def _prediction_response(resolution):
    fields = _Fields(dict(resolution=resolution))
    options = _resolution_kwargs(Path.cwd(), fields["resolution"])
    fields.require_used()
    if "family" in options:
        options["resolution"] = options.pop("family")
    return options


@mcp.tool()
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
    Dict with keys: energies, transmission (as lists)."""
    data = _registry.get(isotope)
    if data is None:
        raise ValueError(f"Isotope {isotope!r} not loaded. Call load_endf first.")
    energies = energy_grid(energy_min, energy_max, n_points)
    t = nereids.forward_model(
        energies, [(data, thickness)], temperature_k=temperature_k, **_prediction_response(resolution)
    )
    return {
        "energies": energies.tolist(),
        "transmission": t.tolist(),
        "provenance": t.provenance,
    }


@mcp.tool()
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
    Dict with keys: energies, transmission (as lists)."""
    iso_list = []
    fields = _Fields(dict(isotopes=isotopes))
    for entry in fields["isotopes"]:
        key = entry.get("isotope")
        if key is None:
            raise ValueError(f"Missing 'isotope' key in isotope entry: {entry}")
        thickness = entry.get("thickness")
        if thickness is None:
            raise ValueError(f"Missing 'thickness' key in isotope entry: {entry}")
        data = _registry.get(key)
        if data is None:
            raise ValueError(f"Isotope {key!r} not loaded. Call load_endf first.")
        iso_list.append((data, thickness))
    fields.require_used()
    energies = energy_grid(energy_min, energy_max, n_points)
    t = nereids.forward_model(energies, iso_list, temperature_k=temperature_k, **_prediction_response(resolution))
    return {
        "energies": energies.tolist(),
        "transmission": t.tolist(),
        "provenance": t.provenance,
    }


@mcp.tool()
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
) -> list[dict]:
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
    snr_threshold: Minimum SNR for "detectable" verdict.
    resolution: Gaussian or tabulated response settings, or "none" for no broadening.

    Returns
    -------
    List of dicts with keys: isotope, detectable, peak_snr, peak_energy_ev,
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

    energies = energy_grid(energy_min, energy_max, n_points)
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
    return [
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


@mcp.tool()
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


@mcp.tool()
def validate_resonance_dataset(dataset_path: str) -> dict:
    """Validate a NEREIDS sMCP dataset before processing.

    Supply transmission uncertainties or explicitly select data.unweighted=true for residual-scaled errors.

    Parameters
    ----------
    dataset_path: Dataset directory or manifest path.

    Returns
    -------
    Validation report with errors, warnings, inferred mode, and data paths."""
    try:
        manifest = _read_manifest(dataset_path)
        return _validate_workflow(manifest)
    except Exception as exc:
        return {
            "valid": False,
            "errors": [str(exc)],
            "warnings": [],
            "dataset_path": str(Path(dataset_path).expanduser()),
        }


@mcp.tool()
def process_resonance_dataset(
    dataset_path: str,
    output_dir: str | None = None,
    max_pixels: int | None = None,
    dry_run: StrictBool = False,
) -> dict:
    """Run a manifest-driven NEREIDS resonance analysis in a new nereids_fit_N folder.

    Supply transmission uncertainties or explicitly select data.unweighted=true for residual-scaled errors.
    Existing files stay untouched. Paths include a fit folder below output_dir.
    Use the returned paths. Delete unwanted fit folders manually.

    Parameters
    ----------
    dataset_path: Dataset directory or manifest path.
    output_dir: Optional output directory. Defaults to `<dataset>/output`.
    max_pixels: Optional safety crop for spatial workflows.
    dry_run: Validate the fit without writing output files.

    Returns
    -------
    JSON-safe summary with absolute paths in fit_dir, summary_json and results.output_npz."""
    try:
        check_options({"dry_run": dry_run})
        manifest = _read_manifest(dataset_path)
        if dry_run:
            validation = _validate_workflow(manifest, max_pixels, output_dir)
            return {"success": validation["valid"], "dry_run": True, "validation": validation}

        out = _output_directory(manifest, output_dir)
        return publish(manifest, out, lambda work: _execute(manifest, work, max_pixels))
    except Exception as exc:
        return {
            "success": False,
            "error": str(exc),
            "dataset_path": str(Path(dataset_path).expanduser()),
        }
