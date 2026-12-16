from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import nereids
from nereids import nereids as _native

_MANIFEST_NAMES = (
    "manifest_intermediate.md",
    "smcp_manifest.md",
    "nereids_manifest.md",
    "nereids_mcp.json",
    "analysis.json",
)
_SAFE_KEY = re.compile(r"[^A-Za-z0-9_]+")


def _json_safe(value: Any) -> Any:
    """Convert numpy/path values to JSON-serializable Python objects."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def _parse_scalar(value: str) -> Any:
    """Parse a small YAML-ish scalar without making PyYAML a hard dependency."""
    value = value.strip()
    if value == "":
        return ""
    if value.lower() in {"true", "false"}:
        return value.lower() == "true"
    if value.lower() in {"null", "none"}:
        return None
    if (value.startswith('"') and value.endswith('"')) or (
        value.startswith("'") and value.endswith("'")
    ):
        return value[1:-1]
    if value.startswith(("[", "{")):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return value
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        return value


def _parse_frontmatter(raw: str) -> dict[str, Any]:
    """Parse JSON frontmatter, PyYAML frontmatter if available, or flat YAML."""
    text = raw.strip()
    if not text:
        return {}
    if text.startswith("{"):
        data = json.loads(text)
        if not isinstance(data, dict):
            raise ValueError("manifest frontmatter JSON must be an object")
        return data

    try:
        import yaml  # type: ignore
    except ModuleNotFoundError:
        yaml = None
    if yaml is not None:
        data = yaml.safe_load(text)
        if data is None:
            return {}
        if not isinstance(data, dict):
            raise ValueError("manifest YAML frontmatter must be a mapping")
        return data

    parsed: dict[str, Any] = {}
    unsupported_nested = False
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if line[:1].isspace() or stripped.startswith("- "):
            unsupported_nested = True
            continue
        if ":" not in stripped:
            raise ValueError(f"cannot parse manifest frontmatter line: {line!r}")
        key, value = stripped.split(":", 1)
        parsed[key.strip()] = _parse_scalar(value)
    if unsupported_nested:
        raise ValueError(
            "nested YAML frontmatter requires PyYAML, or use JSON frontmatter"
        )
    return parsed


def _find_manifest_path(dataset_path: Path) -> Path:
    """Find a supported sMCP/NEREIDS manifest file."""
    if dataset_path.is_file() and dataset_path.name in _MANIFEST_NAMES:
        return dataset_path
    root = dataset_path if dataset_path.is_dir() else dataset_path.parent
    for name in _MANIFEST_NAMES:
        candidate = root / name
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"No NEREIDS sMCP manifest found in {root}. "
        f"Expected one of: {', '.join(_MANIFEST_NAMES)}"
    )


def _check_version(data):
    if "schema_version" not in data:
        return
    version = data["schema_version"]
    if not isinstance(version, str) or not re.fullmatch(r"[0-9]+[.][0-9]+", version):
        raise ValueError("Damaged schema version")
    _native._check_version(version)


def _read_manifest(dataset_path: str | Path) -> dict[str, Any]:
    """Read a manifest file and return metadata, frontmatter, and body."""
    path = Path(dataset_path).expanduser().resolve()
    manifest_path = _find_manifest_path(path)
    dataset_root = manifest_path.parent

    if manifest_path.suffix == ".json":
        frontmatter = json.loads(manifest_path.read_text())
        if not isinstance(frontmatter, dict):
            raise ValueError(f"{manifest_path} must contain a JSON object")
        body = ""
    else:
        content = manifest_path.read_text()
        if not content.lstrip().startswith("---"):
            raise ValueError(
                f"{manifest_path} must start with YAML/JSON frontmatter delimited by ---"
            )
        parts = content.split("---", 2)
        if len(parts) < 3:
            raise ValueError(f"{manifest_path} is missing closing frontmatter ---")
        frontmatter = _parse_frontmatter(parts[1])
        body = parts[2].strip()

    _check_version(frontmatter)
    return {
        "dataset_path": str(dataset_root),
        "manifest_path": str(manifest_path),
        "frontmatter": frontmatter,
        "body": body,
    }


def _workflow_config(manifest: dict[str, Any]) -> dict[str, Any]:
    """Return the workflow config object from a parsed manifest."""
    frontmatter = manifest["frontmatter"]
    config = (
        frontmatter.get("analysis")
        or frontmatter.get("workflow")
        or frontmatter.get("processing")
        or frontmatter
    )
    if not isinstance(config, dict):
        raise ValueError("manifest analysis/workflow section must be an object")
    return config


def _resolve_path(base: Path, value: str | Path | None) -> Path | None:
    """Resolve a manifest path relative to the dataset root."""
    if value is None:
        return None
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = base / path
    return path.resolve()


def _normalise_mode(mode: Any) -> str:
    return str(mode or "").strip().lower().replace("-", "_")


def _normalise_kind(kind: Any, default: str) -> str:
    return str(kind or default).strip().lower().replace("-", "_")


def _get_data_config(config: dict[str, Any]) -> dict[str, Any]:
    data = config.get("data") or config.get("input") or {}
    if isinstance(data, str):
        return {"path": data}
    if not isinstance(data, dict):
        raise ValueError("workflow data/input section must be an object or path string")
    return data


def _get_fit_config(config: dict[str, Any], base: Path) -> dict[str, Any]:
    fit = config.get("fit") or config.get("fitting") or {}
    if not isinstance(fit, dict):
        raise ValueError("workflow fit/fitting section must be an object")
    record = fit.get("calibration")
    if isinstance(record, str):
        record = json.loads((base / record).read_text())
    if record is not None:
        if not isinstance(record, dict):
            raise ValueError("Supply a calibration object or the path to one.")
        _check_version(record)
        return {**fit, "calibration": record}
    return fit


def _get_isotope_entries(config: dict[str, Any], frontmatter: dict[str, Any]) -> list[Any]:
    entries = config.get("isotopes") or config.get("nuclides")
    if entries is None and "isotope" in config:
        entries = [{"isotope": config["isotope"]}]
    if entries is None and "isotope" in frontmatter:
        entries = [{"isotope": frontmatter["isotope"]}]
    if entries is None:
        return []
    if isinstance(entries, (str, dict)):
        return [entries]
    if not isinstance(entries, list):
        raise ValueError("isotopes must be a string, object, or list")
    return entries


def _array_stats(values: np.ndarray) -> dict[str, Any]:
    arr = np.asarray(values, dtype=float)
    finite = arr[np.isfinite(arr)]
    stats: dict[str, Any] = {
        "shape": list(arr.shape),
        "finite_count": int(finite.size),
        "nan_count": int(np.isnan(arr).sum()),
    }
    if finite.size:
        stats.update(
            {
                "min": float(np.min(finite)),
                "max": float(np.max(finite)),
                "mean": float(np.mean(finite)),
            }
        )
    return stats


def _validate_array(name: str, values: Any, ndim: int | None = None) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if ndim is not None and arr.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}D, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError(f"{name} must not be empty")
    if name not in {"transmission", "uncertainty"} and not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values")
    return np.ascontiguousarray(arr)


def _require_same_shape(
    reference_name: str,
    reference: np.ndarray,
    *others: tuple[str, np.ndarray],
) -> None:
    """Require arrays that share a physical axis/layout to have equal shape."""
    for name, arr in others:
        if arr.shape != reference.shape:
            raise ValueError(
                f"{reference_name} and {name} must have matching shapes, "
                f"got {reference.shape} and {arr.shape}"
            )


def _finite_float_or_none(value: Any) -> float | None:
    scalar = float(value)
    return scalar if math.isfinite(scalar) else None


def _npz_arrays(path: Path) -> dict[str, np.ndarray]:
    if not path.exists():
        raise FileNotFoundError(f"data file does not exist: {path}")
    with np.load(path, allow_pickle=False) as data:
        return {key: np.asarray(data[key]) for key in data.files}


def _require_npz_keys(
    arrays: dict[str, np.ndarray],
    keys: list[str],
    *,
    context: str,
) -> None:
    if any(not isinstance(key, str) or not key for key in keys):
        raise ValueError(f"Supply an array name for {context}. Available keys: {sorted(arrays)}")
    missing = [key for key in keys if key not in arrays]
    if missing:
        available = ", ".join(sorted(arrays)) or "<none>"
        required = ", ".join(keys)
        missing_text = ", ".join(missing)
        raise ValueError(
            f"{context} is missing required key(s): {missing_text}. "
            f"Required keys: {required}. Available keys: {available}"
        )


def _measured_edges(data, arrays):
    available = {} if arrays is None else arrays
    if "edges_key" in data:
        key = data["edges_key"]
        _require_npz_keys(available, [key], context="edges_key")
        if "bin_edges_us" in data:
            raise ValueError("Choose edges_key or bin_edges_us.")
        edges = available[key]
    else:
        edges = data.get("bin_edges_us", available.get("tof_edges_us", available.get("bin_edges_us")))
    return None if edges is None else _validate_array("bin_edges_us", edges, ndim=1)


def _load_energy_grid(
    base: Path,
    data_config: dict[str, Any],
    arrays: dict[str, np.ndarray] | None,
    n_expected: int | None = None,
) -> np.ndarray | None:
    """Load or synthesize an energy grid from manifest config and data arrays."""
    grid_config = data_config.get("energy_grid") or data_config.get("energies") or {}
    if isinstance(grid_config, str):
        grid_config = {"path": grid_config}
    if not isinstance(grid_config, dict):
        raise ValueError("energy_grid/energies must be an object or path string")

    keys = [section[field] for section, field in (
        (grid_config, "key"), (data_config, "energy_key"), (data_config, "energies_key")
    ) if field in section]
    if keys:
        _require_npz_keys(arrays or {}, keys, context="energy key")
        if len(set(keys)) > 1:
            raise ValueError("Choose one energy key.")
        return _validate_array("energies", arrays[keys[0]], ndim=1)

    if arrays is not None and "energies_ev" in arrays:
        return _validate_array("energies", arrays["energies_ev"], ndim=1)

    path = _resolve_path(base, grid_config.get("path"))
    if path is not None:
        return _validate_array("energies", np.loadtxt(path), ndim=1)

    measured = _measured_edges(data_config, arrays)
    if measured is not None and not grid_config:
        return None

    tiff = _normalise_kind(data_config.get("kind"), "") in {"transmission_tiff", "tiff"}
    start = grid_config.get("start_ev", data_config.get("energy_max_ev" if tiff else "energy_min_ev"))
    stop = grid_config.get("stop_ev", data_config.get("energy_min_ev" if tiff else "energy_max_ev"))
    n_points = grid_config.get("n_points", data_config.get("n_points", n_expected))
    if start is None or stop is None or n_points is None:
        raise ValueError(
            "energy grid is required: provide energies_ev in the data file or "
            "energy_grid with start_ev, stop_ev, and n_points"
        )
    start, stop = float(start), float(stop)
    grid = nereids.analysis.energy_grid(min(start, stop), max(start, stop), int(n_points))
    return grid if start < stop else grid[::-1]
