from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import nereids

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


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate key: {key}")
        result[key] = value
    return result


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
            return json.loads(value, object_pairs_hook=_unique)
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
        data = json.loads(text, object_pairs_hook=_unique)
        if not isinstance(data, dict):
            raise ValueError("manifest frontmatter JSON must be an object")
        return data

    try:
        import yaml  # type: ignore
    except ModuleNotFoundError:
        yaml = None
    if yaml is not None:
        class Loader(yaml.SafeLoader):
            def construct_mapping(self, node, deep=False):
                _unique((self.construct_object(k), None) for k, _ in node.value if k.tag != "tag:yaml.org,2002:merge")
                return super().construct_mapping(node, deep)

        data = yaml.load(text, Loader=Loader)
        if data is None:
            return {}
        if not isinstance(data, dict):
            raise ValueError("manifest YAML frontmatter must be a mapping")
        return data

    parsed = []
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
        parsed.append((key.strip(), _parse_scalar(value)))
    if unsupported_nested:
        raise ValueError(
            "nested YAML frontmatter requires PyYAML, or use JSON frontmatter"
        )
    return _unique(parsed)


def _find_manifest_path(dataset_path: Path) -> Path:
    """Find a supported sMCP/NEREIDS manifest file."""
    if not dataset_path.exists():
        raise FileNotFoundError(f"No such manifest file or folder: {dataset_path}")
    if not dataset_path.is_dir():
        if dataset_path.is_file() and dataset_path.suffix.lower() in {".json", ".md"}:
            return dataset_path
        raise ValueError(f"Expected a JSON or Markdown manifest file or a folder, got {dataset_path}.")
    for name in _MANIFEST_NAMES:
        candidate = dataset_path / name
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"No NEREIDS sMCP manifest found in {dataset_path}. "
        f"Expected one of: {', '.join(_MANIFEST_NAMES)}"
    )


class _Fields(dict):
    """Track consumed fields without maintaining a separate list of keys."""
    def __init__(self, values):
        super().__init__(values)
        self.read = {}

    def __getitem__(self, key):
        value = super().__getitem__(key)
        if key not in self.read:
            if isinstance(value, dict):
                self.read[key] = _Fields(value)
            elif isinstance(value, list) and any(isinstance(v, dict) for v in value):
                self.read[key] = [_Fields(v) if isinstance(v, dict) else v for v in value]
            else:
                self.read[key] = None
        child = self.read[key]
        return value if child is None else child

    def get(self, key, default=None):
        if key in self:
            return self[key]
        self.read[key] = None
        return default

    def unused(self, prefix=""):
        # Equal aliases can be compared without parsing the duplicate object.
        for key in self.keys() - self.read.keys():
            yield prefix + str(key)
        for key, value in self.read.items():
            path = prefix + str(key)
            if isinstance(value, _Fields) and value.read:
                yield from value.unused(path + ".")
            elif isinstance(value, list):
                for i, item in enumerate(value):
                    if isinstance(item, _Fields) and item.read:
                        yield from item.unused(f"{path}[{i}].")

    def require_used(self):
        if unused := sorted(self.unused()):
            raise ValueError("Not used: " + ", ".join(unused))

    def ignore(self, *keys):
        for key in keys:
            if dict.get(self, key) is not None:
                self.read.pop(key, None)


def _present(fields):
    """Keep tracking reads when null entries are treated as absent."""
    values = {k: v for k, v in fields.items() if v is not None}
    if isinstance(fields, _Fields):
        values = _Fields(values)
        values.read = fields.read
    return values


def _read_manifest(dataset_path: str | Path) -> dict[str, Any]:
    """Read a manifest file and return metadata, frontmatter, and body."""
    path = Path(dataset_path).expanduser().absolute()
    manifest_path = _find_manifest_path(path)
    dataset_root = manifest_path.parent

    if manifest_path.suffix.lower() == ".json":
        frontmatter = json.loads(manifest_path.read_text(), object_pairs_hook=_unique)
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

    return {
        "dataset_path": str(dataset_root),
        "manifest_path": str(manifest_path),
        "frontmatter": _Fields(frontmatter),
        "body": body,
    }


def _one(declared, files=None, warnings=None, default=None, *, exact=False):
    """Compare declarations before applying a documented file override."""
    values = {k: v for k, v in declared.items() if v is not None}
    known = {k: v for k, v in (files or {}).items() if v is not None}
    if not values and not known:
        return default
    source, chosen = next(iter((values or known).items()))
    for key, other in (values | known).items():
        if key == source or np.array_equal(chosen, other):
            continue
        a, b = np.asarray(chosen), np.asarray(other)
        pair = f"{source} = {chosen}, {key} = {other}"
        if a.shape == b.shape and a.dtype.kind in "bfiu" and b.dtype.kind in "bfiu":
            differ = a != b
            if not exact and "f" in (a.dtype.kind, b.dtype.kind):
                differ &= ~(abs(a - b) < 1e-6 * np.maximum(abs(a), abs(b)))
            if not np.any(differ):
                continue
            if a.ndim:
                i = np.argmax(differ)
                pair = f"{source}[{i}] = {a.flat[i]}, {key}[{i}] = {b.flat[i]}"
        if warnings is None or key in values or not values:
            raise ValueError(f"Conflicting inputs: {pair}.")
        warnings.append(f"Using {source} instead of {key}: {pair}.")
    return chosen


def _archive(name, read, replacement, warnings):
    """An invalid archive field is dispensable only with an explicit replacement."""
    try:
        return read()
    except ValueError as error:
        if replacement is None:
            raise
        warnings.append(f"Discarded invalid {name} in favour of the manifest. {error}")
        return None


def _measured_edges(data, fit, recorded, warnings):
    explicit = data.get("bin_edges_us")
    hint = fit.pop("bin_edges_us", None)
    _one({"data.bin_edges_us": explicit, "fit.bin_edges_us": hint})
    edges = _one({"data.bin_edges_us": explicit}, recorded, warnings, exact=True)
    if edges is None and hint is not None:
        warnings.append("Ignored fit.bin_edges_us. Supply measured edges in data.bin_edges_us.")
    elif explicit is None and hint is not None and not np.array_equal(edges, hint):
        source = next(k for k, v in recorded.items() if v is not None)
        warnings.append(f"Using {source} instead of fit.bin_edges_us. Correct the measured edges with data.bin_edges_us.")
    return _validate_array("bin_edges_us", edges, ndim=1) if edges is not None else None


def _aliases(config, *keys, default=None):
    return _one({k: config.get(k) for k in keys}, default=default)


def _workflow_config(manifest: dict[str, Any]) -> dict[str, Any]:
    """Return the workflow config object from a parsed manifest."""
    frontmatter = manifest["frontmatter"]
    config = _aliases(frontmatter, "analysis", "workflow", "processing", default=frontmatter)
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
    data = _aliases(config, "data", "input", default={})
    if isinstance(data, str):
        return {"path": data}
    if not isinstance(data, dict):
        raise ValueError("workflow data/input section must be an object or path string")
    return data


def _get_fit_config(config: dict[str, Any], base: Path) -> dict[str, Any]:
    fit = _aliases(config, "fit", "fitting", default={})
    if not isinstance(fit, dict):
        raise ValueError("workflow fit/fitting section must be an object")
    if isinstance(fit.get("calibration"), str):
        record = json.loads((base / fit["calibration"]).read_text(), object_pairs_hook=_unique)
        if not isinstance(record, dict):
            raise ValueError(f"Calibration file {fit['calibration']} must contain a JSON object.")
        if isinstance(fit, _Fields):
            fit.read["calibration"] = _Fields(record)
        else:
            return {**fit, "calibration": record}
    return fit


def _nuclide(label):
    text = str(label).strip()
    if match := re.fullmatch(r"(\d+)-?([a-zA-Z]+)", text):
        text = f"{match[2]}-{match[1]}"
    return nereids.parse_isotope_str(re.sub(r"^([a-zA-Z]+)(\d+)$", r"\1-\2", text))


def _get_isotope_entries(config: dict[str, Any], frontmatter: dict[str, Any]) -> list[Any]:
    entries = _aliases(config, "isotopes", "nuclides")
    if entries is None and config.get("isotope") is not None:
        entries = [{"isotope": config["isotope"]}]
    if entries is None and frontmatter.get("isotope") is not None:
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


def _npz_arrays(path: Path, edge_key: str | None) -> dict[str, np.ndarray]:
    if not path.exists():
        raise FileNotFoundError(f"data file does not exist: {path}")
    with np.load(path, allow_pickle=False) as data:
        return {key: np.asarray(data[key]) for key in data.files
                if edge_key is None or key == edge_key or key not in {"tof_edges_us", "bin_edges_us"}}


def _require_npz_keys(
    arrays: dict[str, np.ndarray],
    keys: list[str],
    *,
    context: str,
) -> None:
    missing = [key for key in keys if key not in arrays]
    if missing:
        available = ", ".join(sorted(arrays)) or "<none>"
        required = ", ".join(keys)
        missing_text = ", ".join(missing)
        raise ValueError(
            f"{context} is missing required key(s): {missing_text}. "
            f"Required keys: {required}. Available keys: {available}"
        )


def _load_energy_grid(base, data, arrays, size, edges, fit, warnings):
    """Resolve an explicit grid and any energy columns supplied by files."""
    grid = _aliases(data, "energy_grid", "energies", default={})
    if isinstance(grid, str):
        grid = {"path": grid}
    if not isinstance(grid, dict):
        raise ValueError("energy_grid/energies must be an object or path string")
    key = _one({"energy_grid.key": grid.get("key"), "energy_key": data.get("energy_key"),
                "energies_key": data.get("energies_key")})
    if key and key not in arrays:
        raise ValueError(f"energy key {key!r} not found in data file")
    key = key or "energies_ev"
    path = _resolve_path(base, grid.get("path"))
    files = {f"file.{key}": arrays.get(key), "energy_grid.path": np.loadtxt(path) if path else None}
    explicit = {"data.energies_ev": data.get("energies_ev"), "fit.energies_ev": fit.get("energies_ev")}
    start = stop = None
    if edges is None and all(v is None for v in (*files.values(), *explicit.values())):
        tiff = _normalise_kind(data.get("kind"), "") in {"transmission_tiff", "tiff"}
        first, last = ("energy_max_ev", "energy_min_ev") if tiff else ("energy_min_ev", "energy_max_ev")
        start = _one({"energy_grid.start_ev": grid.get("start_ev"), f"data.{first}": data.get(first)})
        stop = _one({"energy_grid.stop_ev": grid.get("stop_ev"), f"data.{last}": data.get(last)})
    elif dict.get(grid, "start_ev") is not None and dict.get(grid, "stop_ev") is not None:
        start, stop = grid["start_ev"], grid["stop_ev"]
    if start is not None and stop is not None:
        n = _one({"grid.n_points": grid.get("n_points"), "data.n_points": data.get("n_points")}, default=size)
        start, stop = float(start), float(stop)
        values = nereids.analysis.energy_grid(min(start, stop), max(start, stop), int(n))
        explicit["energy_grid"] = values if start < stop else values[::-1]
    correction = _one(explicit)
    if correction is not None:
        correction = _validate_array("energies", correction, ndim=1)
        for source, column in files.items():
            if column is None:
                continue
            recorded = _archive(source, lambda: _validate_array(source, column, ndim=1), correction, warnings)
            files[source] = recorded
            if recorded is not None and recorded.size > 1 and (correction[0] < correction[-1]) != (recorded[0] < recorded[-1]):
                raise ValueError(f"Keep energies in the same order as {source}.")
    energies = _one(explicit, files, warnings)
    if energies is not None:
        return _validate_array("energies", energies, ndim=1)
    if edges is not None:
        return None
    raise ValueError("energy grid is required: provide energies_ev in the data file or energy_grid with start_ev, stop_ev, and n_points")
