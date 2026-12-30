"""Analysis of detector spectra and maps in acquisition order.

Fitted temperatures and their uncertainties refer to the free-gas effective temperature in kelvin.
"""

import json
from copy import deepcopy

import numpy as np

from . import nereids as _native
from .nereids import AnalysisError, Calibration

_policy = _native._defaults()


def _input(message):
    error = AnalysisError(message)
    error.kind = "Input"
    error.message = error.summary = error.detail = message
    return error


def _plain(v):
    if isinstance(v, _Record):
        return v.as_dict()
    if isinstance(v, dict):
        return {k: _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    if isinstance(v, Calibration):
        return v.as_dict()
    return v


def _json(value):
    fields = _plain(value)
    try:
        return json.dumps(fields, default=lambda x: x.tolist(), allow_nan=False)
    except (ValueError, TypeError, AttributeError) as exc:
        raise _input("Supply finite numbers and valid analysis fields.") from exc


def _wrap(v):
    if isinstance(v, dict):
        if v.keys() == {"Fixed"}:
            return Param.fixed(v["Fixed"])
        if v.keys() == {"Free"}:
            return Param.free(**v["Free"])
        return _Record(**v)
    if isinstance(v, list):
        return [_wrap(x) for x in v]
    return v


class _Record:
    def __init__(self, **fields):
        self.__dict__.update({k: _wrap(v) for k, v in fields.items()})

    def as_dict(self):
        return {k: _plain(v) for k, v in vars(self).items() if not k.startswith("_")}


class Param(_Record):
    """A constant or a free parameter with optional lower and upper limits."""

    @classmethod
    def fixed(cls, value):
        return cls(start=float(value), vary=False, lower=None, upper=None)

    @classmethod
    def free(cls, start, lower=None, upper=None):
        return cls(start=float(start), vary=True, lower=lower, upper=upper)

    def as_dict(self):
        if not self.vary:
            return {"Fixed": self.start}
        return {"Free": dict(start=self.start, lower=self.lower, upper=self.upper)}


def _mask(mask):
    m = np.asarray(mask, dtype=bool)
    if m.ndim != 2:
        raise _input("Supply a two-dimensional detector mask.")
    return dict(v=1, dim=m.shape, data=m.ravel())


class Selection(_Record):
    """Detector coordinates use zero-based rows and columns and exclusive region ends."""

    @classmethod
    def pixel(cls, row, column):
        return cls(Pixel=[row, column])

    @classmethod
    def region(cls, rectangles):
        return cls(Region=[dict(y_start=a, y_end=b, x_start=c, x_end=d) for a, b, c, d in rectangles])

    @classmethod
    def map(cls, mask):
        return cls(Map=_mask(mask))


def _cube(values):
    a = np.asarray(values)
    if a.ndim not in (1, 3) or a.dtype.kind not in "iuf":
        raise _input("Supply a numeric spectrum or (bin, row, column) cube.")
    return a[:, None, None] if a.ndim == 1 else a


def _float_chunks(a):
    for chunk in np.nditer(a, order="C", flags=["external_loop", "buffered", "zerosize_ok"],
                           buffersize=65536):
        values = np.ascontiguousarray(chunk, dtype=np.float64)
        if a.dtype.kind in "iu" and a.dtype.itemsize == 8:
            with np.errstate(invalid="ignore"):
                if not np.array_equal(chunk, values.astype(a.dtype)):
                    raise _input("Supply detector counts exactly representable in double precision.")
        yield values


def _readonly(value):
    if isinstance(value, np.ndarray):
        value = value.view()
        value.setflags(write=False)
    return tuple(value) if isinstance(value, list) else value


class _DatasetFields(_Record):
    def __init__(self, **fields):
        self.__dict__.update({k: _readonly(v) for k, v in fields.items()})

    def __setattr__(self, name, value):
        raise AttributeError("Dataset fields are read-only. Make a new Dataset to change the measurement.")

    def __delattr__(self, name):
        self.__setattr__(name, None)


class Dataset(_DatasetFields):
    """A detector measurement with 1-D count background templates interpreted per pixel.

    Use endf_library for hand-built evaluations. Named library loads carry their own source.
    """

    def __init__(self, values, *, times_us=None, bin_edges_us=None, energies_ev=None,
                 energy_edges_ev=None, t0_us=None, flight_path_m=None, sigma=None,
                 unweighted=False, open_beam=None, pixel_mask=None, detected_pixels=None, proton_charges=None,
                 exposure_ratio=None, incident_flux=None, detect_pixels=_policy["detect_pixels"], endf_library=None):
        if open_beam is not None and (sigma is not None or unweighted):
            raise _input("Supply either paired counts or transmission with its uncertainty.")
        if sigma is not None and unweighted:
            raise _input("Supply uncertainties or choose an unweighted fit.")
        if energy_edges_ev is not None:
            if any(x is not None for x in (times_us, bin_edges_us, energies_ev)):
                raise _input("Supply a single measured axis.")
            axis = dict(values=energy_edges_ev, unit="EnergyEv", kind="BinEdges")
        elif bin_edges_us is not None:
            axis = dict(values=bin_edges_us, unit="TofMicroseconds", kind="BinEdges")
        elif times_us is not None and energies_ev is None:
            axis = dict(values=times_us, unit="TofMicroseconds", kind="BinCenters")
        elif energies_ev is not None and times_us is None:
            axis = dict(values=energies_ev, unit="EnergyEv", kind="BinCenters")
        else:
            raise _input("Supply a measured detector axis.")
        axis["values"] = np.asarray(axis["values"], dtype=float)
        geometry = dict(time_zero_us=t0_us, flight_path_m=flight_path_m)
        cube = _cube(values)
        open_cube = None if open_beam is None else _cube(open_beam)
        errors = None if sigma is None else _cube(sigma)
        flux = None if incident_flux is None else [tuple(pair) for pair in incident_flux]
        if isinstance(proton_charges, (str, bytes)):
            raise _input("Supply sample and open-beam proton charges as a pair of numbers.")
        if proton_charges is not None:
            proton_charges = tuple(float(charge) for charge in proton_charges)
        self.__dict__["_data"] = _native._Dataset(
            _json(axis), _json(geometry), cube, open_cube, errors, unweighted,
            None if pixel_mask is None else np.asarray(pixel_mask, dtype=bool),
            None if detected_pixels is None else np.asarray(detected_pixels, dtype=bool),
            proton_charges, exposure_ratio, flux, times_us, energies_ev, detect_pixels and open_beam is not None and np.ndim(values) == 3,
            _float_chunks, endf_library)
        super().__init__(axis=_DatasetFields(**axis), geometry=_DatasetFields(**geometry), values=cube, open_beam=open_cube,
                         endf_library=self._data.endf_library,
                         sigma=errors, unweighted=unweighted, pixel_mask=self._data.mask(),
                         detected_count=self._data.detected_count, exposure_source=self._data.exposure_source,
                         proton_charges=proton_charges, exposure_ratio=exposure_ratio, incident_flux=flux)

    @classmethod
    def counts(cls, sample, open_beam, bin_edges_us, **kwargs):
        return cls(sample, open_beam=open_beam, bin_edges_us=bin_edges_us, **kwargs)

    @classmethod
    def transmission(cls, values, sigma=None, **kwargs):
        return cls(values, sigma=sigma, **kwargs)

    @property
    def energies_ev(self):
        return _readonly(np.asarray(self._data.energies()))


class DetectorBackground(_Record):
    """Regional count templates and diagnostics from the empty-area fit."""


def detector_background(sample, open_beam, edges_us, exposure_ratio, empty_mask, region, *,
                        pixel_pitch_mm, depth_mm, energy_exponent, margin, flight_path_m, t0_us):
    """Fit the detector return and build per-pixel open and sample count templates.

    Pairs share edges. Supply empty masks, regions and exposure ratios
    individually or once for all pairs. Scale pixel pitch by block width
    for block sums.
    """
    series = len(sample) == 0 or np.ndim(sample[0]) == 3
    if not series:
        sample, open_beam = [sample], [open_beam]

    def masks(values):
        mask = np.asarray(values)
        if mask.dtype != bool or np.ma.isMaskedArray(values) or any(np.ma.isMaskedArray(m) for m in values):
            raise _input("Supply unmasked boolean arrays for the empty area and region.")
        if mask.ndim == 2:
            return [mask] * len(sample)
        if mask.ndim != 3 or len(mask) != len(sample):
            raise _input("Supply one mask or one per sample and open pair.")
        return mask

    regions = list(zip(masks(empty_mask), masks(region)))
    ratios = [exposure_ratio] * len(sample) if np.ndim(exposure_ratio) == 0 else exposure_ratio
    if len(sample) != len(open_beam) or len(sample) != len(ratios):
        raise _input("Supply matching samples, open beams and exposure ratios.")
    data = [Dataset.counts(s, o, edges_us, exposure_ratio=c, flight_path_m=flight_path_m,
                           t0_us=t0_us, detect_pixels=False)._data
            for s, o, c in zip(sample, open_beam, ratios)]
    result = _native._detector_background(data, regions, pixel_pitch_mm,
                                          depth_mm, energy_exponent, margin)
    if not series:
        for name in ("background_shapes", "level"):
            result[name] = result[name][0]
    return DetectorBackground(**result)


def _isotopes(items):
    for item in items:
        data = item[0] if isinstance(item, tuple) else item
        if isinstance(data, _native.IsotopeGroup):
            yield from data.resonance_data
        else:
            yield data


class FitSettings(_Record):
    """Editable fit settings with the project record field names.

    Use Param objects for geometry and pulse parameters. For a tabulated kernel,
    set instrument to measured_response(table). A Moderator record takes six
    Param entries in its shape.
    Calibration requires at least one free geometry or pulse parameter.
    """

    def __init__(self, path, **fields):
        if not isinstance(path, str) or path.lower() not in ("transmission", "counts"):
            raise _input("Choose transmission or counts.")
        raw = deepcopy(_policy[path.lower()])
        unknown = fields.keys() - raw.keys() - {"reference"}
        if unknown:
            raise _input(f"Unknown settings: {sorted(unknown)}")
        super().__init__(**(raw | fields))

    @classmethod
    def from_dict(cls, record):
        return cls(**record)

    def as_dict(self):
        record = super().as_dict()
        instrument = record.get("instrument") or {}
        if "Gaussian" in instrument:
            widths = instrument["Gaussian"] or []
            if len(widths) != 3 or None in widths:
                raise _input(_policy["gaussian_input"])
        if "Moderator" in instrument:
            shape = (instrument["Moderator"] or {}).get("shape") or []
            if len(shape) != 6 or None in shape:
                raise _input(_policy["moderator_input"])
        return record


class _Defaults:
    moderator_grid = _policy["moderator_grid"]
    temperature_k = _wrap(_policy["free_temperature"]).start
    density = _wrap(_policy["density"]).start
    energy_min, energy_max = _policy["range"]
    points = _policy["points"]
    threshold = _policy["threshold"]
    incident = _policy["incident"]
    reference_ev = _policy["reference_ev"]

    @staticmethod
    def markdown():
        return _policy["markdown"]

    @staticmethod
    def fit(dataset=None, isotopes=(), path=None):
        if path is None:
            path = "counts" if dataset is not None and dataset.open_beam is not None else "transmission"
        settings = FitSettings(path)
        for item in isotopes:
            density = _wrap(_policy["density"])
            if isinstance(item, tuple):
                item, density.start = item
            if isinstance(item, _native.IsotopeGroup):
                name = item.name
                members = [(z, a, weight) for (z, a), weight in item.members]
            else:
                name = f"{_native.element_symbol(item.z)}-{item.a}"
                members = [(item.z, item.a, 1.)]
            group = _Record(name=name, members=members, density=density)
            if isinstance(item, _native.IsotopeGroup) and item.subset_info is not None:
                group.subset = _wrap(item.subset_info)
            settings.spectrum.groups.append(group)
        return settings

    def calibration(self, dataset, isotopes=(), path=None):
        isotopes = list(isotopes)
        settings = self.fit(dataset, isotopes, path)
        settings.reference = _Record(temperature_k=None, densities=[
            item[1] if isinstance(item, tuple) else None for item in isotopes])
        return FitSettings.from_dict(_native._calibration_defaults(
            _json(settings), _json(dataset.geometry)))


defaults = _Defaults()


class SpectrumData(_Record):
    def __init__(self, **fields):
        super().__init__(**fields)
        self.axis.values = np.asarray(self.axis.values)
        self.values = np.asarray(self.values, dtype=float)
        self.uncertainty = np.asarray(self.uncertainty, dtype=float)
        self.missing = np.asarray(self.missing, dtype=bool)
        if self.counts is not None:
            self.counts = np.asarray(self.counts)


class _Result(_Record):
    @property
    def detected_count(self):
        return self.provenance.detected_count

    @property
    def exposure_source(self):
        exposure = self.provenance.exposure
        if exposure is None:
            return None
        if exposure == "Equal":
            return "equal"
        return "explicit" if hasattr(exposure, "Override") else "charges"


class FitReport(_Result):
    @property
    def count_errors(self):
        """Poisson SE and two-bin sensitivity to dependence, in estimate order.

        A smaller second error does not mean a more precise value. Neither
        error calibrates intervals under dependence or weak identification.
        """
        sensitivity = getattr(self.counts, "sensitivity", None)
        if sensitivity is None:
            return None
        units = dict(_policy["moderator_units"])
        units.update({"temperature": "K", "background coefficient 2": "√eV",
                      "background coefficient 3": "1/√eV", "background coefficient 5": "√eV"})
        return [dict(name=e.name, value=e.value,
                     unit="atoms/barn" if e.name.startswith("density of ") else units.get(e.name, "1"),
                     poisson_se=e.standard_error, robust_se=t.robust_se,
                     effective_bins=t.effective_bins, reason=t.reason)
                for e, t in zip(self.estimates, sensitivity.targets, strict=True)]

    @property
    def termination_code(self):
        """Short termination label used by spectrum exports."""
        return _policy["termination"][self.termination]

    def __init__(self, **fields):
        saved = fields.pop("fitted_calibration", None)
        self.fitted_calibration = Calibration.from_dict(saved) if saved else None
        self.statistic_kind, value = next(iter(fields.pop("statistic").items()))
        super().__init__(**fields, statistic=value)
        self.predicted = np.asarray(self.predicted, dtype=float)
        self.covariance = np.asarray(self.covariance, dtype=float) if self.covariance else None
        self.residuals.values = np.asarray(self.residuals.values, dtype=float)
        self.provenance.axis.values = np.asarray(self.provenance.axis.values)
        if self.counts is not None:
            for name, values in vars(self.counts).items():
                if isinstance(values, list):
                    setattr(self.counts, name, np.asarray(values, dtype=np.uint64 if name in ("open", "sample") else float))


class MapReport(_Result):
    """Parameter planes retain detector coordinates for pixel replay."""

    def __init__(self, **fields):
        self.estimates = {k: _wrap(v) for k, v in fields.pop("estimates").items()}
        regional = fields.pop("region_fit")
        self.region_fit = FitReport(**regional) if regional else None
        super().__init__(**fields)
        self.provenance.axis.values = np.asarray(self.provenance.axis.values)
        self.domain_excluded = np.asarray(self.domain_excluded, dtype=bool)

    @property
    def fitted(self):
        return self.status == _policy["fitted"]

    @property
    def converged(self):
        """Fitted pixels that reached convergence before round-off."""
        return self.fitted & (self.termination != _policy["roundoff_code"])

    @property
    def failed(self):
        return (self.status > _policy["fitted"]) & (self.status < _policy["unvisited"])

    def pixel(self, row, column, dataset=None):
        """Replay a pixel without covariance and include observations only when given the dataset."""
        return FitReport(**self._replay.pixel(row, column, dataset._data if dataset is not None else None))


class CalibrationReport(_Record):
    def __init__(self, **fields):
        fields.setdefault("reference_densities", [])
        self.calibration = Calibration.from_dict(fields.pop("calibration"))
        self.statistic_kind, self.statistic = next(iter(fields.pop("statistic").items()))
        super().__init__(**fields)
        self.standard_errors = np.asarray(self.standard_errors, dtype=float)


def _restore_prediction(values, provenance):
    result = values.view(_Prediction)
    result.provenance = provenance
    return result


def _values(value):
    if isinstance(value, _Prediction):
        return np.asarray(value)
    if type(value) in (list, tuple):
        return type(value)(_values(item) for item in value)
    return value


class _Flat:
    def __init__(self, array):
        self.base = array
        self._iter = np.ndarray.flat.__get__(array)

    def __getattr__(self, key):
        return getattr(self._iter, key)

    def __len__(self):
        return len(self._iter)

    def __iter__(self):
        return self

    def __next__(self):
        return next(self._iter)

    def __getitem__(self, key):
        return self._iter[key]

    def __setitem__(self, key, value):
        self._iter[key] = value
        self.base._record[0] = None


def _mutating(method):
    def write(self, *args, **kwargs):
        result = method(self, *args, **kwargs)
        self._record[0] = None
        return result
    return write


class _Prediction(np.ndarray):
    fill = _mutating(np.ndarray.fill)
    sort = _mutating(np.ndarray.sort)
    partition = _mutating(np.ndarray.partition)
    put = _mutating(np.ndarray.put)
    setfield = _mutating(np.ndarray.setfield)
    resize = _mutating(np.ndarray.resize)
    flat = property(_Flat, _mutating(np.ndarray.flat.__set__))

    def byteswap(self, inplace=False):
        if not inplace:
            return np.asarray(self).byteswap()
        super().byteswap(True)
        self._record[0] = None
        return self

    def view(self, *args, **kwargs):
        result = super().view(*args, **kwargs)
        return result if result.dtype == self.dtype else np.asarray(result)

    def argsort(self, *args, **kwargs):
        return np.asarray(self).argsort(*args, **kwargs)

    def argpartition(self, *args, **kwargs):
        return np.asarray(self).argpartition(*args, **kwargs)

    def argmax(self, *args, **kwargs):
        return np.argmax(self, *args, **kwargs)

    def argmin(self, *args, **kwargs):
        return np.argmin(self, *args, **kwargs)

    def __array_finalize__(self, source):
        if isinstance(source, _Prediction) and np.shares_memory(np.asarray(self), np.asarray(source)):
            self._record = source._record
            self._complete = source._complete and self.size == source.size
        else:
            self.provenance = getattr(source, "provenance", None) if self.size == getattr(source, "size", None) else None

    @property
    def provenance(self):
        return self._record[0] if self._complete else None

    @provenance.setter
    def provenance(self, value):
        self._record = [value]
        self._complete = True

    def __reduce_ex__(self, protocol):
        return _restore_prediction, (np.asarray(self), self.provenance)

    def __setitem__(self, key, value):
        super().__setitem__(key, value)
        self._record[0] = None

    def dot(self, b, out=None):
        return np.dot(self, b, out=out)

    def choose(self, choices, out=None, mode="raise"):
        return np.choose(self, choices, out=out, mode=mode)

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        outputs = kwargs.get("out", ())
        result = getattr(ufunc, method)(*_values(inputs), **{k: _values(v) for k, v in kwargs.items()})
        for target in inputs[:1] if method == "at" else outputs:
            if isinstance(target, _Prediction):
                target._record[0] = None
        if not outputs:
            return result
        if len(outputs) == 1:
            return result if outputs[0] is None else outputs[0]
        return tuple(r if o is None else o for o, r in zip(outputs, result))

    def __array_function__(self, func, types, args, kwargs):
        if func is np.copy:
            kwargs.setdefault("subok", True)
        if func in (np.copy, np.reshape, np.transpose, np.swapaxes, np.ravel,
                    np.moveaxis, np.expand_dims, np.squeeze, np.flip, np.split,
                    np.array_split, np.atleast_1d, np.atleast_2d, np.atleast_3d):
            return super().__array_function__(func, types, args, kwargs)
        result = func(*_values(args), **{k: _values(v) for k, v in kwargs.items()})
        target = kwargs.get("out")
        if func in (np.copyto, np.put, np.putmask, np.place, np.fill_diagonal, np.put_along_axis):
            target = args[0] if args else kwargs.get("dst", kwargs.get("a", kwargs.get("arr")))
        if isinstance(target, _Prediction):
            target._record[0] = None
        return result


class PredictionReport(_Record):
    pass


class DetectabilityReport(_Record):
    def __init__(self, **fields):
        super().__init__(**fields)
        self.energies = np.asarray(self.energies)
        self.delta_t_spectrum = np.asarray(self.delta_t_spectrum)


def count_correlations(dataset, selection, excluded=None):
    """Compare neighbouring pixels and time bins in a uniform patch of raw counts."""
    flags = [] if excluded is None else np.asarray(excluded, dtype=bool).tolist()
    pixels, sample, open_beam = dataset._data.count_correlations(_json(selection), flags)

    def arm(data):
        return {axis: [dict(pairs=n, correlation=x, expected=e, reason=reason)
                       for n, x, e, reason in points] for axis, points in data.items()}

    return _Record(pixels=pixels, sample=arm(sample), open_beam=arm(open_beam))


def spectrum(dataset, selection):
    return SpectrumData(**dataset._data.spectrum(_json(selection)), detected_count=dataset.detected_count,
                        exposure_source=dataset.exposure_source)


def _flight_path(sources, files=None, *, correct=False, warnings=None):
    explicit = {k: float(v) for k, v in sources.items() if v is not None}
    paths = explicit | (files or {})
    if not paths:
        return None
    def agree(values):
        if not all(np.isfinite(v) for v in values):
            return False
        lo, hi = min(values), max(values)
        return lo == hi or hi - lo < 1e-6 * max(abs(lo), abs(hi))

    length = next(iter(paths.values()))
    if not agree(paths.values()):
        details = ", ".join(f"{k} = {float(v)} m" for k, v in paths.items())
        if not correct or not agree(explicit.values()):
            raise _input(f"Conflicting flight paths (flight_path_m): {details}. Use one nominal length.")
        if warnings is not None:
            warnings.append(f"Overriding the file flight path: {details}. Using {length} m.")
    return length


def _settings(dataset, isotopes, settings, calibration):
    fields = _plain(settings)
    pulse = fields.get("instrument")
    if isinstance(pulse, dict):
        for params in (pulse.get("Measured") or pulse).values():
            if isinstance(params, dict) and "flight_path_m" in params:
                length = params.pop("flight_path_m")
                if calibration is None:
                    _flight_path({"dataset": dataset._data.flight_path_m, "resolution": length})
    for item in isotopes:
        group = item[0] if isinstance(item, tuple) else item
        if isinstance(group, _native.IsotopeGroup) and group.subset_info is not None:
            if not any(g.get("subset") == group.subset_info and g["name"] == group.name
                       for g in fields["spectrum"]["groups"]):
                raise _input(f"Use the subset mode and isotopes of {group.name} in the fit settings.")
    return fields


def _run(mode, dataset, selection, isotopes, settings, calibration, progress, prediction=None, excluded=None):
    if isinstance(calibration, dict):
        calibration = Calibration.from_dict(calibration)
    isotopes = list(isotopes)
    if settings is None:
        create = defaults.calibration if mode == "calibrate" else defaults.fit
        settings = create(dataset, isotopes)
    fields = _settings(dataset, isotopes, settings, calibration)
    return dataset._data.run(mode, _json(selection), list(_isotopes(isotopes)), _json(fields), calibration, progress,
                             excluded, prediction)


def fit(dataset, selection, isotopes, settings=None, calibration=None, progress=None):
    return FitReport(**_run("fit", dataset, selection, isotopes, settings, calibration, progress))


def map(dataset, mask, isotopes, settings=None, calibration=None, progress=None, *, excluded=None):
    """For transmission fits, True in excluded skips that (bin, row, column) observation."""
    if excluded is not None:
        message = f"Supply a (bin, row, column) exclusion mask with shape {dataset.values.shape}."
        try:
            excluded = np.asarray(excluded, dtype=bool)
        except (TypeError, ValueError) as exc:
            raise _input(message) from exc
        if excluded.shape != dataset.values.shape:
            raise _input(message)
    if not isinstance(mask, Selection):
        mask = Selection.map(mask)
    return MapReport(**_run("map", dataset, mask, isotopes, settings, calibration, progress, excluded=excluded))


def calibrate(dataset, selection, reference, settings=None, progress=None, *, calibration=None):
    """Start from the dataset's time origin and flight path, holding any supplied calibration's
    pulse kernel constant and using its energy scale for bin selection.
    """
    mode = "calibrate"
    densities = getattr(getattr(settings, "reference", None), "densities", ())
    if any(isinstance(d, Param) for d in densities):
        if calibration is not None or settings.path != "Counts":
            raise _input("Use density parameters with paired counts and an explicit instrument.")
        if len(settings.spectrum.groups) != len(densities) or None in densities:
            raise _input("Supply one reference density per isotope or group.")
        settings = deepcopy(settings)
        settings.reference.densities = []
        for group, d in zip(settings.spectrum.groups, densities, strict=True):
            group.density = d if isinstance(d, Param) else Param.fixed(d)
            settings.reference.densities.append(group.density.start)
            if group.density.vary:
                mode = "foil"
    return CalibrationReport(**_run(mode, dataset, selection, reference, settings, calibration, progress),
                             detected_count=dataset.detected_count, exposure_source=dataset.exposure_source)


def measured_response(resolution):
    """Use a tabulated or moderator response without varying its shape."""
    saved = _native._resolution(resolution)
    next(iter(saved.values()))["flight_path_m"] = resolution.flight_path_m
    return {"Measured": saved}


def predict_bins(dataset, isotopes, settings=None, expected_open=None, *, level=0, calibration=None):
    """Predict binned transmission or paired open and sample counts in acquisition order.

    Supply expected open counts before background for counts predictions. Grid levels range from
    zero to three for counts and zero to five for transmission. Excluded bins are NaN in every prediction row.
    """
    if settings is None:
        isotopes = list(isotopes)
        settings = defaults.fit(dataset, isotopes)
    counts = (settings.get("path") if isinstance(settings, dict) else settings.path) == "Counts"
    if counts and expected_open is None:
        raise _input("Supply expected open counts before background.")
    prediction = ([] if expected_open is None else expected_open, level)
    values, provenance = _run("predict", dataset, Selection.pixel(0, 0), isotopes,
                              settings, calibration, None, prediction)
    result = _restore_prediction(np.asarray(values), provenance)
    return result.reshape(2, -1) if counts else result


def predict(energies, isotopes=None, **kwargs):
    groups = []
    if kwargs.get("groups") is not None:
        kwargs["groups"] = list(kwargs["groups"])
        for group, density in kwargs["groups"]:
            groups.append(dict(name=group.name, members=[(z,a,f) for (z,a),f in group.members],
                               density=density, subset=group.subset_info))
    values = _native.forward_model(np.asarray(energies, dtype=float), isotopes, **kwargs)
    return PredictionReport(predicted=values, provenance=dict(values.provenance, groups=groups))


def detectability(matrix, traces, energies, *, temperature_k=defaults.temperature_k,
                  i0=defaults.incident, snr_threshold=defaults.threshold, resolution=None):
    return [(name, DetectabilityReport(**report)) for name, report in _native._detectability(
        matrix, traces, energies, temperature_k, i0, snr_threshold, resolution)]


def compare_libraries(fit):
    """Compare total and capture cross sections from locally cached evaluations.

    Supply a fit or pixel replayed with its dataset. The result lists missing files and errors,
    then the largest pairwise differences at cold peaks, cold wings and retained
    detector centres at the fitted effective temperature. No files are downloaded.
    """
    report = getattr(fit, "_report", fit)
    if not isinstance(report, FitReport):
        raise _input("Supply a fit report or a fitted pixel.")
    values = {e.name: e.value for e in report.estimates}
    if "temperature" not in values or not report.residuals.values.size:
        raise _input("Supply a fit with observations and temperature. Replay a pixel with its dataset.")
    cal = report.fitted_calibration
    return _native._compare_libraries(
        _json(report.provenance), np.isfinite(report.residuals.values).tolist(), values["temperature"],
        cal.t0_us if cal else values.get("time origin"),
        cal.flight_path_m if cal else values.get("flight path"))


def sample_temperature(effective_k, debye_k, lines):
    """Estimate a sample temperature from a free-gas effective temperature in kelvin.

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
    _Record
        Read the caution and weak_binding_ratios in input order alongside the estimate.
    """
    return _wrap(_native._sample_temperature(effective_k, debye_k, [tuple(line) for line in lines]))


def energy_grid(low, high, n, spacing="linear"):
    return np.asarray(_native._energy_grid(low, high, n, spacing))
