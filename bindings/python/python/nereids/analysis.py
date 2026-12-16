"""Analysis of detector spectra and maps in acquisition order.

Fitted temperatures and their uncertainties refer to the free-gas effective temperature in kelvin.
"""

import inspect
import json
import operator
import warnings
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
            return Param.free(**({"bound_source": "Unknown"} | v["Free"]))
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

    bound_source = "User"

    @classmethod
    def fixed(cls, value):
        return cls(start=float(value), vary=False, lower=None, upper=None)

    @classmethod
    def free(cls, start, lower=None, upper=None, *, bound_source="User"):
        return cls(start=float(start), vary=True, lower=lower, upper=upper, bound_source=bound_source)

    def __setattr__(self, name, value):
        if name in ("lower", "upper") and self.vary:
            self.bound_source = "User"
        super().__setattr__(name, value)

    def as_dict(self):
        if not self.vary:
            return {"Fixed": self.start}
        return {"Free": dict(start=self.start, lower=self.lower, upper=self.upper, bound_source=self.bound_source)}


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


class Dataset(_Record):
    """A detector measurement with 1-D count background templates interpreted per pixel.

    Use endf_library for hand-built evaluations. Named library loads carry their own source.
    """

    def __init__(self, values, *, times_us=None, bin_edges_us=None, energies_ev=None,
                 energy_edges_ev=None, t0_us=None, flight_path_m=None, sigma=None,
                 unweighted=False, open_beam=None, pixel_mask=None, detected_pixels=None, proton_charges=None,
                 exposure_ratio=None, incident_flux=None, detect_pixels=None, endf_library=None):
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
        eligible = open_beam is not None and np.ndim(values) == 3
        if detect_pixels is None:
            detect_pixels = eligible and _policy["detect_pixels"]
        elif not isinstance(detect_pixels, (bool, np.bool_)):
            raise _input("detect_pixels must be a Boolean.")
        elif detect_pixels and not eligible:
            raise _input("Pixel detection requires sample and open-beam counts in detector cubes.")
        self._detect_pixels = detect_pixels
        cube = _cube(values)
        open_cube = None if open_beam is None else _cube(open_beam)
        errors = None if sigma is None else _cube(sigma)
        flux = None if incident_flux is None else [tuple(pair) for pair in incident_flux]
        self._data = _native._Dataset(
            _json(axis), _json(geometry), cube, open_cube, errors, unweighted,
            None if pixel_mask is None else np.asarray(pixel_mask, dtype=bool),
            None if detected_pixels is None else np.asarray(detected_pixels, dtype=bool),
            proton_charges, exposure_ratio, flux, times_us, energies_ev, detect_pixels,
            _float_chunks, endf_library)
        super().__init__(axis=axis, geometry=geometry, values=cube, open_beam=open_cube,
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
        return np.asarray(self._data.energies())


def _isotopes(items):
    for item in items:
        data = item[0] if isinstance(item, tuple) else item
        if isinstance(data, _native.IsotopeGroup):
            yield from data.resonance_data
        else:
            yield data


class FitSettings(_Record):
    """Editable fit settings with the project record field names.

    Calibration fits scalar geometry and widths unless triples hold companion scalars.
    Gaussian timing fits require a positive start. Tables start as measured.
    Resolution objects stay constant. At least one geometry or pulse parameter must vary.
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
    def error_summary(self):
        """Return paired standard errors, their status and the fitted-face assumptions."""
        source = getattr(self.counts, "sensitivity", None)
        counts = self.statistic_kind == "Deviance"
        nominal = "Poisson-model SE" if counts else (
            "Residual-scaled SE" if self.errors_scaled_by_residual_variance else "Supplied-error SE")
        transfer = getattr(self.provenance, "calibration_transfer", None)
        calibration = {item.name: item.standard_error for item in getattr(transfer, "errors", ())}
        withheld = {effect.target for effect in getattr(self.pixel_checks, "bound_effects", ())}
        rows = []
        for i, e in enumerate(self.estimates):
            target = source.targets[i] if source and i < len(source.targets) else None
            reason = {"Lower": "At lower limit.", "Upper": "At upper limit.",
                      "Fixed": "Fixed parameter."}.get(e.bound, "No identifiable variance.")
            missing = "No stored count scores." if counts else "Count sensitivity unavailable. No count scores."
            if self.pixel_checks is not None:
                missing = "Regional sensitivity does not apply to map pixels."
            if i in withheld:
                reason = "Withheld by the pixel limit check."
            rows.append(dict(name=e.name, bound=e.bound, nominal_method=nominal,
                             calibration_se=calibration.get(e.name),
                             robust_method="Robust SE (sensitivity)" if target else None,
                             nominal_se=e.standard_error,
                             nominal_reason=reason if e.standard_error is None else None,
                             robust_se=target.robust_se if target else None,
                             robust_reason=target.reason if target else missing,
                             effective_bins=target.effective_bins if target else None,
                             score_imbalance=target.imbalance if target else None))
        cautions = list(getattr(source, "cautions", []))
        if calibration:
            cautions.append("For a counts reference, calibration errors assume independent reference counts.")
        cautions.extend(note for note in (self.region_warning, self.low_count_warning, self.weight_warning)
                        if note)
        if self.pixel_checks is not None:
            cautions.extend(self.error_notes)
        return dict(estimates=rows, cautions=list(dict.fromkeys(cautions)), active=self.bound_parameters,
                    calibration_status=getattr(transfer, "status", None),
                    sensitivity=source.as_dict() if source else None)

    def __init__(self, **fields):
        fields.setdefault("pixel_checks", None)
        fields.setdefault("error_notes", [])
        for key in ("region_warning", "weight_warning", "low_count_warning"):
            fields.setdefault(key, None)
        arms = fields.get("counts")
        if arms and arms.get("sensitivity") is not None:
            try:
                checked = _native._checked_scores(_json(arms["sensitivity"]), _json(fields["estimates"]),
                                                   fields.get("covariance_names", []), len(fields["predicted"]))
            except (ValueError, TypeError, OverflowError, AnalysisError):
                checked = None
            if checked is None:
                warnings.warn("Inconsistent count sensitivity omitted from the saved fit.", stacklevel=2)
            fields["counts"] = dict(arms, sensitivity=checked)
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
    def failed(self):
        return (self.status > _policy["fitted"]) & (self.status < _policy["unvisited"])

    def pixel(self, row, column, dataset=None):
        """Replay a pixel with any saved conditional covariance and include observations only with a dataset."""
        return FitReport(**self._replay.pixel(row, column, dataset._data if dataset is not None else None))


class CalibrationReport(_Record):
    def __init__(self, **fields):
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


def _comparison(compare):
    def apply(self, other):
        return compare(self._iter, other._iter if isinstance(other, _Flat) else other)
    return apply


class _Flat:
    __eq__ = _comparison(operator.eq)
    __ne__ = _comparison(operator.ne)
    __lt__ = _comparison(operator.lt)
    __le__ = _comparison(operator.le)
    __gt__ = _comparison(operator.gt)
    __ge__ = _comparison(operator.ge)

    def __init__(self, array):
        self.base = array
        self._iter = np.asarray(array).flat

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

    @property
    def imag(self):
        return np.asarray(self).imag

    def astype(self, *args, **kwargs):
        return np.asarray(self).astype(*args, **kwargs)

    def getfield(self, *args, **kwargs):
        return np.asarray(self).getfield(*args, **kwargs)

    def repeat(self, *args, **kwargs):
        return np.asarray(self).repeat(*args, **kwargs)

    def __getitem__(self, key):
        result = super().__getitem__(key)
        if isinstance(result, _Prediction) and not np.shares_memory(np.asarray(result), np.asarray(self)):
            return np.asarray(result)
        return result

    def compress(self, condition, axis=None, out=None):
        return np.compress(condition, self, axis=axis, out=out)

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
            self.provenance = None

    def copy(self, order="C"):
        return _restore_prediction(np.asarray(self).copy(order), self.provenance)

    def __copy__(self):
        return self.copy("K")

    def __deepcopy__(self, memo):
        return _restore_prediction(np.asarray(self).copy("K"), deepcopy(self.provenance, memo))

    def take(self, indices, axis=None, out=None, mode="raise"):
        return np.take(self, indices, axis=axis, out=out, mode=mode)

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
        for target in inputs[:1] if method == "at" else outputs:
            if isinstance(target, _Prediction):
                target._record[0] = None
        result = getattr(ufunc, method)(*_values(inputs), **{k: _values(v) for k, v in kwargs.items()})
        if not outputs:
            return result
        if len(outputs) == 1:
            return result if outputs[0] is None else outputs[0]
        return tuple(r if o is None else o for o, r in zip(outputs, result))

    def __array_function__(self, func, types, args, kwargs):
        if func is np.copy:
            if kwargs.get("subok", True):
                return (args[0] if args else kwargs["a"]).copy(args[1] if len(args) > 1 else kwargs.get("order", "K"))
        if func in (np.copy, np.reshape, np.transpose, np.swapaxes, np.ravel,
                    np.moveaxis, np.expand_dims, np.squeeze, np.flip, np.split,
                    np.array_split, np.atleast_1d, np.atleast_2d, np.atleast_3d):
            return super().__array_function__(func, types, args, kwargs)
        target = kwargs.get("out")
        if func is np.nan_to_num:
            copy = args[1] if len(args) > 1 else kwargs.get("copy", True)
            if not copy:
                target = args[0] if args else kwargs["x"]
        if func in (np.copyto, np.put, np.putmask, np.place, np.fill_diagonal, np.put_along_axis):
            target = args[0] if args else kwargs.get("dst", kwargs.get("a", kwargs.get("arr")))
        values = _values(args)
        possible = [(x, y) for x, y in zip(args[1:], values[1:]) if isinstance(x, _Prediction)]
        if target is None and possible:
            try:
                target = inspect.signature(func).bind(*args, **kwargs).arguments.get("out")
            except (TypeError, ValueError):
                pass
        if isinstance(target, _Prediction):
            target._record[0] = None
        # Some compiled functions have no signature. NumPy returns the destination itself.
        try:
            result = func(*values, **{k: _values(v) for k, v in kwargs.items()})
        except Exception:
            if target is None:
                for original, _ in possible:
                    original._record[0] = None
            raise
        for original, raw in possible:
            if raw is result or (isinstance(result, tuple) and any(v is raw for v in result)):
                original._record[0] = None
        return result


class PredictionReport(_Record):
    pass


class DetectabilityReport(_Record):
    def __init__(self, **fields):
        super().__init__(**fields)
        self.energies = np.asarray(self.energies)
        self.delta_t_spectrum = np.asarray(self.delta_t_spectrum)


def count_correlations(dataset, selection, windows=(), mask=None):
    """Measure raw sample and open correlations on a locally uniform detector region.

    Use sorted, disjoint half-open bin windows. True mask entries exclude time bins.
    The default uses the full acquisition. The diagnostic does not alter the fit.
    """
    n = dataset.values.shape[0]
    excluded = np.zeros(n, dtype=bool) if mask is None else np.asarray(mask)
    if excluded.shape != (n,) or excluded.dtype.kind != "b":
        raise _input("Supply one Boolean exclusion per time bin.")
    return _Record(**dataset._data.count_correlations(_json(selection), [tuple(w) for w in windows], excluded.tolist()))


def spectrum(dataset, selection):
    return SpectrumData(**dataset._data.spectrum(_json(selection)), detected_count=dataset.detected_count,
                        exposure_source=dataset.exposure_source)


def _run(mode, dataset, selection, isotopes, settings, calibration, progress, prediction=None):
    if isinstance(calibration, dict):
        calibration = Calibration.from_dict(calibration)
    isotopes = list(isotopes)
    if settings is None:
        create = defaults.calibration if mode == "calibrate" else defaults.fit
        settings = create(dataset, isotopes)
    for item in isotopes:
        group = item[0] if isinstance(item, tuple) else item
        if isinstance(group, _native.IsotopeGroup) and group.subset_info is not None:
            if not any(g.get("subset") == group.subset_info and g["name"] == group.name
                       for g in _plain(settings)["spectrum"]["groups"]):
                raise _input(f"Use the subset mode and isotopes of {group.name} in the fit settings.")
    return dataset._data.run(mode, _json(selection), list(_isotopes(isotopes)), _json(settings), calibration, progress,
                             getattr(settings, "_pixel_exclusions", None), prediction)


def fit(dataset, selection, isotopes, settings=None, calibration=None, progress=None):
    report = FitReport(**_run("fit", dataset, selection, isotopes, settings, calibration, progress))
    if report.low_count_warning:
        warnings.warn(report.low_count_warning, stacklevel=2)
    return report


def map(dataset, mask, isotopes, settings=None, calibration=None, progress=None):
    if not isinstance(mask, Selection):
        mask = Selection.map(mask)
    report = MapReport(**_run("map", dataset, mask, isotopes, settings, calibration, progress))
    if report.error_summary.low_count_warning:
        warnings.warn(report.error_summary.low_count_warning, stacklevel=2)
    return report


def calibrate(dataset, selection, reference, settings=None, progress=None, *, calibration=None):
    """Start from the dataset's time origin and flight path, holding any supplied calibration's
    pulse kernel constant and using its energy scale for bin selection.
    """
    return CalibrationReport(**_run("calibrate", dataset, selection, reference, settings, calibration, progress),
                             detected_count=dataset.detected_count, exposure_source=dataset.exposure_source)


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


def residual_coincidences(fit, *, control_maxima=()):
    """List cached lines overlapping the largest residual deficit.

    Supply independent null scan maxima for the same sampling, masks, noise
    and fitted model to get a conservative upper-tail rank.
    """
    report = getattr(fit, "_report", fit)
    return _native._coincidences(_json(report.provenance), list(control_maxima))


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
