import numpy as np

from .analysis import AnalysisError, _policy


def _role(name, groups):
    for i, group in enumerate(groups):
        if name == "density of " + group.name:
            return f"Density({i})"
    for prefix, role in (("normalization coefficient", "Normalization"), ("background coefficient", "Background"),
                         ("resolution parameter", "Resolution")):
        if name.startswith(prefix):
            return f"{role}({int(name.split()[-1]) - 1})"
    return {"time origin": "TimeZero", "flight path": "FlightPath"}.get(name, name.title().replace(" ", ""))


def legacy_fit(report, keep=True):
    from .counts import CountsFit
    from .transmission import TransmissionFit

    counts = report.counts
    result = CountsFit() if counts else TransmissionFit()
    result._report = report
    result.provenance = report.provenance
    groups = report.provenance.settings.spectrum.groups
    estimates = report.estimates
    result.roles = report.parameter_names or [e.name for e in estimates]
    named = {_role(e.name, groups): e for e in estimates}
    result.densities = [e.value for e in estimates[:len(groups)]]
    result.uncertainties = [e.standard_error for e in estimates[:len(groups)]]
    result.temperature_k = named["Temperature"].value
    result.temperature_uncertainty = named["Temperature"].standard_error
    result.normalization = [named[f"Normalization({i})"].value for i in range(3)]
    result.background = [named[f"Background({i})"].value for i in range(5)]
    result.covariance = None if report.covariance is None else report.covariance.tolist()
    result.exposure_source = report.exposure_source
    result.detected_count = report.detected_count
    result.refinement_level = report.grid.level
    result.max_grid_shift = report.grid.max_shift
    result.max_pre_origin_fraction = report.grid.max_pre_origin_fraction
    result.statistic = report.statistic
    result.degrees_of_freedom = report.degrees_of_freedom
    result.iterations = report.iterations
    result.reference_energy_ev = report.reference_energy_ev
    if counts:
        result.fitted_calibration = report.fitted_calibration
        result.half_deviance = counts.half_deviance
        result.flux_weighting = report.provenance.flux_weighting
        result.uniform_fallback_bins = report.grid.uniform_fallback_bins
        result.residuals = report.residuals.values.tolist() if keep else []
        result.expected_open = counts.expected_open.tolist() if keep else []
        result.expected_sample = counts.expected_sample.tolist() if keep else []
        result.fitted_background = [named[k].value if k in named else None for k in ("OpenBackground", "SampleBackground")]

    else:
        result.region_warning = report.region_warning
        result.errors_scaled_by_residual_variance = report.errors_scaled_by_residual_variance

        result.values = [e.value for e in estimates]
        result.chi_square = report.statistic
        result.predicted = report.predicted.tolist()
        result.bin_averaged = report.grid.bin_averaged
        result.t0_us = named["TimeZero"].value
        result.flight_path_m = named["FlightPath"].value
        result.undetermined = [name for e, name in zip(estimates, result.roles) if e.name in report.undetermined]
        result.dropped_infinite_sigma = report.dropped_bins
    result.stop_message = getattr(report, "stop_message", None)
    result.termination = _policy["termination"][report.termination]
    result.active_bounds = [e.bound.lower() for e in estimates]
    result.bound_parameters = report.bound_parameters
    result.errors_conditional = report.errors_conditional
    return result


class _Map:
    def __repr__(self):
        if "_report" not in vars(self):
            return f"{type(self).__name__}(shape={self.fits.shape}, complete={self.complete})"
        return (f"{type(self).__name__}(shape={self._report.status.shape}, "
                f"status_counts={self._report.status_counts.as_dict()})")

    def _masked(self, plane):
        return np.where(self._report.fitted, plane, np.nan)

    @classmethod
    def _from_report(cls, report, keep):
        obj = cls.__new__(cls)
        obj._report, obj._keep = report, keep
        obj.provenance = report.provenance
        obj.complete = report.complete
        obj.threads_used = report.threads_used
        obj.exposure_source = report.exposure_source
        obj.detected_count = report.detected_count
        obj._groups = report.provenance.settings.spectrum.groups
        obj._planes = {_role(k, obj._groups): v for k, v in report.estimates.items()}
        return obj

    def _plane(self, key, field="value"):
        if key not in self._planes:
            return np.full(self._report.status.shape, np.nan)
        return getattr(self._planes[key], field)

    def _stack(self, role, size, field="value"):
        if not size:
            return np.empty((0, *self.converged_map.shape))
        return np.stack([self._plane(f"{role}({i})", field) for i in range(size)])

    def __getattr__(self, name):
        if name not in ("fits", "errors") or "_report" not in vars(self):
            raise AttributeError(name)
        status = self._report.status
        values = np.full(status.shape, None, dtype=object)
        if name == "fits":
            for p in zip(*np.nonzero(self._report.fitted)):
                values[p] = legacy_fit(self._report.pixel(*p, dataset=vars(self).get("_dataset")), self._keep)
        else:
            for p in zip(*np.nonzero(self._report.failed)):
                try:
                    self._report.pixel(*p)
                except AnalysisError as exc:
                    values[p] = str(exc)
        setattr(self, name, values)
        return values
