"""Neutron resonance imaging and isotope density fitting."""
from . import nereids as _native
from .nereids import *
from .io import load_tiff_stack, load_tiff_folder
from . import analysis
from .solver_errors import CountsPreOriginLimitError, TransmissionPreOriginLimitError, FitDidNotConverge, CountsDidNotConverge, TransmissionDidNotConverge

from .counts import CountsFit, CountsMap
from .transmission import TransmissionFit, TransmissionMap

CountsFitError = AnalysisError

__all__ = sorted([name for name in vars(_native) if not name.startswith("_")] + [
    "CountsPreOriginLimitError", "TransmissionPreOriginLimitError",
    "FitDidNotConverge", "CountsDidNotConverge", "TransmissionDidNotConverge",
    "CountsFit", "CountsMap", "TransmissionFit", "TransmissionMap", "CountsFitError", "load_tiff_stack", "load_tiff_folder",
])


_JACOBIAN = "analysis.predict_bins for predictions. The analytic Jacobian is no longer exposed"
_REPLACEMENTS = {
    "InputData": "analysis.Dataset",
    "from_transmission": "analysis.Dataset.transmission",
    "from_counts": "analysis.Dataset.counts",
    "from_counts_with_nuisance": "analysis.Dataset.counts with open-beam counts and settings.background_shapes",
    "fit_spectrum_typed": "analysis.fit",
    "fit_counts_spectrum_typed": "analysis.fit",
    "FitResult": "analysis.FitReport",
    "spatial_map_typed": "analysis.map",
    "SpatialResult": "analysis.MapReport",
    "calibrate_energy": "analysis.calibrate",
    "calibrate_resolution": "analysis.calibrate",
    "CalibrationResult": "analysis.CalibrationReport",
    "ResolutionCalibration": "analysis.CalibrationReport",
    "precompute_cross_sections": "doppler_broaden for each isotope",
    "compute_model_jacobian": _JACOBIAN,
    "ModelJacobianResult": _JACOBIAN,
}


def __getattr__(name):
    if name in _REPLACEMENTS:
        raise AttributeError(f"nereids.{name} was removed. Use nereids.{_REPLACEMENTS[name]}. "
                             "See https://ornlneutronimaging.github.io/NEREIDS/python-api.html")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
