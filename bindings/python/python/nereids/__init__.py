"""Neutron resonance imaging and isotope density fitting."""
from . import nereids as _native
from .nereids import *
from .io import load_tiff_stack, load_tiff_folder
from . import analysis
from .solver_errors import CountsPreOriginLimitError, TransmissionPreOriginLimitError, FitDidNotConverge, CountsDidNotConverge, TransmissionDidNotConverge
from .counts import predict_counts, CountsFit, CountsMap, calibrate_counts, fit_counts, fit_open_beam_shape, map_counts
from .transmission import predict_binned_transmission, TransmissionFit, TransmissionMap, calibrate_transmission, fit_transmission, map_transmission

CountsFitError = AnalysisError

__all__ = sorted([name for name in vars(_native) if not name.startswith("_")] + [
    "CountsPreOriginLimitError", "TransmissionPreOriginLimitError",
    "predict_counts", "predict_binned_transmission", "FitDidNotConverge", "CountsDidNotConverge", "TransmissionDidNotConverge",
    "CountsFit", "TransmissionFit", "CountsFitError", "CountsMap", "TransmissionMap", "calibrate_counts", "calibrate_transmission",
    "load_tiff_stack", "load_tiff_folder", "fit_counts", "fit_open_beam_shape", "fit_transmission", "map_counts", "map_transmission",
])
