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
