from .nereids import AnalysisError


class FitDidNotConverge(AnalysisError):
    __slots__ = (
        "parameters", "parameter_names", "active_bounds", "moving", "statistic",
        "iterations", "cancelled", "no_progress", "refinement_level",
    )


class CountsDidNotConverge(FitDidNotConverge):
    __slots__ = ("insensitive",)


class TransmissionDidNotConverge(FitDidNotConverge):
    __slots__ = ("insensitive",)
