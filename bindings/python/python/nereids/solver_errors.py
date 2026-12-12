from .nereids import AnalysisError


class CountsPreOriginLimitError(AnalysisError):
    pass


class TransmissionPreOriginLimitError(AnalysisError):
    pass


class FitDidNotConverge(AnalysisError):
    __slots__ = (
        "parameters", "parameter_names", "active_bounds", "moving", "statistic",
        "iterations", "cancelled", "no_progress", "refinement_level", "insensitive",
    )


class CountsDidNotConverge(FitDidNotConverge):
    __slots__ = ("max_pre_origin_fraction", "pre_origin_limit", "omission_repeats", "omission_limit_reached")


class TransmissionDidNotConverge(FitDidNotConverge):
    __slots__ = ()
