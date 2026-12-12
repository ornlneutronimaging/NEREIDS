from .nereids import CountsFitError


class FitDidNotConverge(ValueError):
    __slots__ = (
        "parameters", "parameter_names", "active_bounds", "moving", "statistic",
        "iterations", "cancelled", "no_progress", "refinement_level",
    )


class CountsDidNotConverge(FitDidNotConverge, CountsFitError):
    __slots__ = ("insensitive",)


class TransmissionDidNotConverge(FitDidNotConverge):
    __slots__ = ("insensitive",)
