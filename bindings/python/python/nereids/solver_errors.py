from .nereids import CountsFitError


class FitDidNotConverge(ValueError):
    __slots__ = ("parameters", "parameter_names", "active_bounds", "moving", "statistic", "iterations", "cancelled")


class CountsDidNotConverge(FitDidNotConverge, CountsFitError):
    pass


class TransmissionDidNotConverge(FitDidNotConverge):
    pass
