"""Custom exceptions for quant-overfit-audit."""


class OverfitAuditError(Exception):
    """Base class for all errors raised by this package."""


class DataValidationError(OverfitAuditError):
    """Raised when input data fails validation (bad CSV, NaN, empty, ...)."""


class InsufficientDataError(DataValidationError):
    """Raised when there are too few observations for a statistic."""


class ParameterError(OverfitAuditError):
    """Raised when a strategy / model parameter is invalid."""


class ConfigError(OverfitAuditError):
    """Raised when an audit configuration is invalid."""
