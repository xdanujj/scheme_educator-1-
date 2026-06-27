"""Domain-specific exceptions for clean, meaningful error handling."""


class SchemeEducatorError(Exception):
    """Base exception for all application-specific errors."""

    def __init__(self, message: str, *, context: dict | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.context = context or {}


class LLMTimeoutError(SchemeEducatorError):
    """Raised when an LLM call exceeds the configured timeout."""


class LLMProviderError(SchemeEducatorError):
    """Raised when an LLM provider returns an error or malformed response."""


class MFAPITimeoutError(SchemeEducatorError):
    """Raised when the MFAPI mutual fund API times out."""


class MFAPIError(SchemeEducatorError):
    """Raised when MFAPI returns an unexpected/error response."""


class SchemeNotFoundError(SchemeEducatorError):
    """Raised when a requested government scheme cannot be located."""


class InvalidUserInputError(SchemeEducatorError):
    """Raised when user-supplied input fails validation/business rules."""


class CalculatorError(SchemeEducatorError):
    """Raised when a financial calculation cannot be completed."""
