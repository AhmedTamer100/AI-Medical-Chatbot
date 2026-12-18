"""Application errors. Each maps to an HTTP status and a stable error code."""


class AppError(Exception):
    status_code: int = 500
    code: str = "internal_error"

    def __init__(self, message: str = "An unexpected error occurred.") -> None:
        super().__init__(message)
        self.message = message


class ProviderError(AppError):
    """An external provider (LLM, STT) failed after retries and fallbacks."""

    status_code = 503
    code = "provider_unavailable"


class ValidationFailed(AppError):
    """Input or generated output failed validation."""

    status_code = 422
    code = "validation_failed"


class NotFound(AppError):
    status_code = 404
    code = "not_found"


class PayloadTooLarge(AppError):
    status_code = 413
    code = "payload_too_large"


class UnsupportedMedia(AppError):
    status_code = 415
    code = "unsupported_media_type"
