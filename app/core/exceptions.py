
class AppException(Exception):
    code = "APPLICATION_ERROR"

    def __init__(self, message: str):
        self.message = message
        super().__init__(message)


class DocumentNotFoundError(AppException):
    code = "DOCUMENT_NOT_FOUND"


class DuplicateDocumentError(AppException):
    code = "DUPLICATE_DOCUMENT"


class InvalidDocumentError(AppException):
    code = "INVALID_DOCUMENT"


class ProviderError(AppException):
    code = "PROVIDER_ERROR"


class ProviderTimeoutError(ProviderError):
    code = "PROVIDER_TIMEOUT"
