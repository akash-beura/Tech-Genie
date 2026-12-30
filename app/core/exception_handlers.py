import logging

from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse

from app.core.exceptions import (
    AppException,
    DocumentNotFoundError,
    DuplicateDocumentError,
    InvalidDocumentError,
    ProviderError,
    ProviderTimeoutError,
)
from app.schemas.error import ErrorResponse


logger = logging.getLogger(__name__)


EXCEPTION_STATUS_MAP = {
    DocumentNotFoundError: status.HTTP_404_NOT_FOUND,
    DuplicateDocumentError: status.HTTP_409_CONFLICT,
    InvalidDocumentError: status.HTTP_400_BAD_REQUEST,
    ProviderError: status.HTTP_502_BAD_GATEWAY,
    ProviderTimeoutError: status.HTTP_504_GATEWAY_TIMEOUT,
}


async def application_exception_handler(
    request: Request,
    exc: AppException,
) -> JSONResponse:

    status_code = EXCEPTION_STATUS_MAP.get(
        type(exc),
        status.HTTP_500_INTERNAL_SERVER_ERROR,
    )

    logger.warning(
        "%s | %s | %s",
        request.url.path,
        exc.code,
        exc.message,
    )

    response = ErrorResponse(
        code=exc.code,
        message=(
            exc.message
            if status_code < 500
            else "An internal or upstream service error occurred"
        ),
    )

    return JSONResponse(
        status_code=status_code,
        content=response.model_dump(),
    )


async def unexpected_exception_handler(
    request: Request,
    exc: Exception,
) -> JSONResponse:

    logger.error(
        "Unexpected error at %s",
        request.url.path,
        exc_info=exc,
    )

    response = ErrorResponse(
        code="INTERNAL_SERVER_ERROR",
        message="An unexpected error occurred",
    )

    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content=response.model_dump(),
    )


def register_exception_handlers(app: FastAPI) -> None:
    app.add_exception_handler(
        AppException,
        application_exception_handler,
    )

    app.add_exception_handler(
        Exception,
        unexpected_exception_handler,
    )
