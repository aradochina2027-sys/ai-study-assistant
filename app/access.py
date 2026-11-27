
"""ПР20 — захист доступу до API."""

import secrets
import uuid

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.settings import Settings


PUBLIC_API_PATHS = {
    "/api/health",
    "/api/version",
    "/api/ready",
}


def valid_demo_token(
    provided: str,
    expected: str,
) -> bool:
    """Безпечне порівняння токенів."""

    if not provided or not expected:
        return False

    if len(provided) > 128:
        return False

    return secrets.compare_digest(
        provided.encode("utf-8"),
        expected.encode("utf-8"),
    )


def unauthorized_response() -> JSONResponse:
    """Контрольована відмова в доступі."""

    request_id = str(uuid.uuid4())

    return JSONResponse(
        status_code=401,
        content={
            "error": {
                "kind": "unauthorized",
                "message": (
                    "Потрібен правильний "
                    "демонстраційний код доступу."
                ),
                "retryable": False,
                "request_id": request_id,
            }
        },
        headers={
            "X-Request-ID": request_id,
            "Cache-Control": "no-store",
        },
    )


def install_access_protection(
    api: FastAPI,
    settings: Settings,
) -> None:
    """Підключає захист робочого середовища."""

    if not settings.is_production:
        return

    @api.middleware("http")
    async def protect_api(
        request: Request,
        call_next,
    ):
        path = request.url.path

        protected = (
            path.startswith("/api/")
            and path not in PUBLIC_API_PATHS
        )

        if protected:
            provided = request.headers.get(
                "X-Demo-Token",
                "",
            )

            if not valid_demo_token(
                provided,
                settings.demo_token,
            ):
                return unauthorized_response()

        response = await call_next(request)

        if protected:
            response.headers[
                "Cache-Control"
            ] = "no-store"

        return response

    api.add_middleware(
        CORSMiddleware,
        allow_origins=[
            settings.cors_origin
        ],
        allow_credentials=False,
        allow_methods=[
            "GET",
            "POST",
            "OPTIONS",
        ],
        allow_headers=[
            "Content-Type",
            "X-Demo-Token",
            "Idempotency-Key",
        ],
    )
