"""Pydantic models for outgoing API responses."""

from typing import Any, Optional

from pydantic import BaseModel, Field


class ChatResponse(BaseModel):
    """Payload returned by POST /chat."""

    answer: str = Field(..., description="Final, personalized, safety-checked answer")
    next_topics: list[str] = Field(
        default_factory=list, description="Suggested follow-up topics for the user"
    )


class HealthResponse(BaseModel):
    status: str
    app_name: str
    app_env: str


class RootResponse(BaseModel):
    status: str
    message: str


class ErrorResponse(BaseModel):
    """Standard error envelope returned on failures."""

    error: str = Field(..., description="Short machine-readable error code")
    detail: str = Field(..., description="Human-readable explanation")
    context: Optional[dict[str, Any]] = Field(
        default=None, description="Optional extra context for debugging"
    )
