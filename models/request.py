"""Pydantic models for incoming API requests."""

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    """Payload for POST /chat."""

    user_id: str = Field(..., min_length=1, description="Unique identifier for the user")
    message: str = Field(..., min_length=1, max_length=4000, description="User's chat message")
