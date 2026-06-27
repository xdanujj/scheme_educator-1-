"""Pydantic models for user profile data."""

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class IncomeType(str, Enum):
    SALARIED = "salaried"
    SELF_EMPLOYED = "self_employed"
    DAILY_WAGE = "daily_wage"
    PENSION = "pension"
    UNEMPLOYED = "unemployed"
    STUDENT = "student"
    OTHER = "other"


class AccessibilityPreference(str, Enum):
    NONE = "none"
    SIMPLE_LANGUAGE = "simple_language"
    LARGE_TEXT = "large_text"
    SCREEN_READER_FRIENDLY = "screen_reader_friendly"
    VOICE_FIRST = "voice_first"


class UserProfile(BaseModel):
    """Represents what we know about a user for personalization purposes.

    All fields except identifying ones are optional because a user may
    start chatting before completing a profile.
    """

    user_id: str = Field(..., description="Unique identifier for the user")
    name: Optional[str] = Field(default=None, description="Display name")
    occupation: Optional[str] = Field(default=None, description="User's occupation")
    income_type: Optional[IncomeType] = Field(
        default=None, description="Broad category of income source"
    )
    monthly_income: Optional[float] = Field(
        default=None, ge=0, description="Self-reported monthly income in INR"
    )
    family_size: Optional[int] = Field(
        default=None, ge=1, description="Number of people in the household"
    )
    financial_goals: list[str] = Field(
        default_factory=list, description="Free-text financial goals, e.g. 'retirement'"
    )
    preferred_language: str = Field(
        default="en", description="ISO-639-1 language code, e.g. 'en', 'hi', 'mr'"
    )
    accessibility_preference: AccessibilityPreference = Field(
        default=AccessibilityPreference.NONE,
        description="Accessibility wording preference for responses",
    )

    class Config:
        use_enum_values = True


class UserProfileUpdate(BaseModel):
    """Partial update payload for a user profile. All fields optional."""

    name: Optional[str] = None
    occupation: Optional[str] = None
    income_type: Optional[IncomeType] = None
    monthly_income: Optional[float] = Field(default=None, ge=0)
    family_size: Optional[int] = Field(default=None, ge=1)
    financial_goals: Optional[list[str]] = None
    preferred_language: Optional[str] = None
    accessibility_preference: Optional[AccessibilityPreference] = None

    class Config:
        use_enum_values = True
