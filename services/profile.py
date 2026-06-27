"""
In-memory user profile store.

Like chat history, this is in-memory for now per the spec. The interface is
deliberately small so it can be swapped for a database-backed
implementation later without touching call sites.
"""

from __future__ import annotations

import asyncio

from models.profile import UserProfile, UserProfileUpdate


class ProfileService:
    """Thread/async-safe in-memory store for user profiles."""

    def __init__(self) -> None:
        self._profiles: dict[str, UserProfile] = {}
        self._lock = asyncio.Lock()

    async def get_profile(self, user_id: str) -> UserProfile:
        """Return the user's profile, creating a default one if absent."""
        async with self._lock:
            if user_id not in self._profiles:
                self._profiles[user_id] = UserProfile(user_id=user_id)
            return self._profiles[user_id]

    async def upsert_profile(self, user_id: str, update: UserProfileUpdate) -> UserProfile:
        """Apply a partial update to a user's profile, creating it if needed."""
        async with self._lock:
            existing = self._profiles.get(user_id, UserProfile(user_id=user_id))
            update_data = update.model_dump(exclude_unset=True, exclude_none=True)
            merged = existing.model_copy(update=update_data)
            self._profiles[user_id] = merged
            return merged

    async def delete_profile(self, user_id: str) -> None:
        async with self._lock:
            self._profiles.pop(user_id, None)


# Module-level singleton, mirroring the in-memory chat history pattern.
_profile_service = ProfileService()


def get_profile_service() -> ProfileService:
    """FastAPI-dependency-friendly accessor for the shared ProfileService."""
    return _profile_service
