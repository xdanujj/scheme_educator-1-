"""
FastAPI application entry point for the Scheme Educator Microservice.

Exposes:
    GET  /         -> backend status
    GET  /health   -> health check
    POST /chat      -> main educational chat endpoint
    GET  /profile/{user_id}    -> fetch a user's profile
    PUT  /profile/{user_id}    -> update a user's profile
    POST /history/{user_id}/clear -> clear a user's chat history

Business logic lives in agents/, graph/, services/, and tools/ — this file
only wires up HTTP routing, request validation, and error translation.
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import ORJSONResponse

from config import get_settings
from graph.graph import get_compiled_graph
from models.profile import UserProfile, UserProfileUpdate
from models.request import ChatRequest
from models.response import ChatResponse, ErrorResponse, HealthResponse, RootResponse
from services.history import ChatHistoryService, get_history_service
from services.profile import ProfileService, get_profile_service
from utils.exceptions import SchemeEducatorError
from utils.logger import setup_logger

logger = setup_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Build the LangGraph workflow once at startup so the first request isn't slow."""
    logger.info("Starting up Scheme Educator Microservice...")
    get_compiled_graph()
    logger.info("LangGraph workflow compiled and ready.")
    yield
    logger.info("Shutting down Scheme Educator Microservice.")


app = FastAPI(
    title="Scheme Educator Microservice",
    description=(
        "AI-powered Financial Literacy and Government Scheme Educator backend. "
        "Educates users using structured data, calculators, and LLM-powered "
        "explanations. Does NOT provide financial advice."
    ),
    version="1.0.0",
    default_response_class=ORJSONResponse,
    lifespan=lifespan,
)


@app.get("/", response_model=RootResponse, tags=["status"])
async def root() -> RootResponse:
    """Backend status endpoint."""
    settings = get_settings()
    return RootResponse(
        status="ok",
        message=f"{settings.app_name} is running.",
    )


@app.get("/health", response_model=HealthResponse, tags=["status"])
async def health() -> HealthResponse:
    """Health check endpoint."""
    settings = get_settings()
    return HealthResponse(status="healthy", app_name=settings.app_name, app_env=settings.app_env)


@app.post(
    "/chat",
    response_model=ChatResponse,
    tags=["chat"],
    responses={500: {"model": ErrorResponse}, 422: {"model": ErrorResponse}},
)
async def chat(
    request: ChatRequest,
    history_service: ChatHistoryService = Depends(get_history_service),
    profile_service: ProfileService = Depends(get_profile_service),
) -> ChatResponse:
    """
    Main chat endpoint.

    Runs the full agentic workflow: Planner -> Tool Router -> Government /
    Finance / Calculator tools -> Finance Educator -> Responsible AI ->
    Personalizer, and returns the final educational answer.
    """
    try:
        user_profile = await profile_service.get_profile(request.user_id)
        chat_history = await history_service.get_history(request.user_id)

        graph = get_compiled_graph()
        result_state = await graph.ainvoke(
            {
                "user_id": request.user_id,
                "user_message": request.message,
                "user_profile": user_profile.model_dump(),
                "chat_history": chat_history,
            }
        )

        final_answer = result_state.get("final_answer", "")
        final_next_topics = result_state.get("final_next_topics", [])

        await history_service.add_message(request.user_id, "user", request.message)
        await history_service.add_message(request.user_id, "assistant", final_answer)

        return ChatResponse(answer=final_answer, next_topics=final_next_topics)

    except SchemeEducatorError as exc:
        logger.error("Chat pipeline error for user %s: %s", request.user_id, exc.message)
        raise HTTPException(
            status_code=502,
            detail={
                "error": exc.__class__.__name__,
                "detail": exc.message,
                "context": exc.context,
            },
        ) from exc
    except Exception as exc:  # noqa: BLE001 - top-level safety net for the API boundary
        logger.exception("Unexpected error in /chat for user %s", request.user_id)
        raise HTTPException(
            status_code=500,
            detail={
                "error": "InternalServerError",
                "detail": "An unexpected error occurred while processing your message.",
                "context": None,
            },
        ) from exc


@app.get(
    "/profile/{user_id}",
    response_model=UserProfile,
    tags=["profile"],
)
async def get_profile(
    user_id: str,
    profile_service: ProfileService = Depends(get_profile_service),
) -> UserProfile:
    """Fetch a user's profile (creates a default empty profile if none exists)."""
    return await profile_service.get_profile(user_id)


@app.put(
    "/profile/{user_id}",
    response_model=UserProfile,
    tags=["profile"],
)
async def update_profile(
    user_id: str,
    update: UserProfileUpdate,
    profile_service: ProfileService = Depends(get_profile_service),
) -> UserProfile:
    """Apply a partial update to a user's profile."""
    return await profile_service.upsert_profile(user_id, update)


@app.post(
    "/history/{user_id}/clear",
    tags=["history"],
)
async def clear_history(
    user_id: str,
    history_service: ChatHistoryService = Depends(get_history_service),
) -> dict[str, str]:
    """Clear a user's in-memory chat history."""
    await history_service.clear_history(user_id)
    return {"status": "cleared", "user_id": user_id}
