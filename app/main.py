"""FastAPI application entrypoint for Talent Market Scout."""

from fastapi import FastAPI
from app.api.routes import router

app = FastAPI(
    title="Talent Market Scout AI Agent",
    description="Human-in-the-loop LangGraph agent for evidence-backed talent market intelligence.",
    version="1.0.0",
)

app.include_router(router)
