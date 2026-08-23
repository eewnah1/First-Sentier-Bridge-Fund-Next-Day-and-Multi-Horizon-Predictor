"""FastAPI application entrypoint."""

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, RedirectResponse

from first_sentier_bridge_predictor.api.routes import router
from first_sentier_bridge_predictor.api.mcp_router import router as mcp_router
from first_sentier_bridge_predictor.config import get_settings
from first_sentier_bridge_predictor.logging_config import setup_logging
from first_sentier_bridge_predictor.scheduler.jobs import start_scheduler
from first_sentier_bridge_predictor.storage.models import init_db

settings = get_settings()
setup_logging(settings)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialise DB and start the daily scheduler on startup."""
    init_db(settings)
    scheduler = start_scheduler(settings)
    yield
    scheduler.shutdown()


app = FastAPI(
    title=settings.app_name,
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router, prefix="/api/v1")
app.include_router(mcp_router, prefix="/api/v1")



@app.get("/mcp", include_in_schema=False)
async def mcp_alias():
    return RedirectResponse("/api/v1/mcp")


@app.get("/mcp/research", include_in_schema=False)
async def mcp_research_alias():
    return RedirectResponse("/api/v1/mcp/research")


@app.get("/mcp/stack", include_in_schema=False)
async def mcp_stack_alias():
    return RedirectResponse("/api/v1/mcp/stack")

@app.get("/health")
async def health():
    return {"status": "ok", "env": settings.app_env, "mcp_stack": True, "mcp_research": True}


@app.get("/", response_class=HTMLResponse)
async def dashboard():
    """Serve the public predictor dashboard."""
    path = Path(__file__).with_name("dashboard.html")
    return path.read_text(encoding="utf-8")
