from __future__ import annotations

from typing import Any

from fastapi import APIRouter
from fastapi.responses import HTMLResponse

from ..data.free_mcp_stack import fetch_free_mcp_stack
from ..data.research_mcp_stack import fetch_week_ahead_us_apac

router = APIRouter()


@router.get("/mcp/stack")
async def mcp_stack(universe: str = "general") -> dict[str, Any]:
    return fetch_free_mcp_stack(universe)


@router.get("/mcp/research")
async def mcp_research() -> dict[str, Any]:
    return fetch_week_ahead_us_apac()


PAGE = (
    "<!DOCTYPE html><html><body style='background:#0b1220;color:#e2e8f0;font-family:sans-serif;padding:24px'>"
    "<h1>{title}</h1>"
    "<p><a href='/api/v1/mcp/research' style='color:#93c5fd'>week-ahead research</a></p>"
    "<pre id=p>loading</pre>"
    "<script>fetch('/api/v1/mcp/stack').then(r=>r.json()).then(d=>{document.getElementById('p').textContent=JSON.stringify(d,null,2)})</script>"
    "</body></html>"
)


@router.get("/mcp", response_class=HTMLResponse, include_in_schema=False)
async def mcp_page() -> HTMLResponse:
    return HTMLResponse(PAGE.format(title="Predictor MCP stack"))
