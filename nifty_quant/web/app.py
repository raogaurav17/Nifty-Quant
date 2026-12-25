"""FastAPI application providing web dashboard, REST API, and WebSocket streaming."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path
from typing import Any

from fastapi import (
    Body,
    Depends,
    FastAPI,
    HTTPException,
    Request,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from nifty_quant.application.backtest_runner import load_config
from nifty_quant.application.job_manager import JobManager, JobStatus
from nifty_quant.auth.dependencies import get_current_user, get_optional_user
from nifty_quant.auth.models import User, ensure_demo_user, init_db
from nifty_quant.auth.router import router as auth_router
from nifty_quant.auth.service import get_demo_credentials
from nifty_quant.domain.strategies.registry import available_strategies

BASE_DIR = Path(__file__).resolve().parents[2]
TEMPLATES_DIR = BASE_DIR / "templates"
STATIC_DIR = BASE_DIR / "static"

templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

_ALLOWED_UNIVERSES = frozenset({"nifty50", "nifty50_dynamic"})
_ALLOWED_EXECUTION_TIMINGS = frozenset({"close", "next_open"})


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Initialise the auth database when the application starts."""
    from nifty_quant.auth.models import db

    if db.database is None:
        init_db()
    else:
        ensure_demo_user()
    yield


app = FastAPI(title="Nifty-Quant Dashboard", lifespan=lifespan)


@app.middleware("http")
async def _security_headers_middleware(request: Request, call_next):
    """Attach defensive HTTP security headers to all responses."""
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
    response.headers.setdefault("Referrer-Policy", "same-origin")
    return response


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
app.include_router(auth_router)

job_manager = JobManager.get_instance()

# Strategy-specific query params: (hydra_key, param_name, parser, min_val, max_val)
_STRATEGY_PARAMS: dict[str, list[tuple[str, str, type, float, float]]] = {
    "momentum_12_1": [
        ("strategy.lookback_days",    "lookback_days",    int, 20, 1000),
        ("strategy.skip_recent_days", "skip_recent_days", int, 0,  252),
    ],
    "low_vol": [
        ("strategy.lookback_days",    "lookback_days",    int, 20, 1000),
    ],
    "arima": [
        ("strategy.arima_p",          "arima_p",          int, 1,  10),
        ("strategy.fit_window",       "fit_window",       int, 20, 500),
        ("strategy.forecast_horizon", "forecast_horizon", int, 1,  63),
    ],
}


def _parse_bounded_number(
    raw: Any,
    name: str,
    caster: type,
    min_val: float,
    max_val: float,
) -> int | float:
    try:
        parsed = caster(raw)
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=f"Invalid numeric value for '{name}'") from exc
    if parsed < min_val or parsed > max_val:
        raise HTTPException(
            status_code=422,
            detail=f"Parameter '{name}' must be between {min_val} and {max_val}",
        )
    return parsed


def _parse_iso_date(raw: Any, name: str) -> str:
    try:
        return date.fromisoformat(str(raw).strip()).isoformat()
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=f"Invalid ISO date for '{name}'") from exc


def _dict_to_overrides(params: dict[str, Any]) -> list[str]:
    """Validate form parameters against strict allow-lists and translate to Hydra overrides."""
    overrides: list[str] = []
    allowed_strategies = set(available_strategies())
    strategy = str(params.get("strategy", "momentum_12_1")).strip()
    if strategy not in allowed_strategies:
        raise HTTPException(status_code=422, detail=f"Unsupported strategy: {strategy}")
    overrides.append(f"strategy={strategy}")

    universe = params.get("universe")
    if universe not in (None, ""):
        uni_val = str(universe).strip()
        if uni_val not in _ALLOWED_UNIVERSES:
            raise HTTPException(status_code=422, detail=f"Unsupported universe: {uni_val}")
        overrides.append(f"universe={uni_val}")

    for key, qp in (
        ("backtest.start_date", "start_date"),
        ("backtest.end_date",   "end_date"),
    ):
        v = params.get(qp)
        if v not in (None, ""):
            overrides.append(f"{key}={_parse_iso_date(v, qp)}")

    exec_timing = params.get("execution_timing")
    if exec_timing not in (None, ""):
        timing_val = str(exec_timing).strip()
        if timing_val not in _ALLOWED_EXECUTION_TIMINGS:
            raise HTTPException(status_code=422, detail=f"Unsupported execution_timing: {timing_val}")
        overrides.append(f"backtest.execution_timing={timing_val}")

    for key, qp, caster, min_v, max_v in (
        ("backtest.initial_capital",    "initial_capital",   float, 1_000.0, 1e11),
        ("backtest.rebalance_every",    "rebalance_every",   int,   1,       252),
        ("metrics.risk_free_rate",      "risk_free_rate",    float, 0.0,     0.30),
        ("portfolio.top_k",             "top_k",             int,   1,       50),
        ("portfolio.vol_lookback_days", "vol_lookback_days", int,   10,      500),
        ("portfolio.max_weight",        "max_weight",        float, 0.01,    1.0),
        ("portfolio.cash_buffer",       "cash_buffer",       float, 0.0,     0.5),
        ("portfolio.target_annual_vol", "target_annual_vol", float, 0.01,    1.0),
    ):
        v = params.get(qp)
        if v not in (None, ""):
            parsed = _parse_bounded_number(v, qp, caster, min_v, max_v)
            overrides.append(f"{key}={parsed}")

    for key, qp, caster, min_v, max_v in _STRATEGY_PARAMS.get(strategy, []):
        v = params.get(qp)
        if v not in (None, ""):
            parsed = _parse_bounded_number(v, qp, caster, min_v, max_v)
            overrides.append(f"{key}={parsed}")

    return overrides


def _query_values(request: Request, base_cfg: dict[str, Any]) -> dict[str, Any]:
    """Extract form field values with fallbacks to defaults from base config."""
    params = request.query_params
    strat = base_cfg.get("strategy", {})
    port = base_cfg.get("portfolio") or {}
    bt = base_cfg.get("backtest", {})
    metrics_cfg = base_cfg.get("metrics") or {}

    def _p(qp: str, fallback: Any) -> Any:
        return params.get(qp) or fallback

    uni = base_cfg.get("universe", {})
    return {
        "strategy": _p("strategy", strat.get("name", "momentum_12_1")),
        "portfolio": _p("portfolio", port.get("method", "inverse_vol")),
        "universe": _p("universe", uni.get("name", "nifty50")),
        "start_date": _p("start_date", bt.get("start_date", "2022-01-01")),
        "end_date": _p("end_date", bt.get("end_date") or ""),
        "initial_capital": _p("initial_capital", bt.get("initial_capital", 1_000_000)),
        "rebalance_every": _p("rebalance_every", bt.get("rebalance_every", 21)),
        "execution_timing": _p("execution_timing", bt.get("execution_timing", "close")),
        "risk_free_rate": _p("risk_free_rate", metrics_cfg.get("risk_free_rate", 0.065)),
        "top_k": _p("top_k", port.get("top_k", strat.get("top_k", 10))),
        "vol_lookback_days": _p("vol_lookback_days", port.get("vol_lookback_days", strat.get("vol_lookback_days", 60))),
        "max_weight": _p("max_weight", port.get("max_weight", strat.get("max_weight", 0.20))),
        "cash_buffer": _p("cash_buffer", port.get("cash_buffer", strat.get("cash_buffer", 0.05))),
        "target_annual_vol": _p("target_annual_vol", port.get("target_annual_vol", strat.get("target_annual_vol", 0.10))),
        "lookback_days": _p("lookback_days", strat.get("lookback_days", 252)),
        "skip_recent_days": _p("skip_recent_days", strat.get("skip_recent_days", 21)),
        "arima_p": _p("arima_p", strat.get("arima_p", 2)),
        "fit_window": _p("fit_window", strat.get("fit_window", 60)),
        "forecast_horizon": _p("forecast_horizon", strat.get("forecast_horizon", 1)),
    }


@app.post("/api/backtest/run")
async def run_backtest_api(
    payload: dict[str, Any] | None = Body(None),
    request: Request = None,
    user: User = Depends(get_current_user),
) -> JSONResponse:
    """Trigger an asynchronous backtest run and return the queued job descriptor."""
    params: dict[str, Any] = {}
    if payload:
        params.update(payload)
    if request and request.query_params:
        params.update(dict(request.query_params))

    overrides = _dict_to_overrides(params)
    job = job_manager.submit_job(overrides)
    return JSONResponse(job_manager.to_dict(job))


@app.get("/api/backtest/jobs/{job_id}")
async def get_job_status(job_id: str) -> JSONResponse:
    """Query current status and results of a backtest job."""
    job = job_manager.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return JSONResponse(job_manager.to_dict(job))


@app.websocket("/ws/backtest/{job_id}")
async def websocket_backtest_progress(websocket: WebSocket, job_id: str) -> None:
    """Stream live progress and completion updates over WebSocket."""
    await websocket.accept()
    job = job_manager.get_job(job_id)
    if not job:
        await websocket.send_json({"error": "Job not found", "status": "FAILED"})
        await websocket.close()
        return

    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()

    def listener(data: dict[str, Any]) -> None:
        loop.call_soon_threadsafe(queue.put_nowait, data)

    job_manager.add_listener(job_id, listener)
    current = job_manager.to_dict(job)
    await websocket.send_json(current)
    if current["status"] in (JobStatus.COMPLETED.value, JobStatus.FAILED.value):
        job_manager.remove_listener(job_id, listener)
        await websocket.close()
        return

    try:
        while True:
            data = await queue.get()
            await websocket.send_json(data)
            if data.get("status") in (JobStatus.COMPLETED.value, JobStatus.FAILED.value):
                break
    except WebSocketDisconnect:
        pass
    finally:
        job_manager.remove_listener(job_id, listener)


@app.get("/favicon.ico", include_in_schema=False)
def favicon() -> RedirectResponse:
    """Redirect legacy /favicon.ico requests to the SVG favicon."""
    return RedirectResponse(url="/static/favicon.svg", status_code=307)


@app.get("/login", response_class=HTMLResponse)
def login_page(request: Request) -> HTMLResponse:
    """Render the login and registration page."""
    # TODO(security): Add CSRF protection and rate limiting on auth endpoints
    # when expanding beyond educational/demo usage.
    demo_credentials = get_demo_credentials()
    response = templates.TemplateResponse(
        request,
        "login.html",
        {"demo_credentials": demo_credentials},
    )
    response.headers["Cache-Control"] = "no-store"
    return response


@app.get("/", response_class=HTMLResponse)
def dashboard(request: Request, user=Depends(get_optional_user)) -> HTMLResponse:
    """Render interactive backtest control dashboard and visualizer."""
    if user is None:
        return RedirectResponse(url="/login", status_code=302)

    base_cfg = load_config([])
    form_values = _query_values(request, base_cfg)

    context = {
        "request": request,
        "user": user,
        "base_config": base_cfg,
        "form_values": form_values,
        "strategies": available_strategies(),
        "snapshot": None,
        "error_message": None,
        "equity_end": None,
        "chart_path": "",
        "chart_min": 0.0,
        "chart_max": 0.0,
        "holdings": [],
    }
    return templates.TemplateResponse(request, "dashboard.html", context)
