"""FastAPI application providing web dashboard, REST API, and WebSocket streaming."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from datetime import date
import math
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
from nifty_quant.domain.portfolio.registry import available_portfolios, canonical_portfolio_name
from nifty_quant.domain.strategies.registry import available_strategies

BASE_DIR = Path(__file__).resolve().parents[2]
TEMPLATES_DIR = BASE_DIR / "templates"
STATIC_DIR = BASE_DIR / "static"

templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

_ALLOWED_UNIVERSES = frozenset({"nifty50", "nifty50_dynamic"})
_ALLOWED_EXECUTION_TIMINGS = frozenset({"close", "next_open"})
_ALLOWED_BENCHMARKS = frozenset({"niftybees", "nifty50_pr", "equal_weight"})
_ALLOWED_COV_ESTIMATORS = frozenset({"ledoit_wolf", "ewma", "sample"})
_ALLOWED_VOL_MEASURES = frozenset({"downside", "total"})
_BENCHMARK_OPTIONS = [
    ("niftybees", "NIFTY 50 TRI Proxy (NIFTYBEES)"),
    ("nifty50_pr", "NIFTY 50 Price Return (^NSEI)"),
    ("equal_weight", "NIFTY 50 Dynamic Equal-Weight"),
]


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
        ("strategy.lookback_days",      "lookback_days",      int,   20,  1000),
        ("strategy.skip_recent_days",   "skip_recent_days",   int,   0,   252),
    ],
    "low_vol": [
        ("strategy.lookback_days",      "lookback_days",      int,   20,  1000),
    ],
    "arima": [
        ("strategy.arima_p",            "arima_p",            int,   1,   10),
        ("strategy.fit_window",         "fit_window",         int,   20,  500),
        ("strategy.forecast_horizon",   "forecast_horizon",   int,   1,   63),
        ("strategy.ridge_alpha",        "ridge_alpha",        float, 0.0, 100.0),
    ],
    "mean_reversion": [
        ("strategy.lookback_days",      "lookback_days",      int,   2,   252),
        ("strategy.vol_window",         "vol_window",         int,   10,  500),
    ],
    "multi_factor": [
        ("strategy.momentum_lookback",  "momentum_lookback",  int,   20,  500),
        ("strategy.reversion_lookback", "reversion_lookback", int,   2,   126),
        ("strategy.low_vol_lookback",   "low_vol_lookback",   int,   20,  500),
    ],
}


def _parse_bounded_number(
    raw: Any,
    name: str,
    caster: type,
    min_val: float,
    max_val: float,
) -> int | float:
    if isinstance(raw, bool):
        raise HTTPException(status_code=422, detail=f"Invalid numeric value for '{name}'")
    if caster is int and isinstance(raw, float):
        if not math.isfinite(raw) or not raw.is_integer():
            raise HTTPException(status_code=422, detail=f"Invalid integer value for '{name}'")
    try:
        parsed = caster(raw)
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=f"Invalid numeric value for '{name}'") from exc
    if not math.isfinite(parsed):
        raise HTTPException(status_code=422, detail=f"Parameter '{name}' must be a finite number")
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
    strategy = str(params.get("strategy", "multi_factor")).strip()
    if strategy not in allowed_strategies:
        raise HTTPException(status_code=422, detail=f"Unsupported strategy: {strategy}")
    overrides.append(f"strategy={strategy}")

    portfolio = params.get("portfolio")
    resolved_portfolio = "inverse_vol"
    if portfolio not in (None, ""):
        port_val = canonical_portfolio_name(str(portfolio).strip())
        if port_val not in set(available_portfolios()):
            raise HTTPException(status_code=422, detail=f"Unsupported portfolio constructor: {portfolio}")
        resolved_portfolio = port_val
        overrides.append(f"portfolio={port_val}")

    benchmark = params.get("benchmark")
    if benchmark not in (None, ""):
        bm_val = str(benchmark).strip()
        if bm_val not in _ALLOWED_BENCHMARKS:
            raise HTTPException(status_code=422, detail=f"Unsupported benchmark: {bm_val}")
        overrides.append(f"benchmark={bm_val}")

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

    cov_est = params.get("cov_estimator")
    if cov_est not in (None, ""):
        cov_val = str(cov_est).strip()
        if cov_val not in _ALLOWED_COV_ESTIMATORS:
            raise HTTPException(status_code=422, detail=f"Unsupported cov_estimator: {cov_val}")
        overrides.append(f"portfolio.cov_estimator={cov_val}")

    resolved_top_k = 15
    for key, qp, caster, min_v, max_v in (
        ("backtest.initial_capital",    "initial_capital",   float, 1_000.0, 1e11),
        ("backtest.rebalance_every",    "rebalance_every",   int,   1,       252),
        ("metrics.risk_free_rate",      "risk_free_rate",    float, 0.0,     0.30),
        ("portfolio.top_k",             "top_k",             int,   1,       50),
        ("portfolio.min_trade_delta",   "min_trade_delta",   float, 0.0,     0.25),
        ("portfolio.vol_lookback_days", "vol_lookback_days", int,   10,      500),
        ("portfolio.max_weight",        "max_weight",        float, 0.01,    1.0),
        ("portfolio.cash_buffer",       "cash_buffer",       float, 0.0,     0.5),
        ("portfolio.target_annual_vol", "target_annual_vol", float, 0.01,    1.0),
    ):
        v = params.get(qp)
        if v not in (None, ""):
            parsed = _parse_bounded_number(v, qp, caster, min_v, max_v)
            if qp == "top_k":
                resolved_top_k = int(parsed)
            overrides.append(f"{key}={parsed}")

    buf_k = params.get("buffer_k")
    if buf_k not in (None, ""):
        parsed_buf = int(_parse_bounded_number(buf_k, "buffer_k", int, 1, 50))
        if parsed_buf < resolved_top_k:
            raise HTTPException(
                status_code=422,
                detail=f"Parameter 'buffer_k' ({parsed_buf}) must be >= top_k ({resolved_top_k})",
            )
        overrides.append(f"portfolio.buffer_k={parsed_buf}")

    if resolved_portfolio == "signal_tilted":
        temp = params.get("temperature")
        if temp not in (None, ""):
            parsed_temp = _parse_bounded_number(temp, "temperature", float, 0.05, 5.0)
            overrides.append(f"portfolio.temperature={parsed_temp}")

    if strategy == "low_vol":
        vol_measure = params.get("vol_measure")
        if vol_measure not in (None, ""):
            vm_val = str(vol_measure).strip()
            if vm_val not in _ALLOWED_VOL_MEASURES:
                raise HTTPException(status_code=422, detail=f"Unsupported vol_measure: {vm_val}")
            overrides.append(f"strategy.vol_measure={vm_val}")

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
    bm = base_cfg.get("benchmark") or {}
    bt = base_cfg.get("backtest", {})
    metrics_cfg = base_cfg.get("metrics") or {}

    def _p(qp: str, fallback: Any) -> Any:
        val = params.get(qp)
        return val if val not in (None, "") else fallback

    uni = base_cfg.get("universe", {})
    raw_target_vol = port.get("target_annual_vol")
    default_target_vol = "" if raw_target_vol is None else raw_target_vol
    selected_strat = _p("strategy", strat.get("name", "multi_factor"))
    selected_portfolio = canonical_portfolio_name(
        str(_p("portfolio", port.get("method", "inverse_vol"))).strip()
    )
    long_lookback_default = strat.get("lookback_days", 252) if strat.get("name") in ("low_vol", "momentum_12_1") else 252
    long_lookback_val = (
        _p("lookback_days", long_lookback_default)
        if selected_strat in ("low_vol", "momentum_12_1")
        else long_lookback_default
    )
    rev_lookback_val = _p("lookback_days", 21) if selected_strat == "mean_reversion" else 21
    raw_temp = port.get("temperature")
    temp_default = 0.5 if raw_temp is None else raw_temp
    temp_val = (
        _p("temperature", temp_default)
        if selected_portfolio == "signal_tilted"
        else temp_default
    )

    return {
        "strategy": selected_strat,
        "portfolio": selected_portfolio,
        "temperature": temp_val,
        "benchmark": _p("benchmark", bm.get("name", "niftybees")),
        "universe": _p("universe", uni.get("name", "nifty50")),
        "start_date": _p("start_date", bt.get("start_date", "2022-01-01")),
        "end_date": _p("end_date", bt.get("end_date") or ""),
        "initial_capital": _p("initial_capital", bt.get("initial_capital", 1_000_000)),
        "rebalance_every": _p("rebalance_every", bt.get("rebalance_every", 21)),
        "execution_timing": _p("execution_timing", bt.get("execution_timing", "close")),
        "risk_free_rate": _p("risk_free_rate", metrics_cfg.get("risk_free_rate", 0.065)),
        "top_k": _p("top_k", port.get("top_k", 15)),
        "buffer_k": _p("buffer_k", port.get("buffer_k") or ""),
        "min_trade_delta": _p("min_trade_delta", port.get("min_trade_delta", 0.0)),
        "cov_estimator": _p("cov_estimator", port.get("cov_estimator", "ledoit_wolf")),
        "vol_lookback_days": _p("vol_lookback_days", port.get("vol_lookback_days", 60)),
        "max_weight": _p("max_weight", port.get("max_weight", 0.20)),
        "cash_buffer": _p("cash_buffer", port.get("cash_buffer", 0.0)),
        "target_annual_vol": _p("target_annual_vol", default_target_vol),
        "lookback_days": long_lookback_val,
        "skip_recent_days": _p("skip_recent_days", strat.get("skip_recent_days", 21)),
        "vol_measure": _p("vol_measure", strat.get("vol_measure", "downside")),
        "arima_p": _p("arima_p", strat.get("arima_p", 2)),
        "fit_window": _p("fit_window", strat.get("fit_window", 252)),
        "forecast_horizon": _p("forecast_horizon", strat.get("forecast_horizon", 21)),
        "ridge_alpha": _p("ridge_alpha", strat.get("ridge_alpha", 5.0)),
        "rev_lookback_days": rev_lookback_val,
        "vol_window": _p("vol_window", strat.get("vol_window", 60)),
        "momentum_lookback": _p("momentum_lookback", strat.get("momentum_lookback", 252)),
        "reversion_lookback": _p("reversion_lookback", strat.get("reversion_lookback", 21)),
        "low_vol_lookback": _p("low_vol_lookback", strat.get("low_vol_lookback", 252)),
    }


@app.post("/api/backtest/run")
async def run_backtest_api(
    payload: dict[str, Any] | None = Body(None),
    request: Request = None,
    user: User = Depends(get_current_user),
) -> JSONResponse:
    """Trigger an asynchronous backtest run and return the queued job descriptor."""
    del user
    params: dict[str, Any] = {}
    if payload:
        params.update(payload)
    if request and request.query_params:
        params.update(dict(request.query_params))

    overrides = _dict_to_overrides(params)
    job = job_manager.submit_job(overrides)
    return JSONResponse(job_manager.to_dict(job))


@app.post("/api/signals/compare")
async def compare_signals_api(
    payload: dict[str, Any] | None = Body(None),
    user: User = Depends(get_current_user),
) -> JSONResponse:
    """Trigger an asynchronous cross-signal IC & correlation comparison across registered alphas."""
    del user
    params = dict(payload or {})
    allowed_strategies = set(available_strategies())

    raw_strategies = params.get("strategies")
    selected_strategies: list[str] | None = None
    if raw_strategies is not None:
        if not isinstance(raw_strategies, list) or not raw_strategies:
            raise HTTPException(status_code=422, detail="'strategies' must be a non-empty list")
        cleaned = [str(s).strip() for s in raw_strategies]
        invalid = [s for s in cleaned if s not in allowed_strategies]
        if invalid:
            raise HTTPException(status_code=422, detail=f"Unsupported strategies: {invalid}")
        selected_strategies = cleaned

    start_date = _parse_iso_date(params.get("start_date") or "2022-01-01", "start_date")
    raw_end = params.get("end_date")
    end_date = _parse_iso_date(raw_end, "end_date") if raw_end not in (None, "") else None
    raw_sample = params.get("sample_every")
    sample_every = int(
        _parse_bounded_number(
            21 if raw_sample in (None, "") else raw_sample,
            "sample_every",
            int,
            1,
            252,
        )
    )
    raw_horizon = params.get("primary_horizon")
    primary_horizon = int(
        _parse_bounded_number(
            sample_every if raw_horizon in (None, "") else raw_horizon,
            "primary_horizon",
            int,
            1,
            252,
        )
    )

    job = job_manager.submit_signal_comparison_job(
        {
            "strategies": selected_strategies,
            "start_date": start_date,
            "end_date": end_date,
            "sample_every": sample_every,
            "primary_horizon": primary_horizon,
        }
    )
    return JSONResponse(job_manager.to_dict(job))


@app.get("/api/backtest/jobs/{job_id}")
async def get_job_status(job_id: str) -> JSONResponse:
    """Query current status and results of a backtest or signal comparison job."""
    # TODO(security): Enforce per-user authentication/ownership once existing test_async_jobs
    # contract and polling clients pass auth cookies/tokens on job status requests.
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
        "portfolios": available_portfolios(),
        "benchmarks": _BENCHMARK_OPTIONS,
        "cov_estimators": ["ledoit_wolf", "ewma", "sample"],
        "snapshot": None,
        "error_message": None,
        "equity_end": None,
        "chart_path": "",
        "chart_min": 0.0,
        "chart_max": 0.0,
        "holdings": [],
    }
    return templates.TemplateResponse(request, "dashboard.html", context)
