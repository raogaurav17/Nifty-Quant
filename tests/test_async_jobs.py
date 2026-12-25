import time
import logging
from unittest.mock import patch

import pandas as pd
import pytest
from httpx2 import ASGITransport, AsyncClient
from fastapi.testclient import TestClient

from nifty_quant.application.job_manager import BacktestJob, JobManager, JobStatus
from nifty_quant.auth.models import init_db
from nifty_quant.web.app import app


@pytest.fixture(autouse=True)
def setup_test_auth_db(tmp_path, monkeypatch):
    monkeypatch.delenv("DEMO_USER_EMAIL", raising=False)
    monkeypatch.delenv("DEMO_USER_PASSWORD", raising=False)
    monkeypatch.delenv("DEMO_USER_USERNAME", raising=False)
    init_db(str(tmp_path / "test_jobs.db"))


@pytest.fixture(autouse=True)
def mock_yahoo_prices(tmp_path):
    dates = pd.date_range("2024-01-01", periods=100, freq="D")
    fake_df1 = pd.DataFrame({"adj_close": [100.0 + i for i in range(100)], "volume": [1000] * 100}, index=dates)
    fake_df2 = pd.DataFrame({"adj_close": [200.0 + i * 2 for i in range(100)], "volume": [1000] * 100}, index=dates)

    data = {
        "RELIANCE.NS": fake_df1,
        "TCS.NS": fake_df2,
    }

    def fake_get_prices(self, symbols, start_date, end_date=None):
        return {s: data.get(s, fake_df1) for s in symbols}

    def fake_cached_init(self, upstream, cache_dir="data/cache", force_refresh=False):
        self.upstream = upstream
        self.cache_dir = tmp_path
        self.force_refresh = force_refresh
        from nifty_quant.infrastructure.data.date_intervals import IntervalRegistry
        from nifty_quant.infrastructure.data.local_price_store import LocalPriceStore
        self.registry = IntervalRegistry(self.cache_dir / "intervals.json")
        self.store = LocalPriceStore(self.cache_dir)

    with (
        patch("nifty_quant.application.backtest_runner.YahooPriceRepository.get_prices", new=fake_get_prices),
        patch("nifty_quant.infrastructure.data.yahoo_price_repository.YahooPriceRepository.get_prices", new=fake_get_prices),
        patch("nifty_quant.application.backtest_runner.CachedPriceRepository.__init__", new=fake_cached_init),
        patch("nifty_quant.infrastructure.data.cached_price_repository.CachedPriceRepository.__init__", new=fake_cached_init),
    ):
        yield


def test_job_manager_lifecycle():
    manager = JobManager.get_instance()
    overrides = ["strategy=momentum_12_1", "backtest.start_date=2024-01-01", "backtest.end_date=2024-03-01"]

    job = manager.submit_job(overrides)
    assert job.job_id is not None
    assert job.status in (JobStatus.QUEUED, JobStatus.RUNNING, JobStatus.COMPLETED)

    # Wait for completion
    start_wait = time.time()
    while job.status in (JobStatus.QUEUED, JobStatus.RUNNING) and (time.time() - start_wait) < 5:
        time.sleep(0.05)

    assert job.status == JobStatus.COMPLETED
    assert job.progress == 1.0
    assert job.snapshot is not None


def test_listener_failures_are_logged(caplog):
    manager = JobManager(max_workers=1)
    job = BacktestJob(
        job_id="listener-test",
        created_at=time.time(),
        status=JobStatus.QUEUED,
        progress=0.0,
        status_message="queued",
        overrides=[],
    )
    manager.jobs[job.job_id] = job

    def failing_listener(data):
        del data
        raise RuntimeError("listener failed")

    manager.add_listener(job.job_id, failing_listener)

    with caplog.at_level(logging.ERROR, logger="nifty_quant.application.job_manager"):
        manager._notify_listeners(job)

    assert "Job listener failed" in caplog.text
    manager.executor.shutdown(wait=True)


@pytest.mark.anyio
async def test_web_api_endpoints():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver") as client:
        payload = {
            "strategy": "momentum_12_1",
            "start_date": "2024-01-01",
            "end_date": "2024-03-01",
            "top_k": "5",
            "vol_lookback_days": "30",
        }

        # Unauthenticated requests must be rejected
        unauth_resp = await client.post("/api/backtest/run", json=payload)
        assert unauth_resp.status_code == 401
        unauth_cmp = await client.post("/api/signals/compare", json={"start_date": "2024-01-01"})
        assert unauth_cmp.status_code == 401

        # Register and get auth token
        reg_resp = await client.post("/auth/register", json={
            "email": "runner@example.com",
            "username": "runner",
            "password": "password123",
        })
        assert reg_resp.status_code == 201
        token = reg_resp.json()["access_token"]
        headers = {"Authorization": f"Bearer {token}"}

        # Invalid strategy / execution_timing / bounds must be rejected with 422
        bad_strat = await client.post("/api/backtest/run", json={"strategy": "invalid_strat"}, headers=headers)
        assert bad_strat.status_code == 422

        bad_timing = await client.post("/api/backtest/run", json={"execution_timing": "bad_mode"}, headers=headers)
        assert bad_timing.status_code == 422

        bad_date = await client.post("/api/backtest/run", json={"start_date": "not-a-date"}, headers=headers)
        assert bad_date.status_code == 422

        bad_port = await client.post("/api/backtest/run", json={"portfolio": "unknown_port"}, headers=headers)
        assert bad_port.status_code == 422

        bad_bench = await client.post("/api/backtest/run", json={"benchmark": "unknown_bench"}, headers=headers)
        assert bad_bench.status_code == 422

        bad_buf = await client.post(
            "/api/backtest/run", json={"top_k": "10", "buffer_k": "5"}, headers=headers
        )
        assert bad_buf.status_code == 422

        # Authenticated run with Phase 1 + Phase 2 parameters succeeds
        payload.update({
            "portfolio": "risk_parity",
            "benchmark": "equal_weight",
            "buffer_k": "8",
            "min_trade_delta": "0.01",
            "cov_estimator": "ledoit_wolf",
            "rebalance_every": "10",
            "execution_timing": "close",
            "risk_free_rate": "0.065",
        })
        response = await client.post("/api/backtest/run", json=payload, headers=headers)
        assert response.status_code == 200
        assert response.headers.get("x-content-type-options") == "nosniff"
        assert response.headers.get("x-frame-options") == "SAMEORIGIN"
        data = response.json()
        assert "job_id" in data
        assert data["status"] in ("QUEUED", "RUNNING", "COMPLETED")

        job_id = data["job_id"]

        # Wait briefly for completion so mocked prices remain active and verify audit & diagnostics
        deadline = time.time() + 5.0
        status_data = {}
        while time.time() < deadline:
            status_response = await client.get(f"/api/backtest/jobs/{job_id}")
            assert status_response.status_code == 200
            status_data = status_response.json()
            if status_data["status"] in ("COMPLETED", "FAILED"):
                break
            time.sleep(0.05)

        assert status_data["job_id"] == job_id
        assert status_data["status"] == "COMPLETED"
        snap = status_data["snapshot"]
        assert snap["portfolio_method"] == "risk_parity"
        assert snap["metrics"]["risk_free_rate"] == pytest.approx(0.065)
        assert "annualized_turnover" in snap["metrics"]
        assert snap["data_audit"] is not None
        assert snap["data_audit"]["execution_timing"] == "close"
        assert snap["diagnostics"] is not None
        assert snap["diagnostics"]["primary_benchmark"]["name"] == "equal_weight"
        assert "monthly_returns" in snap["diagnostics"]
        assert "attribution" in snap["diagnostics"]

        # Test POST /api/signals/compare (invalid rejected, valid completes)
        bad_cmp = await client.post(
            "/api/signals/compare",
            json={"strategies": ["nonexistent"], "start_date": "2024-01-01"},
            headers=headers,
        )
        assert bad_cmp.status_code == 422

        cmp_resp = await client.post(
            "/api/signals/compare",
            json={"start_date": "2024-01-01", "end_date": "2024-03-01", "sample_every": 10},
            headers=headers,
        )
        assert cmp_resp.status_code == 200
        cmp_job_id = cmp_resp.json()["job_id"]
        cmp_data = {}
        deadline = time.time() + 5.0
        while time.time() < deadline:
            r_cmp = await client.get(f"/api/backtest/jobs/{cmp_job_id}")
            assert r_cmp.status_code == 200
            cmp_data = r_cmp.json()
            if cmp_data["status"] in ("COMPLETED", "FAILED"):
                break
            time.sleep(0.05)

        assert cmp_data["status"] == "COMPLETED"
        assert cmp_data["job_type"] == "signal_compare"
        assert "signal_comparison" in cmp_data
        assert "correlation_matrix" in cmp_data["signal_comparison"]


@pytest.mark.anyio
async def test_job_not_found():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver") as client:
        response = await client.get("/api/backtest/jobs/non-existent-id")
        assert response.status_code == 404


def test_websocket_returns_already_completed_job():
    manager = JobManager.get_instance()
    job = BacktestJob(
        job_id="already-completed",
        created_at=time.time(),
        status=JobStatus.COMPLETED,
        progress=1.0,
        status_message="done",
        overrides=[],
    )
    manager.jobs[job.job_id] = job

    with TestClient(app) as client:
        with client.websocket_connect("/ws/backtest/already-completed") as websocket:
            data = websocket.receive_json()

    assert data["status"] == JobStatus.COMPLETED.value
    assert data["progress"] == 1.0
    manager.jobs.pop(job.job_id, None)


@pytest.mark.anyio
async def test_dashboard_renders_phase1_controls_and_security_headers():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver") as client:
        reg = await client.post(
            "/auth/register",
            json={
                "email": "ui@example.com",
                "username": "uiuser",
                "password": "password123",
            },
        )
        assert reg.status_code == 201
        token = reg.json()["access_token"]

        resp = await client.get("/", headers={"Authorization": f"Bearer {token}"})
        assert resp.status_code == 200
        assert resp.headers.get("x-content-type-options") == "nosniff"
        assert resp.headers.get("x-frame-options") == "SAMEORIGIN"
        html = resp.text
        assert 'name="rebalance_every"' in html
        assert 'name="execution_timing"' in html
        assert 'name="risk_free_rate"' in html
        assert 'name="forecast_horizon"' in html
        assert 'name="portfolio"' in html
        assert 'name="benchmark"' in html
        assert 'name="buffer_k"' in html
        assert 'name="min_trade_delta"' in html
        assert 'name="cov_estimator"' in html
        assert 'id="tabBtn-overview"' in html
        assert 'id="tabBtn-signals"' in html
        assert 'id="tabBtn-attribution"' in html
        assert 'id="compareSignalsBtn"' in html
        assert 'data-async-submit="true"' in html
        assert 'rel="icon"' in html
        assert html.count("(() => {") >= 2

        ico_resp = await client.get("/favicon.ico", follow_redirects=False)
        assert ico_resp.status_code == 307
        assert ico_resp.headers["location"] == "/static/favicon.svg"

        svg_resp = await client.get("/static/favicon.svg")
        assert svg_resp.status_code == 200
        assert "<svg" in svg_resp.text

