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

    def fake_cached_init(self, upstream, cache_dir="data/cache", force_refresh=False, **_kwargs):
        self.upstream = upstream
        self.cache_dir = tmp_path
        self.force_refresh = force_refresh
        self.tail_recheck_seconds = 0
        self._tail_checks = {}
        self.unavailable_symbols = set(_kwargs.get("unavailable_symbols") or ())
        from nifty_quant.infrastructure.data.date_intervals import IntervalRegistry
        from nifty_quant.infrastructure.data.local_price_store import LocalPriceStore
        self.registry = IntervalRegistry(self.cache_dir / "intervals.json")
        self.store = LocalPriceStore(self.cache_dir)

    with (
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
        assert snap["signal_label"] == "MOM SCORE"
        assert snap["signal_format"] == "percent"
        assert snap["total_invested_weight"] + snap["cash_weight"] == pytest.approx(1.0)
        assert snap["metrics"]["risk_free_rate"] == pytest.approx(0.065)
        assert "annualized_turnover" in snap["metrics"]
        assert snap["data_audit"] is not None
        assert snap["data_audit"]["execution_timing"] == "close"
        assert snap["diagnostics"] is not None
        assert snap["diagnostics"]["primary_benchmark"]["name"] == "equal_weight"
        assert "monthly_returns" in snap["diagnostics"]
        assert "attribution" in snap["diagnostics"]

        # Reject invalid vol_measure on low_vol and accept new strategies
        bad_vm = await client.post(
            "/api/backtest/run",
            json={"strategy": "low_vol", "vol_measure": "invalid"},
            headers=headers,
        )
        assert bad_vm.status_code == 422

        mr_resp = await client.post(
            "/api/backtest/run",
            json={
                "strategy": "mean_reversion",
                "portfolio": "inverse_vol",
                "start_date": "2024-01-01",
                "end_date": "2024-03-01",
                "lookback_days": "10",
                "vol_window": "20",
            },
            headers=headers,
        )
        assert mr_resp.status_code == 200

        mf_resp = await client.post(
            "/api/backtest/run",
            json={
                "strategy": "multi_factor",
                "portfolio": "equal_weight",
                "start_date": "2024-01-01",
                "end_date": "2024-03-01",
                "momentum_lookback": "30",
                "reversion_lookback": "5",
                "low_vol_lookback": "30",
            },
            headers=headers,
        )
        assert mf_resp.status_code == 200

        # Signal-tilted temperature validation & submission (including NaN/Inf/bool/float-as-int)
        for bad_temp in ("0.01", "6.0", "not-a-num", "nan", "NaN", "inf", True):
            bad_temp_resp = await client.post(
                "/api/backtest/run",
                json={"portfolio": "signal_tilted", "temperature": bad_temp},
                headers=headers,
            )
            assert bad_temp_resp.status_code == 422

        for bad_payload in (
            {"initial_capital": "nan"},
            {"risk_free_rate": "nan"},
            {"top_k": True},
            {"top_k": 5.5},
            {"strategy": "arima", "ridge_alpha": "nan"},
        ):
            bad_resp = await client.post(
                "/api/backtest/run",
                json=bad_payload,
                headers=headers,
            )
            assert bad_resp.status_code == 422

        st_resp = await client.post(
            "/api/backtest/run",
            json={
                "strategy": "momentum_12_1",
                "portfolio": "signal_tilted",
                "temperature": "1.25",
                "start_date": "2024-01-01",
                "end_date": "2024-03-01",
                "top_k": "5",
                "vol_lookback_days": "30",
            },
            headers=headers,
        )
        assert st_resp.status_code == 200
        st_job_id = st_resp.json()["job_id"]
        st_data = {}
        deadline = time.time() + 5.0
        while time.time() < deadline:
            r_st = await client.get(f"/api/backtest/jobs/{st_job_id}")
            assert r_st.status_code == 200
            st_data = r_st.json()
            if st_data["status"] in ("COMPLETED", "FAILED"):
                break
            time.sleep(0.05)
        assert st_data["status"] == "COMPLETED"
        assert st_data["snapshot"]["portfolio_method"] == "signal_tilted"
        assert st_data["snapshot"]["portfolio_temperature"] == pytest.approx(1.25)
        st_job = JobManager.get_instance().get_job(st_job_id)
        assert st_job is not None and st_job.snapshot is not None
        assert st_job.snapshot.strategy.portfolio.temperature == pytest.approx(1.25)

        # Non-signal_tilted portfolio ignores temperature cleanly without Hydra error
        iv_temp_resp = await client.post(
            "/api/backtest/run",
            json={
                "strategy": "momentum_12_1",
                "portfolio": "inverse_vol",
                "temperature": "1.25",
                "start_date": "2024-01-01",
                "end_date": "2024-03-01",
                "top_k": "5",
                "vol_lookback_days": "30",
            },
            headers=headers,
        )
        assert iv_temp_resp.status_code == 200
        iv_job_id = iv_temp_resp.json()["job_id"]
        iv_data = {}
        deadline = time.time() + 5.0
        while time.time() < deadline:
            r_iv = await client.get(f"/api/backtest/jobs/{iv_job_id}")
            assert r_iv.status_code == 200
            iv_data = r_iv.json()
            if iv_data["status"] in ("COMPLETED", "FAILED"):
                break
            time.sleep(0.05)
        assert iv_data["status"] == "COMPLETED"
        assert iv_data["snapshot"]["portfolio_method"] == "inverse_vol"
        assert iv_data["snapshot"]["portfolio_temperature"] is None

        # Test POST /api/signals/compare (invalid rejected including 0/bool, valid completes)
        for bad_cmp_payload in (
            {"strategies": ["nonexistent"], "start_date": "2024-01-01"},
            {"sample_every": 0, "start_date": "2024-01-01"},
            {"primary_horizon": 0, "start_date": "2024-01-01"},
            {"sample_every": True, "start_date": "2024-01-01"},
        ):
            bad_cmp = await client.post(
                "/api/signals/compare",
                json=bad_cmp_payload,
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
        assert 'name="ridge_alpha"' in html
        assert 'name="vol_measure"' in html
        assert 'id="subwindow-mean_reversion"' in html
        assert 'id="subwindow-multi_factor"' in html
        assert 'placeholder="Off (100% invested)"' in html
        assert 'holding-total-row' in html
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

        # Query-param isolation & disabled hidden subwindows:
        # mean_reversion lookback_days=10 must NOT pollute low_vol/momentum_12_1 (min=20)
        mr_page = await client.get(
            "/?strategy=mean_reversion&lookback_days=10",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert mr_page.status_code == 200
        mr_html = mr_page.text
        import re

        lv_block = re.search(r'id="subwindow-low_vol".*?</div>\s*</div>', mr_html, re.S)
        mr_block = re.search(r'id="subwindow-mean_reversion".*?</div>\s*</div>', mr_html, re.S)
        assert lv_block is not None and mr_block is not None
        assert 'value="252" disabled' in lv_block.group(0)
        assert 'value="10"' not in lv_block.group(0)
        assert 'value="10"' in mr_block.group(0)
        assert "disabled" not in mr_block.group(0)

        # Portfolio temperature subwindow: hidden & disabled for non-signal_tilted, active for signal_tilted
        default_temp_block = re.search(
            r'<div[^>]*id="portfolioSubwindow-signal_tilted"[^>]*>.*?</div>', html, re.S
        )
        assert default_temp_block is not None
        assert 'style="display:none"' in default_temp_block.group(0)
        assert 'name="temperature"' in default_temp_block.group(0)
        assert 'value="0.5" disabled' in default_temp_block.group(0)

        st_page = await client.get(
            "/?portfolio=signal_tilted&temperature=1.25",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert st_page.status_code == 200
        st_temp_block = re.search(
            r'<div[^>]*id="portfolioSubwindow-signal_tilted"[^>]*>.*?</div>', st_page.text, re.S
        )
        assert st_temp_block is not None
        assert 'style="display:none"' not in st_temp_block.group(0)
        assert 'value="1.25"' in st_temp_block.group(0)
        assert "disabled" not in st_temp_block.group(0)

        # Query-param isolation for temperature when non-signal_tilted portfolio is active
        iv_page = await client.get(
            "/?portfolio=inverse_vol&temperature=1.25",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert iv_page.status_code == 200
        iv_temp_block = re.search(
            r'<div[^>]*id="portfolioSubwindow-signal_tilted"[^>]*>.*?</div>', iv_page.text, re.S
        )
        assert iv_temp_block is not None
        assert 'style="display:none"' in iv_temp_block.group(0)
        assert 'value="0.5" disabled' in iv_temp_block.group(0)
        assert 'value="1.25"' not in iv_temp_block.group(0)

        # XSS safety on temperature query param rendering
        xss_page = await client.get(
            '/?portfolio=signal_tilted&temperature="><script>alert(1)</script>',
            headers={"Authorization": f"Bearer {token}"},
        )
        assert xss_page.status_code == 200
        assert "<script>alert(1)</script>" not in xss_page.text

        # Alias portfolio resolution + temperature isolation
        alias_page = await client.get(
            "/?portfolio=inverse_volatility&temperature=1.25",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert alias_page.status_code == 200
        alias_temp_block = re.search(
            r'<div[^>]*id="portfolioSubwindow-signal_tilted"[^>]*>.*?</div>', alias_page.text, re.S
        )
        assert alias_temp_block is not None
        assert 'style="display:none"' in alias_temp_block.group(0)
        assert 'value="0.5" disabled' in alias_temp_block.group(0)


def test_query_values_handles_none_temperature_default():
    from types import SimpleNamespace
    from nifty_quant.web.app import _query_values

    fake_req = SimpleNamespace(query_params={"portfolio": "signal_tilted"})
    vals = _query_values(fake_req, {"portfolio": {"method": "inverse_vol", "temperature": None}})
    assert vals["portfolio"] == "signal_tilted"
    assert vals["temperature"] == 0.5


@pytest.mark.anyio
async def test_dashboard_js_portfolio_temperature_toggle_and_payload_in_node():
    import json
    import shutil
    import subprocess
    from bs4 import BeautifulSoup

    if shutil.which("node") is None:
        pytest.skip("node binary not available")

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver") as client:
        reg = await client.post(
            "/auth/register",
            json={"email": "jsdom@example.com", "username": "jsdomuser", "password": "password123"},
        )
        assert reg.status_code == 201
        token = reg.json()["access_token"]
        resp = await client.get("/", headers={"Authorization": f"Bearer {token}"})
        assert resp.status_code == 200

    soup = BeautifulSoup(resp.text, "html.parser")
    scripts = [s.string for s in soup.find_all("script") if s.string and "updatePortfolioSubwindow" in s.string]
    assert len(scripts) == 1
    form = soup.find("form", id="backtestForm")
    controls = []
    for el in form.find_all(["input", "select"]):
        sw = el.find_parent(class_="strat-fields")
        psw = el.find_parent(class_="portfolio-fields")
        val = el.get("value", "")
        if el.name == "select":
            sel_opt = el.find("option", selected=True) or el.find("option")
            val = sel_opt.get("value", "") if sel_opt else ""
        controls.append({
            "tag": el.name,
            "id": el.get("id"),
            "name": el.get("name"),
            "type": el.get("type"),
            "value": val,
            "min": el.get("min"),
            "max": el.get("max"),
            "disabled": el.has_attr("disabled"),
            "strat_sw": sw.get("id") if sw else None,
            "strat_sw_display": "none" if (sw and "display:none" in (sw.get("style") or "")) else "block",
            "port_sw": psw.get("id") if psw else None,
            "port_sw_display": "none" if (psw and "display:none" in (psw.get("style") or "")) else "block",
        })

    node_script = r"""
const fs = require('fs');
const { script, controls } = JSON.parse(fs.readFileSync(0, 'utf8'));
const byId = new Map();
const makeClassList = () => {
  const s = new Set();
  return {
    add: (...c) => c.forEach(x => s.add(x)),
    remove: (...c) => c.forEach(x => s.delete(x)),
    toggle: (c, f) => { if (f === undefined) { s.has(c) ? s.delete(c) : s.add(c); } else if (f) s.add(c); else s.delete(c); },
    contains: c => s.has(c),
  };
};
function makeNode(tag, id) {
  const listeners = {};
  const node = {
    tagName: tag.toUpperCase(), id: id || '', style: {}, dataset: {}, classList: makeClassList(),
    children: [], textContent: '', value: '', disabled: false, checked: true, attributes: {},
    addEventListener(ev, fn) { (listeners[ev] ||= []).push(fn); },
    dispatchEvent(ev) { (listeners[ev.type] || []).forEach(fn => fn(ev)); },
    setAttribute(k, v) { this.attributes[k] = String(v); },
    appendChild(c) { this.children.push(c); return c; },
    replaceChildren(...cs) { this.children.length = 0; this.children.push(...cs); },
    scrollIntoView() {},
    getBoundingClientRect() { return { left: 0, top: 0, width: 1000, height: 300 }; },
    querySelectorAll(sel) {
      if (sel === 'input, select') return this._descendants || [];
      if (sel === 'input[name], select[name]') return allControlNodes.filter(n => n.name);
      return [];
    },
    closest(sel) {
      for (const p of sel.split(',').map(x => x.trim())) {
        if (p === '.strat-fields' && this._stratSw) return this._stratSw;
        if (p === '.portfolio-fields' && this._portSw) return this._portSw;
      }
      return null;
    },
  };
  if (id) byId.set(id, node);
  return node;
}
const stratSws = new Map(), portSws = new Map(), allControlNodes = [];
const form = makeNode('form', 'backtestForm');
for (const c of controls) {
  const el = makeNode(c.tag, c.id);
  Object.assign(el, { name: c.name, type: c.type, value: c.value, min: c.min, max: c.max, disabled: c.disabled });
  if (c.strat_sw) {
    if (!stratSws.has(c.strat_sw)) { const sw = makeNode('div', c.strat_sw); sw.style.display = c.strat_sw_display; sw._descendants = []; stratSws.set(c.strat_sw, sw); }
    stratSws.get(c.strat_sw)._descendants.push(el); el._stratSw = stratSws.get(c.strat_sw);
  }
  if (c.port_sw) {
    if (!portSws.has(c.port_sw)) { const sw = makeNode('div', c.port_sw); sw.style.display = c.port_sw_display; sw._descendants = []; portSws.set(c.port_sw, sw); }
    portSws.get(c.port_sw)._descendants.push(el); el._portSw = portSws.get(c.port_sw);
  }
  allControlNodes.push(el);
}
const fetchCalls = [];
const wsInstances = [];
const doc = {
  getElementById: id => byId.get(id) || makeNode('div', id),
  querySelectorAll: sel => sel === '.strat-fields' ? Array.from(stratSws.values()) : (sel === '.portfolio-fields' ? Array.from(portSws.values()) : []),
  createElement: tag => makeNode(tag),
  createElementNS: (ns, tag) => makeNode(tag),
};
const win = { location: { protocol: 'http:', host: 'testserver' } };
const fetchMock = async (url, opts) => {
  fetchCalls.push({ url, body: JSON.parse(opts.body) });
  return { ok: true, status: 200, json: async () => ({ job_id: 'j1' }) };
};
class WsMock { constructor(u) { this.url = u; wsInstances.push(this); } close() {} }
new Function('document', 'window', 'fetch', 'WebSocket', script)(doc, win, fetchMock, WsMock);

(async () => {
  const portSelect = byId.get('portfolioSelect');
  const tempSw = portSws.get('portfolioSubwindow-signal_tilted');
  const tempInput = allControlNodes.find(n => n.name === 'temperature');
  if (tempSw.style.display !== 'none' || !tempInput.disabled) process.exit(2);

  portSelect.value = 'signal_tilted';
  portSelect.dispatchEvent({ type: 'change', target: portSelect });
  if (tempSw.style.display !== 'block' || tempInput.disabled) process.exit(3);

  tempInput.value = '1.25';
  form.dispatchEvent({ type: 'submit', preventDefault() {} });
  await new Promise(r => setTimeout(r, 10));
  if (fetchCalls[0].body.portfolio !== 'signal_tilted' || fetchCalls[0].body.temperature !== '1.25') process.exit(4);

  // Verify legend displays temperature on completion
  wsInstances[0].onmessage({
    data: JSON.stringify({
      status: 'COMPLETED', progress: 1.0, status_message: 'ok',
      snapshot: {
        strategy_name: 'multi_factor', portfolio_method: 'signal_tilted', portfolio_temperature: 1.25,
        signal_label: 'COMPOSITE', signal_format: 'decimal', total_invested_weight: 1.0, cash_weight: 0.0,
        equity_end: 1000000, start_date: '2024-01-01', end_date: '2024-03-01',
        chart_points: [{ date: '2024-01-01', value: 1000000 }], holdings: [],
        metrics: { total_return: 0, annual_return: 0, volatility_annual: 0, sharpe_ratio: 0, sortino_ratio: 0, max_drawdown: 0, calmar_ratio: 0, risk_free_rate: 0.065, annualized_turnover: 0, days_traded: 1 },
        data_audit: null, signal_diagnostics: null, diagnostics: null,
      },
    }),
  });
  if (!byId.get('legendStrategyLabel').textContent.includes('T=1.25')) process.exit(5);

  // Out-of-range temperature followed by switching back to inverse_vol must disable & omit temperature
  tempInput.value = '0.01';
  portSelect.value = 'inverse_vol';
  portSelect.dispatchEvent({ type: 'change', target: portSelect });
  if (tempSw.style.display !== 'none' || !tempInput.disabled) process.exit(6);
  const blocked = allControlNodes.filter(n => !n.disabled && n.type === 'number' && n.value !== '' && ((n.min && Number(n.value) < Number(n.min)) || (n.max && Number(n.value) > Number(n.max))));
  if (blocked.length > 0) process.exit(7);

  form.dispatchEvent({ type: 'submit', preventDefault() {} });
  await new Promise(r => setTimeout(r, 10));
  if (fetchCalls[1].body.portfolio !== 'inverse_vol' || 'temperature' in fetchCalls[1].body) process.exit(8);
})();
"""
    proc = subprocess.run(
        ["node", "-e", node_script],
        input=json.dumps({"script": scripts[0], "controls": controls}),
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, f"Node DOM test failed (rc={proc.returncode}): {proc.stderr}"

