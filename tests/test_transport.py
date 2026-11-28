"""Option A shared client (Audit-2026-08 mcp-gateway GAP-MCP-005).

RED state: package does not exist — service-to-service calls never report
activity and a Cold target stays down ("connection refused").
"""
from __future__ import annotations

import time

import httpx
import pytest

from platform_lifecycle import AsyncLifecycleTransport, LifecycleTransport, install, load_port_map, uninstall

PORTS = {8083: "code-orchestrator", 8085: "inference-service-cpp", 8080: "llm-gateway"}


class Recorder:
    def __init__(self, ready: bool = True) -> None:
        self.activity: list[str] = []
        self.ensure: list[tuple[str, float]] = []
        self.ready = ready

    def report(self, service: str) -> None:
        self.activity.append(service)

    def ensure_ready(self, service: str, timeout: float) -> bool:
        self.ensure.append((service, timeout))
        return self.ready


def _inner(fail_first_n: int = 0):
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] <= fail_first_n:
            raise httpx.ConnectError("refused", request=request)
        return httpx.Response(200, json={"ok": True, "url": str(request.url)})

    return httpx.MockTransport(handler), calls


def _async_transport(rec: Recorder, inner, service: str | None = None) -> AsyncLifecycleTransport:
    return AsyncLifecycleTransport(
        inner=inner, port_map=PORTS, self_service=service,
        report_activity=rec.report, ensure_ready=rec.ensure_ready, activity_interval=30.0,
    )


async def test_non_platform_hosts_pass_through_untouched():
    rec = Recorder(); inner, _ = _inner()
    async with httpx.AsyncClient(transport=_async_transport(rec, inner)) as c:
        r = await c.get("https://api.example.com/x")
    assert r.status_code == 200 and rec.activity == [] and rec.ensure == []


async def test_platform_call_reports_activity_at_most_once_per_interval():
    rec = Recorder(); inner, _ = _inner()
    async with httpx.AsyncClient(transport=_async_transport(rec, inner)) as c:
        for _ in range(5):
            await c.post("http://localhost:8083/api/v1/topics", json={})
    assert rec.activity == ["code-orchestrator"]


async def test_cold_target_is_started_via_lifecycle_daemon_then_retried():
    rec = Recorder(ready=True); inner, calls = _inner(fail_first_n=1)
    async with httpx.AsyncClient(transport=_async_transport(rec, inner)) as c:
        r = await c.post("http://127.0.0.1:8085/v1/chat/completions", json={"m": 1})
    assert r.status_code == 200
    assert [s for s, _ in rec.ensure] == ["inference-service-cpp"]
    assert calls["n"] == 2


async def test_not_ready_raises_the_original_connect_error():
    rec = Recorder(ready=False); inner, calls = _inner(fail_first_n=5)
    async with httpx.AsyncClient(transport=_async_transport(rec, inner)) as c:
        with pytest.raises(httpx.ConnectError):
            await c.get("http://localhost:8083/health")
    assert calls["n"] == 1, "no retry when the daemon could not make the target ready"


async def test_self_calls_and_unknown_ports_are_not_lifecycle_managed():
    rec = Recorder(); inner, _ = _inner()
    async with httpx.AsyncClient(transport=_async_transport(rec, inner, service="code-orchestrator")) as c:
        await c.get("http://localhost:8083/health")
        await c.get("http://localhost:8079/status")
        await c.get("http://localhost:9999/x")
    assert rec.activity == [] and rec.ensure == []


def test_sync_transport_starts_cold_target_and_retries():
    rec = Recorder(ready=True); inner, calls = _inner(fail_first_n=1)
    t = LifecycleTransport(inner=inner, port_map=PORTS, report_activity=rec.report,
                           ensure_ready=rec.ensure_ready, activity_interval=30.0)
    with httpx.Client(transport=t) as c:
        assert c.get("http://localhost:8080/health").status_code == 200
    assert [s for s, _ in rec.ensure] == ["llm-gateway"] and calls["n"] == 2


def test_install_sets_default_transport_and_respects_explicit_ones(tmp_path):
    manifest = tmp_path / "services.toml"
    manifest.write_text('[services.code-orchestrator]\nport = 8083\ntier = "warm"\nruntime = "native"\nspawn = "x"\n')
    try:
        install(service="ai-agents", manifest_path=str(manifest), force=True)
        install(service="ai-agents", manifest_path=str(manifest), force=True)  # idempotent
        assert isinstance(httpx.AsyncClient()._transport, AsyncLifecycleTransport)
        assert isinstance(httpx.Client()._transport, LifecycleTransport)
        explicit = httpx.MockTransport(lambda r: httpx.Response(204))
        assert httpx.AsyncClient(transport=explicit)._transport is explicit
    finally:
        uninstall()
    assert not isinstance(httpx.AsyncClient()._transport, AsyncLifecycleTransport)


def test_port_map_is_read_from_the_manifest(tmp_path):
    manifest = tmp_path / "services.toml"
    manifest.write_text(
        '[services.code-orchestrator]\nport = 8083\n\n[services.semantic-search]\nport = 8081\n'
    )
    assert load_port_map(str(manifest)) == {8083: "code-orchestrator", 8081: "semantic-search"}


def test_install_is_a_no_op_under_pytest_unless_forced(tmp_path):
    """Service test suites import src.main; a real lifecycle client there could
    make the daemon start real services mid-test (memory hazard, PLAT-REAUDIT-04)."""
    manifest = tmp_path / "services.toml"
    manifest.write_text('[services.code-orchestrator]\nport = 8083\n')
    try:
        install(service="ai-agents", manifest_path=str(manifest))
        assert not isinstance(httpx.AsyncClient()._transport, AsyncLifecycleTransport)
    finally:
        uninstall()


# ── Real HTTP to the daemon (no mocks): the helpers must actually send ─────────

import http.server
import threading


class _Daemon(http.server.BaseHTTPRequestHandler):
    paths: list[str] = []

    def do_POST(self):  # noqa: N802
        type(self).paths.append(self.path)
        body = b'{"ready": true}'
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture()
def daemon(monkeypatch):
    import platform_lifecycle

    _Daemon.paths = []
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Daemon)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(platform_lifecycle, "LIFECYCLE_URL", f"http://127.0.0.1:{server.server_port}")
    yield _Daemon.paths
    server.shutdown()


def test_ensure_ready_posts_wait_request_to_daemon(daemon):
    from platform_lifecycle import _ensure_ready

    assert _ensure_ready("struct-analyzer", 30) is True
    assert daemon == ["/activity/struct-analyzer?wait=true&timeout_secs=30"]


def test_report_activity_posts_to_daemon(daemon):
    import time

    from platform_lifecycle import _report_activity

    _report_activity("code-orchestrator")
    deadline = time.monotonic() + 3
    while not daemon and time.monotonic() < deadline:
        time.sleep(0.02)
    assert daemon == ["/activity/code-orchestrator"]


# ── Probes are passive (request-driven lifecycle) ──────────────────────────────
# A health/readiness/discovery probe is not a request: it must neither start a
# stopped target nor count as activity (observed 2026-10-11: llm-gateway's init
# model discovery against :8085 cold-started llama-server, ~5 GB wired).

PROBES = {8085: frozenset({"/health", "/ready"})}


@pytest.mark.parametrize("path", ["/health", "/ready"])
def test_manifest_probe_paths_are_passive(path):
    rec = Recorder(); inner, _ = _inner(fail_first_n=1)
    transport = LifecycleTransport(
        inner=inner, port_map=PORTS, probe_paths=PROBES,
        report_activity=rec.report, ensure_ready=rec.ensure_ready,
    )
    with httpx.Client(transport=transport) as c, pytest.raises(httpx.ConnectError):
        c.get(f"http://127.0.0.1:8085{path}")
    assert rec.activity == [] and rec.ensure == []


async def test_explicit_passive_extension_is_passive():
    rec = Recorder(); inner, _ = _inner(fail_first_n=1)
    transport = AsyncLifecycleTransport(
        inner=inner, port_map=PORTS, probe_paths=PROBES,
        report_activity=rec.report, ensure_ready=rec.ensure_ready,
    )
    async with httpx.AsyncClient(transport=transport) as c:
        with pytest.raises(httpx.ConnectError):
            await c.get("http://127.0.0.1:8085/v1/models", extensions={"platform_lifecycle": "passive"})
    assert rec.activity == [] and rec.ensure == []


def test_load_probe_paths_reads_health_and_ready_paths(tmp_path):
    from platform_lifecycle import load_probe_paths

    manifest = tmp_path / "services.toml"
    manifest.write_text(
        '[services.inference-service-cpp]\nport = 8085\nready_path = "/ready"\n'
        '[services.amve]\nport = 8092\nhealth_path = "/v1/health"\n'
    )
    assert load_probe_paths(str(manifest)) == {
        8085: frozenset({"/health", "/ready"}),
        8092: frozenset({"/v1/health"}),
    }


async def test_passive_scope_makes_every_request_inside_it_passive():
    from platform_lifecycle import passive

    rec = Recorder(); inner, _ = _inner(fail_first_n=1)
    transport = AsyncLifecycleTransport(
        inner=inner, port_map=PORTS, report_activity=rec.report, ensure_ready=rec.ensure_ready,
    )
    async with httpx.AsyncClient(transport=transport) as c:
        with passive():
            with pytest.raises(httpx.ConnectError):
                await c.get("http://127.0.0.1:8085/v1/models")
        assert rec.activity == [] and rec.ensure == []
        r = await c.get("http://127.0.0.1:8085/v1/models")  # outside the scope: active again
    assert r.status_code == 200 and rec.activity == ["inference-service-cpp"]


def test_installed_clients_resolve_daemon_hooks_at_call_time(tmp_path, monkeypatch):
    """Hooks are looked up per call, so patching them never leaks to the real
    daemon (2026-10-11: import-time default binding sent a test's ensure-ready
    to the live daemon)."""
    import platform_lifecycle

    manifest = tmp_path / "services.toml"
    manifest.write_text('[services.inference-service-cpp]\nport = 1\n')
    ensured = []
    monkeypatch.setattr(platform_lifecycle, "_ensure_ready", lambda s, t: ensured.append(s) or False)
    monkeypatch.setattr(platform_lifecycle, "_report_activity", lambda s: None)
    install(service="llm-gateway", manifest_path=str(manifest), force=True)
    try:
        with httpx.Client() as c, pytest.raises(httpx.ConnectError):
            c.get("http://127.0.0.1:1/v1/models")
    finally:
        uninstall()
    assert ensured == ["inference-service-cpp"]
