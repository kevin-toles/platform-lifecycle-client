"""ETDI-1.0 BEH-12.06 step 1 (v0.210, WBS .1591 RED / .1592 GREEN, AC-.384): a service reports its own real inbound
requests to the lifecycle daemon.

Design: "an ASGI middleware in `platform-lifecycle-client` … posts `POST ${PLATFORM_LIFECYCLE_URL}/activity/{self}`
(:8079) for every request except the service's `health_path`, `ready_path` plus `/metrics`, at most once per 30 s, from
one bounded reporter thread; while a request stays open plus younger than `max_request_secs` it keeps reporting every
30 s". Fail/Recovery: "the lifecycle daemon :8079 is unreachable → the request is served unchanged plus that report is
dropped; the single bounded reporter never queues more than its one pending report".
SC-12.06.02.A: health, ready plus metrics requests post no activity. SC-12.06.03.A: an unreachable daemon never delays or
fails a request; at most one report pending.

No real daemon is contacted: every reporter gets a stand-in post function.
"""
from __future__ import annotations

import threading
import time

import httpx
import pytest
from starlette.applications import Starlette
from starlette.responses import PlainTextResponse
from starlette.routing import Route

from platform_lifecycle import install, uninstall
from platform_lifecycle.activity_middleware import ActivityMiddleware, ActivityReporter

PROBES = frozenset({"/health", "/ready", "/metrics"})


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def _app(gate: threading.Event | None = None) -> Starlette:
    async def ok(request):
        return PlainTextResponse("ok")

    async def slow(request):
        while gate is not None and not gate.is_set():
            import asyncio
            await asyncio.sleep(0.01)
        return PlainTextResponse("done")

    return Starlette(routes=[Route(p, ok, methods=["GET", "POST"]) for p in ("/health", "/ready", "/metrics", "/api/v1/x")]
                     + [Route("/slow", slow)])


def _client(asgi) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=asgi), base_url="http://cos")


async def test_probe_paths_post_no_activity_and_a_real_request_posts_one() -> None:
    posted: list[str] = []
    reporter = ActivityReporter("code-orchestrator", post=posted.append, clock=Clock(), start=False)
    async with _client(ActivityMiddleware(_app(), reporter, PROBES)) as c:
        for path in ("/health", "/ready", "/metrics"):
            assert (await c.get(path)).status_code == 200
        reporter.drain()
        assert posted == []                                              # SC-12.06.02.A
        assert (await c.post("/api/v1/x")).text == "ok"
    reporter.drain()
    assert posted == ["code-orchestrator"]


async def test_real_requests_post_at_most_once_per_30_s() -> None:
    clock, posted = Clock(), []
    reporter = ActivityReporter("code-orchestrator", post=posted.append, clock=clock, start=False)
    async with _client(ActivityMiddleware(_app(), reporter, PROBES)) as c:
        for _ in range(100):
            await c.post("/api/v1/x")
            reporter.drain()
            clock.now += 0.25                                            # 100 requests in 25 s
        assert len(posted) == 1
        clock.now += 5.0
        await c.post("/api/v1/x")
        reporter.drain()
    assert len(posted) == 2


def test_an_open_request_keeps_reporting_every_30_s_until_max_request_secs() -> None:
    clock, posted = Clock(), []
    reporter = ActivityReporter("code-orchestrator", post=posted.append, clock=clock, max_request_secs=100.0, start=False)
    token = reporter.request_started()
    reporter.drain()
    assert len(posted) == 1                                              # the request itself
    for _ in range(6):                                                   # 180 s open, a tick every 30 s
        clock.now += 30.0
        reporter.tick()
        reporter.drain()
    assert len(posted) == 1 + 3                                          # +30, +60, +90; not past 100 s (stuck)
    reporter.request_finished(token)
    clock.now += 30.0
    reporter.tick()
    reporter.drain()
    assert len(posted) == 4                                              # nothing open → nothing reported


def test_a_finished_request_stops_the_reports() -> None:
    clock, posted = Clock(), []
    reporter = ActivityReporter("code-orchestrator", post=posted.append, clock=clock, start=False)
    reporter.request_finished(reporter.request_started())
    reporter.drain()
    for _ in range(4):
        clock.now += 30.0
        reporter.tick()
        reporter.drain()
    assert len(posted) == 1


async def test_an_unreachable_daemon_never_delays_or_fails_a_request_and_one_report_at_most_is_pending() -> None:
    hung, threads_before = threading.Event(), threading.active_count()

    def post(service: str) -> None:                                      # a daemon that never answers
        hung.wait(10)

    reporter = ActivityReporter("code-orchestrator", post=post, interval=0.0)
    try:
        async with _client(ActivityMiddleware(_app(), reporter, PROBES)) as c:
            started = time.perf_counter()
            for _ in range(300):
                assert (await c.post("/api/v1/x")).text == "ok"         # served unchanged
                assert reporter.pending <= 1
            assert time.perf_counter() - started < 5.0
        assert reporter.dropped > 0
        assert threading.active_count() - threads_before <= 1            # one bounded reporter thread
    finally:
        hung.set()


async def test_a_post_that_raises_is_swallowed() -> None:
    def post(service: str) -> None:
        raise httpx.ConnectError("refused")

    reporter = ActivityReporter("code-orchestrator", post=post, clock=Clock(), start=False)
    async with _client(ActivityMiddleware(_app(), reporter, PROBES)) as c:
        assert (await c.post("/api/v1/x")).status_code == 200
    reporter.drain()                                                     # no exception escapes


def test_the_default_post_names_the_service_and_marks_the_report_as_self(monkeypatch) -> None:
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        return httpx.Response(200)

    reporter = ActivityReporter("code-orchestrator", clock=Clock(), start=False,
                                transport=httpx.MockTransport(handler))
    reporter.request_finished(reporter.request_started())
    reporter.drain()
    assert seen == ["http://127.0.0.1:8079/activity/code-orchestrator?source=self"]


@pytest.fixture
def manifest(tmp_path):
    path = tmp_path / "services.toml"
    path.write_text('[services.code-orchestrator]\nport = 8083\nready_path = "/ready"\nmax_request_secs = 900\n'
                    '[services.audit-service]\nport = 8084\n')
    return str(path)


async def test_install_wires_the_middleware_into_the_services_app(manifest) -> None:
    posted: list[str] = []
    try:
        install(service="code-orchestrator", manifest_path=manifest, force=True, report=posted.append)
        async with _client(_app()) as c:                                 # an app built after install
            await c.get("/health")
            await c.get("/ready")
            await c.post("/api/v1/x")
        from platform_lifecycle.activity_middleware import installed_reporter
        reporter = installed_reporter()
        assert reporter.max_request_secs == 900.0
        deadline = time.time() + 2
        while not posted and time.time() < deadline:
            time.sleep(0.01)
        assert posted == ["code-orchestrator"]
    finally:
        uninstall()
    async with _client(_app()) as c:                                     # uninstall restores plain apps
        await c.post("/api/v1/x")
    assert posted == ["code-orchestrator"]


async def test_install_without_force_under_pytest_wires_nothing(manifest) -> None:
    posted: list[str] = []
    install(service="code-orchestrator", manifest_path=manifest, report=posted.append)
    try:
        async with _client(_app()) as c:
            await c.post("/api/v1/x")
        time.sleep(0.05)
        assert posted == []
    finally:
        uninstall()


# ── 2026-11-30: the middleware never wrapped a FastAPI app ──────────────────────────────────────────────────────────
# FastAPI defines its own build_middleware_stack (it does not call Starlette's), so patching only
# Starlette.build_middleware_stack left every FastAPI service — COS, audit-service, CMS, ai-agents, llm-gateway, amve,
# all on FastAPI 0.141.1 — without ActivityMiddleware: none self-reported, and HWC stopped COS 400 s into a request
# (23:11:19Z, book 151 of COS step 6).


def _fastapi_app():
    from fastapi import FastAPI

    app = FastAPI()

    @app.get("/health")
    @app.get("/ready")
    async def probe():
        return {"ok": True}

    @app.post("/api/v1/x")
    async def work():
        return {"ok": True}

    return app


def _wait_for(posted: list, n: int) -> None:
    deadline = time.time() + 2
    while len(posted) < n and time.time() < deadline:
        time.sleep(0.01)


async def test_install_wires_the_middleware_into_a_fastapi_app(manifest) -> None:
    posted: list[str] = []
    try:
        install(service="code-orchestrator", manifest_path=manifest, force=True, report=posted.append)
        async with _client(_fastapi_app()) as c:
            await c.get("/health")
            await c.get("/ready")
            await c.post("/api/v1/x")
        _wait_for(posted, 1)
        assert posted == ["code-orchestrator"]
    finally:
        uninstall()
    async with _client(_fastapi_app()) as c:                              # uninstall restores plain FastAPI apps
        await c.post("/api/v1/x")
    time.sleep(0.05)
    assert posted == ["code-orchestrator"]


async def test_install_wires_a_fastapi_app_built_before_install(manifest) -> None:
    posted: list[str] = []
    app = _fastapi_app()                                                  # services build their app at import time
    try:
        install(service="code-orchestrator", manifest_path=manifest, force=True, report=posted.append)
        async with _client(app) as c:                                     # the stack is built on the first request
            await c.post("/api/v1/x")
        _wait_for(posted, 1)
        assert posted == ["code-orchestrator"]
    finally:
        uninstall()


def test_a_long_request_reports_its_finish() -> None:
    """Design: "open request finished — idle clock restarts now". A request open longer than the report interval has
    its last report up to an interval before it ends; its finish is reported too (throttled like every report), so the
    daemon's idle clock counts from the end of the work, not from its last in-flight report."""
    clock, posted = Clock(), []
    reporter = ActivityReporter("code-orchestrator", post=posted.append, clock=clock, max_request_secs=600.0, start=False)
    token = reporter.request_started()
    reporter.drain()
    for _ in range(3):                                                   # open 90 s: reports at +30, +60, +90
        clock.now += 30.0
        reporter.tick()
        reporter.drain()
    assert len(posted) == 4
    clock.now += 10.0
    reporter.request_finished(token)                                     # finishes at +100, 10 s after the last report
    reporter.drain()
    clock.now += 20.0                                                    # the interval since +90 has passed
    reporter.tick()
    reporter.drain()
    assert len(posted) == 5, "the finish of a long request is reported"
    for _ in range(3):
        clock.now += 30.0
        reporter.tick()
        reporter.drain()
    assert len(posted) == 5, "once: nothing is open after it"
