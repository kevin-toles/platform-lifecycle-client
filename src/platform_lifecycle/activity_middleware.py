"""A service reports its own real inbound requests to the lifecycle daemon (ETDI-1.0 BEH-12.06 step 1, v0.210).

Direct-port callers (a script calling COS :8083 straight, a curl to the validator) do not use the lifecycle client, so
their traffic reached HWC only as an open TCP connection seen by lsof once a minute — and back-to-back requests on a
pooled connection looked like one request open for 600 s, then "stuck" (COS stopped mid-run, 2026-11-28 09:14:15Z).
Here the service itself says it is in use:

* every request except the service's manifest ``health_path`` / ``ready_path`` and ``/metrics`` (probes) is activity;
* at most one report per ``interval`` (30 s), sent by ONE reporter thread fed by a one-slot queue — a report offered
  while one is pending is dropped, so a slow or unreachable daemon never delays or fails a request, never queues work
  and never adds threads (the 2026-11-28 panic: a thread per report reached 2,781 threads);
* while a request stays open and is younger than ``max_request_secs`` the reporter keeps reporting every ``interval``;
  past that it is treated as stuck and reported no more;
* reports are ``POST {PLATFORM_LIFECYCLE_URL}/activity/{service}?source=self``; ``source=self`` tells the shim this
  service self-reports, so it drops its lsof open-connection rule for it (BEH-12.06 step 2).
"""
from __future__ import annotations

import itertools
import os
import queue
import threading
import time
from collections.abc import Callable

import httpx

LIFECYCLE_URL = os.environ.get("PLATFORM_LIFECYCLE_URL", "http://127.0.0.1:8079")
METRICS_PATH = "/metrics"
REPORT_INTERVAL_SECS = 30.0
DEFAULT_MAX_REQUEST_SECS = 600.0      # the shim's DEFAULT_MAX_REQUEST_SECS


class ActivityReporter:
    """Throttled, bounded activity reports for one service. ``start=False`` runs no thread: tests call ``drain``/``tick``."""

    def __init__(
        self,
        service: str,
        post: Callable[[str], None] | None = None,
        interval: float = REPORT_INTERVAL_SECS,
        max_request_secs: float = DEFAULT_MAX_REQUEST_SECS,
        clock: Callable[[], float] = time.monotonic,
        start: bool = True,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.service, self.interval, self.max_request_secs, self._clock = service, interval, max_request_secs, clock
        self._post = post or self._http_post
        self._transport = transport
        self._http: httpx.Client | None = None
        self._queue: queue.Queue[None] = queue.Queue(maxsize=1)
        self._lock = threading.Lock()
        self._last_offer = -float("inf")
        self._open: dict[int, float] = {}
        self._ids = itertools.count()
        self.dropped = 0
        if start:
            threading.Thread(target=self._run, name=f"activity-reporter-{service}", daemon=True).start()

    @property
    def pending(self) -> int:
        return self._queue.qsize()

    def request_started(self) -> int:
        token = next(self._ids)
        with self._lock:
            self._open[token] = self._clock()
        self._offer()
        return token

    def request_finished(self, token: int) -> None:
        with self._lock:
            self._open.pop(token, None)

    def tick(self) -> None:
        """Report again while a request is open and younger than max_request_secs."""
        now = self._clock()
        with self._lock:
            live = any(now - since < self.max_request_secs for since in self._open.values())
        if live:
            self._offer()

    def drain(self) -> None:
        """Send the pending report, if any, on the caller's thread (``start=False``)."""
        try:
            self._queue.get_nowait()
        except queue.Empty:
            return
        self._send()

    def _offer(self) -> None:
        now = self._clock()
        with self._lock:
            if now - self._last_offer < self.interval:
                return
            self._last_offer = now
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            self.dropped += 1

    def _send(self) -> None:
        try:
            self._post(self.service)
        except Exception:
            pass                                    # daemon errors never reach a request

    def _http_post(self, service: str) -> None:
        if self._http is None:                      # explicit transport: never through the installed client policy
            self._http = httpx.Client(timeout=2.0, transport=self._transport or httpx.HTTPTransport())
        self._http.post(f"{LIFECYCLE_URL}/activity/{service}?source=self")

    def _run(self) -> None:
        while True:
            try:
                self._queue.get(timeout=max(self.interval, 1.0))
            except queue.Empty:
                self.tick()
                continue
            self._send()


class ActivityMiddleware:
    """Pure ASGI: an HTTP request outside ``probe_paths`` is reported as activity while it runs."""

    def __init__(self, app, reporter: ActivityReporter, probe_paths: frozenset[str]) -> None:
        self.app, self.reporter, self.probe_paths = app, reporter, probe_paths

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope.get("path") in self.probe_paths:
            await self.app(scope, receive, send)
            return
        token = self.reporter.request_started()
        try:
            await self.app(scope, receive, send)
        finally:
            self.reporter.request_finished(token)


_INSTALLED: dict = {}


def installed_reporter() -> ActivityReporter | None:
    return _INSTALLED.get("reporter")


def install_server_side(service: str, manifest_services: dict, report: Callable[[str], None] | None = None) -> None:
    """Wrap every Starlette/FastAPI app's middleware stack (built at its first request, so the app may be created after
    this call) in ``ActivityMiddleware`` for ``service``. Idempotent; ``uninstall_server_side`` restores."""
    if _INSTALLED:
        return
    try:
        from starlette.applications import Starlette
    except ImportError:                             # not a Starlette service: nothing to wire
        return
    cfg = manifest_services.get(service, {})
    probes = frozenset(p for p in (cfg.get("health_path", "/health"), cfg.get("ready_path"), METRICS_PATH) if p)
    reporter = ActivityReporter(service, post=report,
                                max_request_secs=float(cfg.get("max_request_secs", DEFAULT_MAX_REQUEST_SECS)))
    original = Starlette.build_middleware_stack

    def build_middleware_stack(self):
        return ActivityMiddleware(original(self), reporter, probes)

    Starlette.build_middleware_stack = build_middleware_stack
    _INSTALLED.update(reporter=reporter, original=original, cls=Starlette)


def uninstall_server_side() -> None:
    if _INSTALLED:
        _INSTALLED["cls"].build_middleware_stack = _INSTALLED["original"]
        _INSTALLED.clear()
