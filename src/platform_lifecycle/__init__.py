"""Option A lifecycle client — service-to-service calls under H/W/C.

The Rust lifecycle daemon (``:8079``) is the single spawn authority. Platform
services install this client once at startup; every ``httpx`` client created
without an explicit transport then:

* reports activity for platform targets (``POST /activity/{svc}``) at most once
  per ``activity_interval`` per target, so the daemon's idle clock sees real use;
* on ``ConnectError`` to a platform target, asks the daemon to make it ready
  (``POST /activity/{svc}?wait=true``) and retries the request once.

Only ``localhost`` / ``127.0.0.1`` requests to ports listed in
``mcp-gateway/config/services.toml`` are affected; the daemon's own port and a
service's calls to itself pass straight through.

Probes are passive — they neither start a target nor count as its activity
(request-driven lifecycle): requests to a target's manifest ``health_path`` /
``ready_path``, and any request sent with
``extensions={"platform_lifecycle": "passive"}``, and every request inside a
``with passive():`` block (e.g. startup model discovery / cache pre-warm).
"""
from __future__ import annotations

import contextlib
import contextvars
import os
import threading
import time
import tomllib
from collections.abc import Callable, Iterator

import httpx

__all__ = [
    "PASSIVE",
    "AsyncLifecycleTransport",
    "LifecycleTransport",
    "install",
    "load_port_map",
    "load_probe_paths",
    "passive",
    "uninstall",
]

LIFECYCLE_URL = os.environ.get("PLATFORM_LIFECYCLE_URL", "http://127.0.0.1:8079")
DEFAULT_MANIFEST = os.path.join(
    os.environ.get("POC_ROOT", os.path.expanduser("~/POC")), "mcp-gateway/config/services.toml"
)
ACTIVITY_INTERVAL_SECS = 30.0
ENSURE_TIMEOUT_SECS = 150.0
_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}
_EXTENSION = "platform_lifecycle"
#: ``extensions=PASSIVE`` marks a request as a probe (no spawn, no activity).
PASSIVE = {_EXTENSION: "passive"}
_PASSIVE_SCOPE: contextvars.ContextVar[bool] = contextvars.ContextVar("platform_lifecycle_passive", default=False)


@contextlib.contextmanager
def passive() -> Iterator[None]:
    """Every platform request made inside this scope is a probe (no spawn, no
    activity) — for startup discovery / pre-warm blocks."""
    token = _PASSIVE_SCOPE.set(True)
    try:
        yield
    finally:
        _PASSIVE_SCOPE.reset(token)


def load_port_map(manifest_path: str = DEFAULT_MANIFEST) -> dict[int, str]:
    """Map platform ports to manifest service names."""
    with open(manifest_path, "rb") as f:
        services = tomllib.load(f).get("services", {})
    return {int(cfg["port"]): name for name, cfg in services.items() if "port" in cfg}


def load_probe_paths(manifest_path: str = DEFAULT_MANIFEST) -> dict[int, frozenset[str]]:
    """Map platform ports to their manifest health/readiness paths (probes)."""
    with open(manifest_path, "rb") as f:
        services = tomllib.load(f).get("services", {})
    return {
        int(cfg["port"]): frozenset(
            p for p in (cfg.get("health_path", "/health"), cfg.get("ready_path")) if p
        )
        for cfg in services.values()
        if "port" in cfg
    }


def _daemon_client(timeout: float) -> httpx.Client:
    """A plain client for daemon calls — an explicit transport keeps it out of
    the installed lifecycle policy (no recursion through ourselves)."""
    return httpx.Client(timeout=timeout, transport=httpx.HTTPTransport())


def _report_activity(service: str) -> None:
    """Fire-and-forget activity report (daemon errors never affect the caller)."""
    def send() -> None:
        try:
            with _daemon_client(2.0) as client:
                client.post(f"{LIFECYCLE_URL}/activity/{service}")
        except Exception:
            pass

    threading.Thread(target=send, daemon=True).start()


def _ensure_ready(service: str, timeout: float) -> bool:
    """Ask the daemon to start ``service`` if needed; True once it is ready."""
    try:
        with _daemon_client(timeout + 5.0) as client:
            r = client.post(f"{LIFECYCLE_URL}/activity/{service}?wait=true&timeout_secs={int(timeout)}")
        return r.status_code == 200
    except Exception:
        return False


class _Policy:
    """Shared target resolution + activity rate limiting."""

    def __init__(
        self,
        port_map: dict[int, str],
        probe_paths: dict[int, frozenset[str]],
        self_service: str | None,
        report_activity: Callable[[str], None] | None,
        ensure_ready: Callable[[str, float], bool] | None,
        activity_interval: float,
        ensure_timeout: float,
    ) -> None:
        self.port_map = port_map
        self.probe_paths = probe_paths
        self.self_service = self_service
        # None → resolve the module function at call time (patchable; never
        # captured at import).
        self._report_activity = report_activity
        self._ensure_ready = ensure_ready
        self.activity_interval = activity_interval
        self.ensure_timeout = ensure_timeout
        self._last: dict[str, float] = {}
        self._lock = threading.Lock()

    def target(self, request: httpx.Request) -> str | None:
        if request.url.host not in _LOCAL_HOSTS:
            return None
        port = request.url.port or 0
        service = self.port_map.get(port)
        if service is None or service == self.self_service:
            return None
        if _PASSIVE_SCOPE.get() or request.extensions.get(_EXTENSION) == "passive":
            return None
        if request.url.path in self.probe_paths.get(port, ()):
            return None
        return service

    def report_activity(self, service: str) -> None:
        (self._report_activity or _report_activity)(service)

    def ensure_ready(self, service: str, timeout: float) -> bool:
        return (self._ensure_ready or _ensure_ready)(service, timeout)

    def note_activity(self, service: str) -> None:
        now = time.monotonic()
        with self._lock:
            if now - self._last.get(service, -1e18) < self.activity_interval:
                return
            self._last[service] = now
        self.report_activity(service)


class AsyncLifecycleTransport(httpx.AsyncBaseTransport):
    """Async transport applying the Option A policy around an inner transport."""

    def __init__(
        self,
        inner: httpx.AsyncBaseTransport | None = None,
        port_map: dict[int, str] | None = None,
        self_service: str | None = None,
        probe_paths: dict[int, frozenset[str]] | None = None,
        report_activity: Callable[[str], None] | None = None,
        ensure_ready: Callable[[str, float], bool] | None = None,
        activity_interval: float = ACTIVITY_INTERVAL_SECS,
        ensure_timeout: float = ENSURE_TIMEOUT_SECS,
    ) -> None:
        self._inner = inner or httpx.AsyncHTTPTransport()
        self._policy = _Policy(port_map or {}, probe_paths or {}, self_service, report_activity,
                               ensure_ready, activity_interval, ensure_timeout)

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        service = self._policy.target(request)
        if service is None:
            return await self._inner.handle_async_request(request)
        await request.aread()  # buffer the body so a retry can resend it
        self._policy.note_activity(service)
        try:
            return await self._inner.handle_async_request(request)
        except httpx.ConnectError:
            import asyncio

            ready = await asyncio.to_thread(self._policy.ensure_ready, service, self._policy.ensure_timeout)
            if not ready:
                raise
            return await self._inner.handle_async_request(request)

    async def aclose(self) -> None:
        await self._inner.aclose()


class LifecycleTransport(httpx.BaseTransport):
    """Sync counterpart of :class:`AsyncLifecycleTransport`."""

    def __init__(
        self,
        inner: httpx.BaseTransport | None = None,
        port_map: dict[int, str] | None = None,
        self_service: str | None = None,
        probe_paths: dict[int, frozenset[str]] | None = None,
        report_activity: Callable[[str], None] | None = None,
        ensure_ready: Callable[[str, float], bool] | None = None,
        activity_interval: float = ACTIVITY_INTERVAL_SECS,
        ensure_timeout: float = ENSURE_TIMEOUT_SECS,
    ) -> None:
        self._inner = inner or httpx.HTTPTransport()
        self._policy = _Policy(port_map or {}, probe_paths or {}, self_service, report_activity,
                               ensure_ready, activity_interval, ensure_timeout)

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        service = self._policy.target(request)
        if service is None:
            return self._inner.handle_request(request)
        request.read()
        self._policy.note_activity(service)
        try:
            return self._inner.handle_request(request)
        except httpx.ConnectError:
            if not self._policy.ensure_ready(service, self._policy.ensure_timeout):
                raise
            return self._inner.handle_request(request)

    def close(self) -> None:
        self._inner.close()


_ORIGINAL_INITS: dict[type, Callable] = {}


def install(service: str | None = None, manifest_path: str = DEFAULT_MANIFEST, force: bool = False,
            report: Callable[[str], None] | None = None) -> None:
    """Make Option A the default for every ``httpx`` client created without an
    explicit ``transport`` (or ``mounts``). Idempotent; call once at startup.

    With ``service`` set, the service also reports its own real inbound requests
    (ETDI BEH-12.06 step 1): every Starlette/FastAPI app gets ``ActivityMiddleware``
    (``activity_middleware.py``). ``report`` replaces the HTTP report (tests).

    No-op under pytest (``pytest`` imported) or with ``PLATFORM_LIFECYCLE_DISABLED=1``
    unless ``force=True``: a service's test suite must never make the daemon start
    real services mid-test.
    """
    import sys

    if not force and ("pytest" in sys.modules or os.environ.get("PLATFORM_LIFECYCLE_DISABLED") == "1"):
        return
    if _ORIGINAL_INITS:
        return
    port_map = load_port_map(manifest_path)
    probe_paths = load_probe_paths(manifest_path)

    def wrap(cls: type, make: Callable[[], httpx.BaseTransport | httpx.AsyncBaseTransport]) -> None:
        original = cls.__init__
        _ORIGINAL_INITS[cls] = original

        def __init__(self, *args, **kwargs):  # noqa: N807
            if kwargs.get("transport") is None and not kwargs.get("mounts"):
                kwargs["transport"] = make()
            original(self, *args, **kwargs)

        cls.__init__ = __init__

    wrap(httpx.AsyncClient, lambda: AsyncLifecycleTransport(
        port_map=port_map, self_service=service, probe_paths=probe_paths))
    wrap(httpx.Client, lambda: LifecycleTransport(
        port_map=port_map, self_service=service, probe_paths=probe_paths))
    if service:
        from platform_lifecycle.activity_middleware import install_server_side

        with open(manifest_path, "rb") as f:
            install_server_side(service, tomllib.load(f).get("services", {}), report=report)


def uninstall() -> None:
    """Restore the original ``httpx`` constructors (tests)."""
    from platform_lifecycle.activity_middleware import uninstall_server_side

    uninstall_server_side()
    for cls, original in _ORIGINAL_INITS.items():
        cls.__init__ = original
    _ORIGINAL_INITS.clear()
