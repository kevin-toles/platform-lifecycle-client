# platform-lifecycle-client

A small Python client that lets services in a hot/warm/cold (H/W/C) platform call each other without managing each
other's lifecycle. A separate lifecycle daemon decides when a service is started or stopped; this client tells that
daemon about real use and asks it to start a stopped service when a call to it fails to connect.

## What it does

Call `platform_lifecycle.install()` once at service startup. After that, every `httpx` client created without an
explicit transport:

- reports activity for platform targets (`POST /activity/{service}`) at most once per interval per target, so the
  daemon's idle clock sees real use;
- on a connection error to a platform target, asks the daemon to make it ready (`POST /activity/{service}?wait=true`)
  and retries the request once.

Only `localhost` / `127.0.0.1` requests to ports listed in the services manifest are affected. Health and readiness
probes are passive: they never start a target or count as its activity. Wrap other probes in `with passive():` or send
them with `extensions={"platform_lifecycle": "passive"}`.

`platform_lifecycle.activity_middleware` lets a service report its own inbound requests (excluding its probes and
`/metrics`) from one background reporter thread, so a slow or unreachable daemon never delays a request.

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `PLATFORM_LIFECYCLE_URL` | `http://127.0.0.1:8079` | Where the lifecycle daemon listens |
| `POC_ROOT` | `~/POC` | Folder that holds `mcp-gateway/config/services.toml` |
| `PLATFORM_LIFECYCLE_DISABLED` | unset | `1` makes `install()` do nothing (used in containers and tests) |

`install()` also does nothing under pytest unless called with `force=True`.

## Requirements

- Python 3.11 or later.
- `httpx` 0.27 or later (the only runtime dependency). Tests also use `pytest` and `pytest-asyncio`.

## Not included

- The lifecycle daemon itself, which owns starting and stopping services.
- The services manifest, `mcp-gateway/config/services.toml`, which maps ports to service names and probe paths.
  Without it no request is treated as a platform target and the client passes everything straight through.

## Tests

```bash
pip install -e ".[test]"
pytest
```
