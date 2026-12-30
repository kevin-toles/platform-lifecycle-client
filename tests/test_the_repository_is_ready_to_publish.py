"""ETDI-1.0.4392: the repository can be published as it stands.

The publishing check asks for no private paths and a README that says what the code imports and what is not
included. Wanted:
- no tracked file names a home or volume path;
- README.md exists and names every environment variable the source reads, the one runtime dependency, and the two
  things the client needs but does not ship (the lifecycle daemon and the services manifest).
"""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# Built from pieces so this file does not match itself.
PRIVATE = re.compile("|".join("/" + d + "/" for d in ("Us" + "ers", "Vol" + "umes", "ho" + "me")))


def _tracked() -> list[Path]:
    out = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    return [ROOT / line for line in out.splitlines() if line]


def test_no_tracked_file_names_a_private_path():
    hits = [str(p.relative_to(ROOT)) for p in _tracked()
            if p.is_file() and PRIVATE.search(p.read_text(errors="ignore"))]
    assert hits == []


def _readme() -> str:
    readme = ROOT / "README.md"
    assert readme.is_file(), "README.md is missing"
    return readme.read_text()


def test_the_readme_names_every_environment_variable_the_source_reads():
    source = "".join(p.read_text() for p in (ROOT / "src").rglob("*.py"))
    names = sorted(set(re.findall(r'environ(?:\.get)?\(\s*"([A-Z_]+)"', source)))
    assert names, "no environment variables found in the source"
    readme = _readme()
    assert [n for n in names if n not in readme] == []


def test_the_readme_names_the_runtime_dependency_and_what_is_not_included():
    readme = _readme()
    assert "httpx" in readme
    assert "services.toml" in readme
    assert "daemon" in readme
    assert "Not included" in readme
