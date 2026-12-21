"""Smoke test: start the real GUI server and request every page.

A GET runs the code that builds the page; button handlers are not covered.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from pathlib import Path

import pytest

pytest.importorskip("nicegui")

import bitig
from bitig.case_run import perform_run
from bitig.cases import Case

_MINI = Path(__file__).parent.parent / "fixtures" / "mini_corpus"
_PAGES = ["/", "/ingest", "/study", "/run", "/results", "/forensic", "/case"]
_CASE_STEPS = ["evidence", "method", "run", "findings", "report"]
_START_TIMEOUT_S = 120


def _get(url: str) -> tuple[int, str]:
    # A bare opener ignores proxy settings from the environment.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(url, timeout=60) as response:
            return response.status, response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode("utf-8", errors="replace")


@pytest.fixture(scope="module")
def base_url(tmp_path_factory: pytest.TempPathFactory) -> Iterator[str]:
    """URL of a GUI server started on one run case and one empty case."""
    root = tmp_path_factory.mktemp("gui")
    # The server gets root as its HOME, so this is its default cases directory.
    cases_dir = root / ".bitig" / "cases"
    done = Case.create(cases_dir, id="done", title="t", examiner="x", recipe="exploration")
    done.add_evidence(_MINI / "alice_one.txt", role="known", author="Alice")
    done.add_evidence(_MINI / "alice_two.txt", role="known", author="Alice")
    done.add_evidence(_MINI / "bob_one.txt", role="known", author="Bob")
    outcome = perform_run(done)
    assert outcome.status == "succeeded", outcome.message
    Case.create(cases_dir, id="empty", title="t", examiner="x", recipe="imposters_lr")

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    # NiceGUI switches to its own test mode when it sees pytest's variables.
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTEST_", "NICEGUI_"))}
    env["HOME"] = str(root)
    env["BROWSER"] = "true"  # a command that does nothing, so no browser window opens
    env["PYTHONPATH"] = str(Path(bitig.__file__).parent.parent)
    log = root / "server.log"
    with log.open("w", encoding="utf-8") as out:
        server = subprocess.Popen(
            [
                sys.executable,
                "-c",
                "from bitig.cli import app; app()",
                "gui",
                "--no-native",
                "--port",
                str(port),
            ],
            cwd=root,
            env=env,
            stdout=out,
            stderr=subprocess.STDOUT,
        )
    url = f"http://127.0.0.1:{port}"
    try:
        deadline = time.monotonic() + _START_TIMEOUT_S
        while True:
            try:
                _get(url)
                break
            except OSError:
                if server.poll() is not None or time.monotonic() > deadline:
                    pytest.fail(f"GUI server did not start:\n{log.read_text(encoding='utf-8')}")
                time.sleep(0.2)
        yield url
    finally:
        server.terminate()
        try:
            server.wait(timeout=10)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait()


def test_page_list_is_complete() -> None:
    """A new page must be added to the lists above."""
    # In a fresh process: NiceGUI's test simulation changes the shared route table.
    code = (
        "import json, bitig.gui.app\n"
        "from nicegui import app\n"
        "print(json.dumps([getattr(r, 'path', '') for r in app.routes]))"
    )
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTEST_", "NICEGUI_"))}
    env["PYTHONPATH"] = str(Path(bitig.__file__).parent.parent)
    out = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True
    ).stdout
    paths = json.loads(out.strip().splitlines()[-1])
    registered = {p for p in paths if p.startswith("/") and "_nicegui" not in p}
    assert registered == {*_PAGES, *(f"/case/{{case_id}}/{step}" for step in _CASE_STEPS)}


@pytest.mark.parametrize("path", _PAGES)
def test_page_renders(base_url: str, path: str) -> None:
    status, body = _get(base_url + path)
    assert status == 200, body[-2000:]


@pytest.mark.parametrize("case_id", ["done", "empty"])
@pytest.mark.parametrize("step", _CASE_STEPS)
def test_case_page_renders(base_url: str, case_id: str, step: str) -> None:
    status, body = _get(f"{base_url}/case/{case_id}/{step}")
    assert status == 200, body[-2000:]
    # An unknown case is also answered with 200, so make sure that this one was loaded.
    assert "Case not found" not in body
