"""A collector's token goes to that collector, not to the dashboard."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from openral_observability.dashboard import attach
from openral_observability.dashboard.attach import spawn_dashboard
from openral_observability.dashboard.server import _spawn_child
from openral_observability.otlp import credential_variables


@pytest.fixture(autouse=True)
def with_a_token(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in credential_variables():
        monkeypatch.delenv(name)
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_HEADERS", "authorization=Bearer%20s3cret")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_HEADERS", "authorization=Bearer%20s3cret")


def test_a_child_of_the_dashboard_gets_no_token(tmp_path: Path) -> None:
    out = tmp_path / "env.json"
    script = f"import json, os; json.dump(dict(os.environ), open({str(out)!r}, 'w'))"
    child = _spawn_child([sys.executable, "-c", script], host="0.0.0.0", port=4318)
    assert child.wait(timeout=30) == 0
    env = json.loads(out.read_text())
    assert env["OTEL_EXPORTER_OTLP_ENDPOINT"] == "http://127.0.0.1:4318"
    assert [name for name in env if name.endswith("_HEADERS")] == []


def test_an_interrupted_dashboard_gives_the_token_back(
    monkeypatch: pytest.MonkeyPatch, unused_tcp_port: int
) -> None:
    """The next command in the same ``openral`` session needs it."""
    pytest.importorskip("uvicorn")
    end = attach._shutdown_child

    def interrupted(child: subprocess.Popen[bytes]) -> None:
        end(child)
        raise KeyboardInterrupt

    monkeypatch.setattr(attach, "_shutdown_child", interrupted)
    before = dict(os.environ)
    with (
        pytest.raises(KeyboardInterrupt),
        spawn_dashboard(port=unused_tcp_port, ready_timeout_s=60.0),
    ):
        pass
    assert dict(os.environ) == before


def test_an_attached_dashboard_gets_no_token(unused_tcp_port: int) -> None:
    pytest.importorskip("uvicorn")
    before = dict(os.environ)
    assert len(credential_variables()) == 2
    with spawn_dashboard(port=unused_tcp_port, ready_timeout_s=60.0) as url:
        assert url is not None
        assert credential_variables() == []
    assert dict(os.environ) == before
