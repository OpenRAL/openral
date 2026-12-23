"""Both OTLP transports ``_load_exporters`` can pick are runtime dependencies of the wheel."""

from __future__ import annotations

from pathlib import Path

import pytest
import tomllib
from openral_observability._sdk import _load_exporters
from packaging.requirements import Requirement

_PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"


@pytest.mark.parametrize("protocol", ["grpc", "http/protobuf"])
def test_every_exporter_comes_from_a_declared_dependency(
    protocol: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A clone hides a missing one (the dev group had it); a wheel install does not."""
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_PROTOCOL", protocol)
    project = tomllib.loads(_PYPROJECT.read_text(encoding="utf-8"))["project"]
    declared = {Requirement(d).name for d in project["dependencies"]}
    transport = "http" if protocol.startswith("http") else "grpc"
    for exporter in _load_exporters():
        assert exporter.__module__.startswith(f"opentelemetry.exporter.otlp.proto.{transport}")
    assert f"opentelemetry-exporter-otlp-proto-{transport}" in declared
