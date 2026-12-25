"""openral observability — OpenTelemetry tracing + metrics + structlog log bridge.

Public API:
    configure_observability — idempotent SDK setup (no-op when no endpoint).
    configure_worker_observability — SDK setup + parent-trace attach for a spawned worker.
    shutdown_observability  — drain and shut down providers.
    rskill_span             — span for Skill lifecycle (configure / activate / execute).
    inference_span          — span + duration histogram for one VLA inference.
    reasoner_span           — span for one ReasonerCore.tick.
    start_reasoner_span     — non-attaching tick span for phased (async) ticks.
    safety_span             — span for one safety check.
    cli_command_span        — root span for one ``openral`` CLI invocation.
    traced                  — decorator equivalent of the above context managers.
    semconv                 — single source of truth for attribute / span / metric names.
    metrics                 — pre-registered OTel meter instruments.
    propagation             — W3C ``traceparent`` inject / extract helpers.
    dashboard               — live debugging dashboard (FastAPI + SSE + OTLP/HTTP receiver).

Example:
    >>> from openral_observability import configure_observability, rskill_span
    >>> _ = configure_observability(service_name="openral")  # False with no endpoint
    >>> with rskill_span("rskill.configure", rskill_id="hello"):
    ...     pass
"""

from __future__ import annotations

from openral_observability import (
    failure_bus,
    metrics,
    producer,
    propagation,
    semconv,
    system_metrics,
)
from openral_observability._sdk import (
    configure_observability,
    configure_worker_observability,
    shutdown_observability,
)
from openral_observability.cli import cli_command_span
from openral_observability.diagnostics import DiagnosticsHeartbeat, Level
from openral_observability.failure_bus import (
    FailureBusPublisher,
    FailureSource,
)
from openral_observability.lifecycle import (
    install_parameter_guard,
    log_lifecycle_errors,
    refuse_unavailable_transitions,
)
from openral_observability.tracing import (
    InferenceKind,
    inference_span,
    reasoner_span,
    rskill_span,
    safety_span,
    start_reasoner_span,
    traced,
    world_state_span,
)

__all__ = [
    "DiagnosticsHeartbeat",
    "FailureBusPublisher",
    "FailureSource",
    "InferenceKind",
    "Level",
    "cli_command_span",
    "configure_observability",
    "configure_worker_observability",
    "failure_bus",
    "inference_span",
    "install_parameter_guard",
    "log_lifecycle_errors",
    "metrics",
    "producer",
    "propagation",
    "reasoner_span",
    "refuse_unavailable_transitions",
    "rskill_span",
    "safety_span",
    "semconv",
    "shutdown_observability",
    "start_reasoner_span",
    "system_metrics",
    "traced",
    "world_state_span",
]
