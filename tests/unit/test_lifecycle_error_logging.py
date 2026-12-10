"""Unit tests for ``openral_observability.log_lifecycle_errors``.

Regression guard for the opaque ``runtime_node`` exit-code-4 failure: when a
``LifecycleNode`` transition callback raises, rclpy's
``LifecycleNodeMixin.__execute_callback`` catches it and returns
``TransitionCallbackReturn.ERROR`` without logging it (see the literal
``# TODO(ivanpauno): log sth here`` in rclpy) — the host prints only the exit
code, losing the traceback.

``log_lifecycle_errors`` closes the gap: wraps the callback so any
uncaught exception is logged with its traceback via the node's ROS logger
(``get_logger()`` → ``/rosout`` → launch console) and converted to a clean
``TransitionCallbackReturn.FAILURE``.

No mocks (CLAUDE.md §1.11): decorated callbacks run on a real
``rclpy.lifecycle.LifecycleNode`` via a real ``trigger_configure``.
"""

from __future__ import annotations

import pytest


def _rclpy_available() -> bool:
    """True iff rclpy + lifecycle are importable in this venv."""
    try:
        import rclpy
        import rclpy.lifecycle  # noqa: F401
    except ImportError:
        return False
    return True


pytestmark = pytest.mark.skipif(
    not _rclpy_available(),
    reason="rclpy / lifecycle not on PYTHONPATH; source a ROS 2 install to run",
)


def test_raising_configure_logs_traceback_and_returns_failure(
    capfd: pytest.CaptureFixture[str],
) -> None:
    """A decorated ``on_configure`` that raises → FAILURE (not ERROR) + logged traceback."""
    import rclpy
    from openral_observability import log_lifecycle_errors
    from rclpy.lifecycle import LifecycleNode, LifecycleState, TransitionCallbackReturn

    class _RaisingNode(LifecycleNode):  # type: ignore[misc]  # reason: rclpy untyped
        @log_lifecycle_errors
        def on_configure(self, state: LifecycleState) -> TransitionCallbackReturn:
            raise ValueError("synthetic configure failure")

    rclpy.init()
    node: _RaisingNode | None = None
    try:
        node = _RaisingNode("openral_lifecycle_err_test_raise")
        rc = node.trigger_configure()

        # rclpy would have returned ERROR (99) for an uncaught exception; the
        # decorator must downgrade it to FAILURE so the host can report a clean
        # transition failure rather than the opaque ERROR sentinel.
        assert rc == TransitionCallbackReturn.FAILURE

        err = capfd.readouterr().err
        assert "synthetic configure failure" in err
        assert "Traceback" in err
        assert "ValueError" in err
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.shutdown()


def test_successful_configure_passes_through_unchanged(capfd: pytest.CaptureFixture[str]) -> None:
    """The decorator is transparent on success — SUCCESS returned, nothing logged as error."""
    import rclpy
    from openral_observability import log_lifecycle_errors
    from rclpy.lifecycle import LifecycleNode, LifecycleState, TransitionCallbackReturn

    class _OkNode(LifecycleNode):  # type: ignore[misc]  # reason: rclpy untyped
        @log_lifecycle_errors
        def on_configure(self, state: LifecycleState) -> TransitionCallbackReturn:
            return TransitionCallbackReturn.SUCCESS

    rclpy.init()
    node: _OkNode | None = None
    try:
        node = _OkNode("openral_lifecycle_err_test_ok")
        rc = node.trigger_configure()
        assert rc == TransitionCallbackReturn.SUCCESS

        err = capfd.readouterr().err
        assert "Traceback" not in err
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.shutdown()


# ── bringup span (deploy.bringup) ────────────────────────────────────────────


def test_transition_emits_a_bringup_span_with_node_and_transition() -> None:
    """The decorator times every transition, not just failures.

    Nothing measured bringup before this: the "~6 s, ~27 s on cold robocasa
    kitchen" figures behind the 300 s lifecycle-autostart timeouts lived only
    in launch-file comments, unverifiable and undetectable if they regressed.
    Instrumenting the shared decorator covers every node using it already,
    with no call-site changes.
    """
    import rclpy
    from openral_observability import log_lifecycle_errors, semconv
    from opentelemetry import trace
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
    from rclpy.lifecycle import LifecycleNode, LifecycleState, TransitionCallbackReturn

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    trace._TRACER_PROVIDER_SET_ONCE._done = False  # test-only reset
    trace._TRACER_PROVIDER = None  # test-only reset
    trace.set_tracer_provider(provider)

    class _TimedNode(LifecycleNode):  # type: ignore[misc]  # reason: rclpy untyped
        @log_lifecycle_errors
        def on_configure(self, state: LifecycleState) -> TransitionCallbackReturn:
            return TransitionCallbackReturn.SUCCESS

    rclpy.init()
    node: _TimedNode | None = None
    try:
        node = _TimedNode("openral_lifecycle_bringup_span_test")
        assert node.trigger_configure() == TransitionCallbackReturn.SUCCESS

        spans = [s for s in exporter.get_finished_spans() if s.name == semconv.SPAN_DEPLOY_BRINGUP]
        assert spans, "the transition must leave a deploy.bringup span"
        attrs = dict(spans[-1].attributes or {})
        assert attrs[semconv.BRINGUP_TRANSITION] == "on_configure"
        assert attrs[semconv.BRINGUP_NODE] == "openral_lifecycle_bringup_span_test"
        assert attrs[semconv.BRINGUP_RESULT] == "SUCCESS"
        assert spans[-1].end_time is not None and spans[-1].start_time is not None
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.shutdown()
        exporter.clear()


def test_a_failed_transition_marks_the_bringup_span_error() -> None:
    """A clean FAILURE return is still a failed bringup and must show red."""
    import rclpy
    from openral_observability import log_lifecycle_errors, semconv
    from opentelemetry import trace
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
    from opentelemetry.trace import StatusCode
    from rclpy.lifecycle import LifecycleNode, LifecycleState, TransitionCallbackReturn

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    trace._TRACER_PROVIDER_SET_ONCE._done = False  # test-only reset
    trace._TRACER_PROVIDER = None  # test-only reset
    trace.set_tracer_provider(provider)

    class _FailingNode(LifecycleNode):  # type: ignore[misc]  # reason: rclpy untyped
        @log_lifecycle_errors
        def on_configure(self, state: LifecycleState) -> TransitionCallbackReturn:
            return TransitionCallbackReturn.FAILURE

    rclpy.init()
    node: _FailingNode | None = None
    try:
        node = _FailingNode("openral_lifecycle_bringup_fail_test")
        node.trigger_configure()

        spans = [s for s in exporter.get_finished_spans() if s.name == semconv.SPAN_DEPLOY_BRINGUP]
        assert spans
        assert spans[-1].status.status_code == StatusCode.ERROR
        assert dict(spans[-1].attributes or {})[semconv.BRINGUP_RESULT] == "FAILURE"
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.shutdown()
        exporter.clear()


def test_a_raising_stopping_transition_keeps_rclpy_error_semantics() -> None:
    """A raise mid-teardown must not roll the node back to ``active``.

    ``FAILURE`` from ``on_deactivate`` returns rcl_lifecycle to ``active`` with the
    teardown half done (timer gone, lifecycle claiming active). ``ERROR`` goes through
    ``errorprocessing`` to ``unconfigured``, as an undecorated raise does.
    """
    import rclpy
    from lifecycle_msgs.msg import State
    from openral_observability import log_lifecycle_errors
    from rclpy.lifecycle import LifecycleNode, LifecycleState, TransitionCallbackReturn

    class _HalfStopNode(LifecycleNode):  # type: ignore[misc]  # reason: rclpy untyped
        @log_lifecycle_errors
        def on_deactivate(self, state: LifecycleState) -> TransitionCallbackReturn:
            raise RuntimeError("synthetic teardown failure")

    rclpy.init()
    node: _HalfStopNode | None = None
    try:
        node = _HalfStopNode("openral_lifecycle_err_test_half_stop")
        node.trigger_configure()
        node.trigger_activate()
        assert node.trigger_deactivate() == TransitionCallbackReturn.ERROR
        assert node._state_machine.current_state[0] == State.PRIMARY_STATE_UNCONFIGURED
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.shutdown()
