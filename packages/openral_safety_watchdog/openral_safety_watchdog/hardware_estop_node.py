#!/usr/bin/env python3
"""ROS 2 reasoner + supervisor graph spec §5 bullet 3 — hardware_estop_node.

Bridges a hardware estop source (GPIO relay via libgpiod, or a USB HID
pendant via /dev/input) onto ``/openral/estop``. Polls the device at
``poll_rate_hz`` (default 100 Hz) and publishes
``std_msgs/Empty`` + ``FailureTrigger(KIND_HUMAN, SEVERITY_ABORT,
HumanEvidence(channel="hardware_pendant"))`` on the rising edge. The stop is repeated until
the safety kernel confirms it (``stop_repeater``), the trigger is sent once.

The actual device driver is opaque to this node — the
``HardwareEstopNode._read_pressed`` hook is overridden by per-vendor
subclasses (or by tests that drive a real device state source). The base
class implements the polling loop, edge detection, and ROS publication.

**This repository ships no pendant driver.** The base ``_read_pressed``
has nothing to read, so a bare ``hardware_estop_node`` is not a hardware
E-stop source and must never be mistaken for one. ``on_configure``
therefore refuses to leave UNCONFIGURED unless a read source is actually
present (a vendor subclass, or an injected ``read_pressed_hook``) *and*
the declared ``device`` path exists — see
:meth:`HardwareEstopNode._resolve_read_source`. A node that reports
not-ready is the honest outcome on a host with no pendant; a node sitting
ACTIVE and polling a stub that always answers "not pressed" is not.

A read that *raises* is also not a "not pressed" answer. An unplugged pendant
or a driver fault means the state is unknown, and for a brake source unknown
fails closed: :meth:`HardwareEstopNode._poll` catches the error, fires the
one stop, and latches so a persistently broken driver cannot storm the topic.
"""

from __future__ import annotations

import json
import os
import signal
import sys
import threading
import time
from typing import Any

import rclpy
from openral_core.ros_log_dir import writable_ros_log_dir
from openral_core.ros_signals import hangup_as_terminate, let_callbacks_finish, spin_until_signal
from openral_core.unread_output import never_block_on_output
from rclpy.executors import ExternalShutdownException
from rclpy.lifecycle import LifecycleNode, LifecycleState, TransitionCallbackReturn

from openral_safety_watchdog._param_guard import install_parameter_guard
from openral_safety_watchdog.graph_binding import join_robot_graph
from openral_safety_watchdog.stop_repeater import LastPress, StopRepeater, finish_stop
from openral_safety_watchdog.transition_guard import refuse_unavailable_transitions

__all__ = ["DEFAULT_POLL_RATE_HZ", "HardwareEstopNode", "main"]

DEFAULT_POLL_RATE_HZ = 100.0
"""How often (Hz) to query the hardware estop state."""

_READ_HUNG_S = 2.0
"""A read that takes this long hangs. With the finisher's time, less than the 10 s to SIGKILL."""

_LOOK_AGAIN_S = 0.2
"""How often to look whether a read hangs."""


class HardwareEstopNode(LifecycleNode):  # type: ignore[misc]  # reason: rclpy untyped
    """Lifecycle node bridging a hardware pendant onto /openral/estop.

    Subclasses override ``_read_pressed`` to talk to a real device.
    The base class reads from an injected ``read_pressed_hook`` state
    callable; this keeps the polling / publication logic exercised by
    tests driving a real state source without requiring a pendant on CI
    runners.

    Parameters:
        ``poll_rate_hz``: Device poll rate. Default
            ``DEFAULT_POLL_RATE_HZ``.
        ``device``: Path of the GPIO chip / HID node this bridge owns
            (e.g. ``/dev/gpiochip0``, ``/dev/input/by-id/...``). Empty —
            the default — declares **no hardware E-stop on this host**,
            and configure fails so the node reports not-ready rather than
            posing as a source that can never fire.
        ``active_low``: Electrical polarity of the pendant contact, for
            vendor subclasses. Unused by the base class.
        ``channel_label``: Tag on the emitted ``HumanEvidence``.

    Every parameter is fixed from the first ``on_configure`` on, including
    after a failed configure or a cleanup (the C++ kernel's guard, issue #546).
    """

    def __init__(self, node_name: str = "openral_hardware_estop") -> None:
        """Declare parameters; opens no resources until on_configure."""
        super().__init__(node_name)
        # An id-only change_state the current state lacks (a repeated activate) is refused,
        # not raised out of the executor (rclpy would kill this E-stop source).
        refuse_unavailable_transitions(self)
        self.declare_parameter("poll_rate_hz", DEFAULT_POLL_RATE_HZ)
        self.declare_parameter("device", "")  # "" → no pendant declared (see _resolve_read_source)
        self.declare_parameter("active_low", True)
        self.declare_parameter("channel_label", "hardware_pendant")
        # Fixed from the first configure on, as the kernel (issue #546).
        self._params_locked = False
        install_parameter_guard(self, lambda: self._params_locked)

        self._stop: StopRepeater | None = None
        self._failure_pub: Any = None
        self._timer: Any = None
        self._last_pressed: bool = False
        # Set when a read raises; keeps a broken driver from storming.
        self._read_failed: bool = False
        self._reading_since: float | None = None  # monotonic, while a read runs
        self._interrupting = threading.Lock()
        # The poll timer exists from configure, but only an ACTIVE node may
        # brake: a poll from INACTIVE can land before /openral/estop has a
        # matched reader and be dropped, and it would set _last_pressed so a
        # still-held button produces no rising edge once active.
        self._active: bool = False

        # Injection hook: tests assign a Callable[[], bool] here before
        # configure/activate. Production subclasses override
        # ``_read_pressed`` instead.
        self.read_pressed_hook: Any = None

    # ── Lifecycle ────────────────────────────────────────────────────────────

    def on_configure(self, state: LifecycleState) -> TransitionCallbackReturn:
        """Open publishers and start polling timer, if a device is really there.

        Returns ``FAILURE`` — leaving the node UNCONFIGURED, i.e. visibly
        not-ready on the graph — whenever this host has no hardware E-stop
        this node could read. The reason is logged at ERROR every time, so
        a deploy without a pendant says so instead of implying one.
        Fixes the parameters from here on, also when it fails, so a peer cannot
        repoint ``device`` for the retry.
        """
        del state
        self._params_locked = True
        unavailable = self._resolve_read_source()
        if unavailable is not None:
            self.get_logger().error(
                f"safety.hardware_estop_unavailable reason={unavailable!r} — "
                "this graph has NO hardware E-stop source; the node stays "
                "unconfigured. Other E-stop sources (deadman watchdog, human "
                "forwarder, safety kernel) are unaffected."
            )
            return TransitionCallbackReturn.FAILURE
        from openral_msgs.msg import FailureTrigger

        from openral_safety_watchdog._qos import failure_qos

        self._stop = self._stop or StopRepeater(self)
        self._failure_pub = self.create_publisher(
            FailureTrigger, "/openral/failure/safety", failure_qos()
        )

        rate = self.get_parameter("poll_rate_hz").get_parameter_value().double_value
        period = 1.0 / max(rate, 1.0)
        self._timer = self.create_timer(period, self._poll)
        return TransitionCallbackReturn.SUCCESS

    def on_activate(self, state: LifecycleState) -> TransitionCallbackReturn:
        """Start braking. A button already held at activation brakes on the first poll."""
        del state
        self._read_failed = False
        self._last_pressed = False
        self._active = True
        return TransitionCallbackReturn.SUCCESS

    def on_deactivate(self, state: LifecycleState) -> TransitionCallbackReturn:
        """Stop braking; the timer keeps running but _poll is a no-op."""
        del state
        self._active = False
        return TransitionCallbackReturn.SUCCESS

    def on_cleanup(self, state: LifecycleState) -> TransitionCallbackReturn:
        """Release timer + publishers; the parameters stay fixed."""
        del state
        self._params_locked = True
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
        if self._stop is not None:
            self._stop = self._stop.after_cleanup()
        if self._failure_pub is not None:
            self.destroy_publisher(self._failure_pub)
            self._failure_pub = None
        return TransitionCallbackReturn.SUCCESS

    def on_shutdown(self, state: LifecycleState) -> TransitionCallbackReturn:
        """Force cleanup."""
        return self.on_cleanup(state)

    # ── Device read hook ─────────────────────────────────────────────────────

    def _resolve_read_source(self) -> str | None:
        """``None`` when a real read source exists; else why it does not.

        Two independent conditions, both required:

        1. Something can actually answer "is it pressed" — an injected
           ``read_pressed_hook`` or a subclass that overrides
           ``_read_pressed``. The base implementation is not a driver; it
           answers ``False`` forever, which would read as "pendant fine".
        2. The ``device`` the operator declared exists on this host. An
           empty ``device`` declares no pendant at all.
        """
        device = self.get_parameter("device").get_parameter_value().string_value
        has_driver = (
            self.read_pressed_hook is not None
            or type(self)._read_pressed is not HardwareEstopNode._read_pressed
        )
        if not device:
            return "no 'device' parameter declared"
        if not os.path.exists(device):
            return f"declared device {device!r} is not present on this host"
        if not has_driver:
            return (
                f"device {device!r} exists but this build ships no pendant driver "
                "(HardwareEstopNode is a base class; a vendor subclass must "
                "override _read_pressed)"
            )
        return None

    def _read_pressed(self) -> bool:
        """Return whether the hardware pendant is currently pressed.

        Default implementation uses ``read_pressed_hook`` if set.
        Subclasses override to read a real GPIO pin or HID device.
        ``on_configure`` refuses to bring the node up when neither exists,
        so the ``False`` below is unreachable from an ACTIVE node — it is
        not a "pendant is fine" answer, and must never become one.
        """
        if self.read_pressed_hook is not None:
            return bool(self.read_pressed_hook())
        return False

    def _read_pressed_or_end(self) -> bool:
        """``_read_pressed``, which ``interrupt_hung_reads`` can interrupt."""
        self._reading_since = time.monotonic()
        try:
            return self._read_pressed()
        finally:
            self._reading_since = None
            with self._interrupting:  # an interrupt on its way arrives here, and raises nothing
                pass

    def read_hangs(self) -> bool:
        """Whether the running read has taken ``_READ_HUNG_S``. Takes no lock."""
        since = self._reading_since
        return since is not None and time.monotonic() - since >= _READ_HUNG_S

    def interrupt_hung_reads(self, ended: threading.Event) -> None:
        """Until ``ended``: once ROS is closed, interrupt a read on the main thread that hangs.

        The signals that follow the first come too late or not at all: ``ros2 launch`` and
        ``docker stop`` kill 10 s after it. So this sends the main thread one more, on which
        ``let_callbacks_finish(read_hangs)`` raises ``KeyboardInterrupt``. From a thread of its
        own: a driver may use the process's alarm signal, and while ROS runs no signal may
        disturb its read.
        """
        while not ended.wait(_LOOK_AGAIN_S):
            if self.context.ok():
                continue
            with self._interrupting:
                if self.read_hangs():
                    signal.pthread_kill(threading.main_thread().ident or 0, signal.SIGTERM)

    # ── Polling ──────────────────────────────────────────────────────────────

    def _poll(self) -> None:
        """Poll the device; on rising edge publish estop + FailureTrigger.

        A read that raises is treated as "pendant state unknown", which for a
        brake source means unsafe: fire once, then latch. Letting the exception
        escape would kill the timer and take this E-stop source off the graph
        with no estop and no further diagnostic.
        """
        if not self._active or self._read_failed:
            return
        try:
            pressed = self._read_pressed_or_end()
        except Exception as exc:  # reason: any driver fault -> unknown -> fail closed
            self._read_failed = True
            try:
                self._fire_estop(reason="read_failed")
            finally:  # after the stop: a log line can wait for a reader
                self.get_logger().error(
                    f"safety.hardware_estop_read_failed error={exc!r} — pendant state is "
                    "unknown, braking and latching; reactivate the node to retry"
                )
            return
        # Rising-edge: only publish on the first press, not while held.
        if pressed and not self._last_pressed:
            self._fire_estop()
        self._last_pressed = pressed

    def last_look(self) -> LastPress | None:
        """For ``finish_stop``: read the pendant once more, for a press since the last poll."""
        if not self._active or self._read_failed or self._last_pressed:
            return None
        try:
            pressed = self._read_pressed_or_end()
        except Exception as exc:  # reason: any driver fault -> unknown -> fail closed, as _poll
            return self._last_press("read_failed", f" error={exc!r}")
        return self._last_press("pressed") if pressed else None

    def read_hung(self) -> LastPress | None:
        """In place of ``last_look`` once a read hung: it may hide a press -> fail closed."""
        return self._last_press("read_hung") if self._active else None

    def _last_press(self, reason: str, detail: str = "") -> LastPress:
        why = f"safety.hardware_estop_fired reason={reason!r}{detail} while ending"
        return LastPress(why, lambda: self._evidence(reason))

    def _channel(self) -> str:
        label = self.get_parameter("channel_label").get_parameter_value().string_value
        return label or "hardware_pendant"

    def _evidence(self, reason: str) -> Any:
        """The ``FailureTrigger(KIND_HUMAN)`` for a stop of this pendant."""
        from openral_msgs.msg import FailureTrigger

        trigger = FailureTrigger()
        trigger.header.stamp = self.get_clock().now().to_msg()
        trigger.kind = FailureTrigger.KIND_HUMAN
        trigger.severity = FailureTrigger.SEVERITY_ABORT
        # openral_core.HumanEvidence — actor is REQUIRED and the model forbids
        # extra keys, so the channel belongs in `actor`, not a `channel` key.
        evidence = {"kind": "human", "actor": self._channel(), "reason": reason}
        trigger.evidence_json = json.dumps(evidence)
        trigger.rskill_id = ""
        trigger.trace_id = ""
        return trigger

    def _fire_estop(self, reason: str = "pressed") -> None:
        """Stop, repeated until the kernel confirms it, + one FailureTrigger(KIND_HUMAN)."""
        assert self._stop is not None and self._failure_pub is not None
        self._stop.stop(self._last_press(reason), self._failure_pub)
        self.get_logger().warning(
            f"safety.hardware_estop_fired channel={self._channel()!r} reason={reason!r}"
        )


def main(args: list[str] | None = None) -> int:
    """Entry point for ``ros2 run openral_safety_watchdog hardware_estop_node``."""
    os.environ.update(writable_ros_log_dir())  # a full disk must not keep a stop source away
    never_block_on_output()  # nor may a log line that nobody reads hold up its stop
    hangup_as_terminate()  # a closed terminal: finish the stop, as after SIGTERM
    node: HardwareEstopNode | None = None
    join_robot_graph()
    # A signal must not cut off the callback that sends a stop, nor a second one the finisher.
    with let_callbacks_finish(
        lambda: node is not None and node.read_hangs()
    ) as rclpy_handles_signals:
        rclpy.init(args=args)
        rclpy_handles_signals()
        try:
            node = HardwareEstopNode()
            last_look = node.last_look
            ended = threading.Event()
            try:
                threading.Thread(
                    target=node.interrupt_hung_reads, args=(ended,), name="hung_reads", daemon=True
                ).start()
                spin_until_signal(node)
            except ExternalShutdownException:
                pass  # a signal closed the context
            except KeyboardInterrupt:
                last_look = node.read_hung  # another read could hang for good
            finally:
                # The kernel may not have the last stop yet, nor this node the last press.
                finish_stop(node._stop, args, last_look=last_look, look_interrupted=node.read_hung)
                ended.set()
                node.destroy_node()
        finally:
            rclpy.try_shutdown()  # idempotent — no-op if already shut down
    return 0


if __name__ == "__main__":
    sys.exit(main())
