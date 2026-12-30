#!/usr/bin/env python3
"""Hold a deploy's robot driver back while the safety kernel is stopped.

``packages/openral_rskill_ros/launch/deploy_e2e.launch.py`` runs this once everything that can stop
the robot is ACTIVE, and starts the robot's driver when it exits 0: the kernel says, now, that it
is not stopped. A kernel that comes up stopped (after a crash, or on a first start) waits for a
person's reset first, so no arm is powered before somebody has looked, and no HAL inherits a stop
from before its own start.

It waits without a time limit and says why at once and then every ``_REPEAT_S``. A status that is
missing, or older than ``SAFETY_STATUS_LIVENESS_S``, counts as stopped. So does an open jog
session. Interrupted, or without the launch that started it, it exits 1: never a release.

Under SROS2 it joins as ``LAUNCH_ENCLAVE``, like ``tools/lifecycle_autostart.py``.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Any, NamedTuple

from openral_core.ros_security import ENCLAVE_OVERRIDE_ENV, LAUNCH_ENCLAVE, ros_security_enabled
from openral_core.stop_epoch import START_GATE_NODE, KernelStatus
from openral_observability.failure_bus import drop_reason_label
from openral_reasoner.context import SAFETY_STATUS_LIVENESS_S

_REPEAT_S = 30.0
#: Time for the first status to arrive before its absence is worth a line.
_DISCOVERY_S = 5.0


class Heard(NamedTuple):
    """The newest ``/openral/safety_status``, and when the kernel sent it."""

    status: KernelStatus
    why: str  # what stopped the kernel, for a person
    sent_ns: int  # wall clock, stamped by the middleware: ROS time stands still in a simulation


def held_back_by(heard: Heard | None, now_ns: int) -> str | None:
    """Why the driver must not start now; ``None`` when the kernel is live and not stopped."""
    if heard is None or not 0 <= now_ns - heard.sent_ns <= SAFETY_STATUS_LIVENESS_S * 1e9:
        return "the safety kernel does not report its state, so it counts as stopped"
    if heard.status.is_free:
        return None
    if heard.status.latched:
        return f"the safety kernel is stopped by {heard.why}"
    return "somebody jogs the stopped robot"


def main() -> int:
    """Return 0 once the kernel is free, 1 when the wait ended otherwise."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot", default="", help="Robot id for the reset command it prints.")
    args = parser.parse_args()

    import rclpy
    from openral_msgs.msg import SafetyStatus
    from rclpy.executors import ExternalShutdownException
    from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy

    if ros_security_enabled(os.environ):
        os.environ[ENCLAVE_OVERRIDE_ENV] = LAUNCH_ENCLAVE
    heard: Heard | None = None

    def on_status(msg: Any, info: Any) -> None:
        nonlocal heard
        label = drop_reason_label(int(msg.drop_reason), SafetyStatus)
        heard = Heard(
            KernelStatus(1, bool(msg.latched), int(msg.stop_epoch), int(msg.drop_reason)),
            f"{label}: {msg.detail!r}",
            int(info["source_timestamp"]),
        )

    reset = "openral estop reset" + (f" --robot {args.robot}" if args.robot else "")
    try:
        rclpy.init()
        node = rclpy.create_node(START_GATE_NODE)
        node.create_subscription(
            SafetyStatus,
            "/openral/safety_status",
            on_status,
            QoSProfile(
                reliability=QoSReliabilityPolicy.RELIABLE,
                durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
                depth=1,
            ),
        )
        said, say_at = "", time.monotonic() + _DISCOVERY_S
        launch = os.getppid()
        while (why := held_back_by(heard, time.time_ns())) is not None:
            if os.getppid() != launch:
                return 1  # the launch was killed: nobody is left to start a driver
            now = time.monotonic()
            if now >= say_at or (heard is not None and why != said):
                said, say_at = why, now + _REPEAT_S
                print(
                    f"WAITING: the robot's driver is not started yet: {why}. Look at the robot, "
                    f"then run `{reset}`. The driver then starts by itself and the arms can "
                    "get power: keep clear of them. Ctrl+C ends the deploy.",
                    flush=True,
                )
            rclpy.spin_once(node, timeout_sec=0.2)
        if said:
            print("The safety kernel is free: the robot's driver starts now.", flush=True)
    except (KeyboardInterrupt, ExternalShutdownException):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
