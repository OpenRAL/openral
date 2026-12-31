# SPDX-License-Identifier: Apache-2.0
"""Put a stop source on the robot's own DDS binding before it starts ROS."""

from __future__ import annotations

import os

__all__ = ["join_robot_graph"]


def join_robot_graph() -> None:
    """Bind DDS as the robot's graph does; call it before ``rclpy.init()``.

    A robot on this host only binds DDS to loopback, and on Cyclone DDS a node that is
    not bound the same way finds nobody: its stop would leave and never arrive. A node
    the deploy starts inherits the binding; one started by hand gets it here, by the
    deploy's own rule (``openral_core.dds_loopback.bind_robot_graph``). ``StopRepeater``
    then says so when no safety kernel is heard all the same.

    Raises:
        ROSConfigError: The operator's own DDS configuration conflicts with the binding, or
            the terminal does not say which graph a robot under SROS2 is on.
        RuntimeError: The binding is needed and ``openral_core`` is not importable to make
            it. A stop source that cannot reach the robot must not look like it runs.

    Example:
        >>> join_robot_graph()
    """
    try:
        from openral_core.dds_loopback import bind_robot_graph
    except ImportError as exc:
        env = os.environ
        discovery = env.get("ROS_AUTOMATIC_DISCOVERY_RANGE", "").strip().upper()
        host_only = (
            env.get("ROS_LOCALHOST_ONLY", "").strip() == "1"
            or discovery == "LOCALHOST"
            # setup.bash exports SUBNET: without the opt-in nobody chose the network
            or (discovery in ("", "SUBNET") and env.get("OPENRAL_ALLOW_NETWORK_ROS") != "1")
        )
        bound = "127.0.0.1" in env.get("CYCLONEDDS_URI", "") or env.get(
            "FASTRTPS_DEFAULT_PROFILES_FILE", ""
        ).endswith("fastdds_host_only.xml")
        if host_only and not bound:
            raise RuntimeError(
                "this stop source could not reach the robot: its ROS graph is on this host "
                "only, and openral_core, which sets the matching DDS binding, does not import "
                f"({exc}). Run it with the OpenRAL venv's python, or first run "
                '`eval "$(openral deploy env --robot <robot_id>)"` in this terminal.'
            ) from exc
        return
    bind_robot_graph(os.environ)
