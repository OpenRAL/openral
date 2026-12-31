# SPDX-License-Identifier: Apache-2.0
"""Whether a process's ROS 2 graph reaches beyond this host.

One pure decision shared by every place that starts a real robot:
``openral deploy run`` (``openral_cli._dds_scope.confine_real_scope``, which
defaults a host-confined scope first), ``deploy_e2e.launch.py`` under
``hal_mode:=real`` and every in-tree vendor ``real_bringup`` launch (which run
on whatever environment ``ros2 launch`` was started with, so a hand-run launch
is checked too). A graph that reaches other
hosts lets any of them publish ``/openral/safe_action`` (the HAL executes it),
call ``/openral/estop_reset``, or spoof ``/joint_states`` and the deadman
heartbeat. See ``docs/reference/ros-graph-security.md``.

Lives in ``openral_core`` because the launch file cannot import ``openral_cli``.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path
from typing import Final

import structlog

from openral_core.exceptions import ROSConfigError
from openral_core.ros_security import require_secure_ros_graph, ros_security_enabled

__all__ = [
    "ALLOW_NETWORK_ROS_ENV",
    "RESERVED_DOMAINS",
    "ROS_SCOPE_VARS",
    "discovery_range_is_ros_default",
    "networked_ros_scope",
    "require_host_confined_real_bringup",
    "require_host_confined_ros_scope",
    "ros_domain",
    "vendor_config_text",
]

#: Opt-in for a real robot's ROS graph to reach beyond this host. Only the exact
#: value ``"1"`` counts.
ALLOW_NETWORK_ROS_ENV: Final[str] = "OPENRAL_ALLOW_NETWORK_ROS"

#: Domains something else on a robot host already uses, so a real robot is never
#: hashed onto them (a twin, a test or a lab harness on the robot's own domain
#: is on the robot's graph):
#:
#: * ``0`` — the unset default; ``42`` — ``tools/_demo_env.sh``'s default, and
#:   never a robot's by explicit request; ``77`` — the sim's
#:   (``openral_cli._dds_scope.SIM_DOMAIN_ID``);
#: * ``50-99`` — per-PID test domains (``50 + pid % 50`` in the safety-kernel
#:   launch tests and ``tests/sim/safety``, ``60 + pid % 40`` in the OTel test),
#:   which also cover the lab harnesses' fixed domains (76, 80-89, 85, 87, 88 in
#:   ``docs/reference/dds-large-messages.md``, 90, 91, 92);
#: * ``100-230`` — the integration tests' ``ros_domain`` fixture (100-199) and the domain of
#:   each pytest run (200-230, the root ``conftest.py``).
#:
#: Exporting ``ROS_DOMAIN_ID`` still wins over all of this.
RESERVED_DOMAINS: Final[frozenset[int]] = frozenset({0, 42, 77}) | frozenset(range(50, 231))

#: The variables that decide which ROS graph a process joins, in print order.
ROS_SCOPE_VARS: Final[tuple[str, ...]] = (
    "ROS_DOMAIN_ID",
    "ROS_LOCALHOST_ONLY",
    "ROS_AUTOMATIC_DISCOVERY_RANGE",
    "ROS_STATIC_PEERS",
    "ROS_DISCOVERY_SERVER",
    "ROS_SECURITY_ENABLE",
    "ROS_SECURITY_STRATEGY",
    "ROS_SECURITY_KEYSTORE",
    "RMW_IMPLEMENTATION",
)

#: rcl's default range. ``source /opt/ros/jazzy/setup.bash`` also *exports* it
#: whenever it is unset (``ros_environment``'s ``1.ros_discovery.dsv``:
#: ``set-if-unset;ROS_AUTOMATIC_DISCOVERY_RANGE;SUBNET``), so in any sourced shell
#: an exported ``SUBNET`` is indistinguishable from "nobody chose anything".
_ROS_DEFAULT_RANGE: Final[str] = "SUBNET"
#: Discovery ranges that keep a graph on this host.
_HOST_CONFINED_RANGES: Final[frozenset[str]] = frozenset({"LOCALHOST", "OFF"})
#: Zenoh ignores both discovery variables and its router listens on every interface.
_ZENOH_RMW: Final[str] = "rmw_zenoh_cpp"
#: Vendor XML that adds remote peers on top of the ROS_* variables (lower-cased
#: markers): Cyclone's ``<Peers>`` / ``<Peer>``, Fast DDS's ``initialPeersList``
#: or ``discoveryServersList`` (a discovery server, as ``ROS_DISCOVERY_SERVER``).
_FASTDDS_PEER_MARKERS: Final[tuple[str, ...]] = ("initialpeerslist", "discoveryserverslist")
#: One part of ``CYCLONEDDS_URI``, as Cyclone splits it: a comment, a declaration, an inline text,
#: which ends with its first element (one that never ends is taken to the end), or a path.
_CONFIG_PART: Final[re.Pattern[str]] = re.compile(
    r"<!--.*?-->|<\?.*?\?>|<\w+[^<>]*/>|<(\w+)[^>]*>.*?</\1\s*>|<.*|[^,<]+",
    re.DOTALL | re.IGNORECASE,
)
_VENDOR_PEER_MARKERS: Final[dict[str, tuple[str, ...]]] = {
    "CYCLONEDDS_URI": ("<peer",),
    "FASTRTPS_DEFAULT_PROFILES_FILE": _FASTDDS_PEER_MARKERS,
    "FASTDDS_DEFAULT_PROFILES_FILE": _FASTDDS_PEER_MARKERS,
}


def vendor_config_text(value: str) -> str:
    """The DDS configuration a vendor variable names, joined.

    ``CYCLONEDDS_URI`` mixes inline XML documents and (``file://``) paths, separated by
    commas; the Fast DDS variables name one profiles file.

    Raises:
        OSError: A named file cannot be read.

    Example:
        >>> vendor_config_text("<CycloneDDS>a,b</CycloneDDS>,<CycloneDDS>c</CycloneDDS>")
        '<CycloneDDS>a,b</CycloneDDS><CycloneDDS>c</CycloneDDS>'
    """
    texts: list[str] = []
    # A byte that is not UTF-8 is a comment's, or DDS refuses the file: it must not end a stop.
    for match in _CONFIG_PART.finditer(value):
        if part := match.group().strip():
            path = None if part.startswith("<") else Path(part.removeprefix("file://"))
            texts.append(part if path is None else path.read_text("utf-8", errors="replace"))
    return "".join(texts)


def _vendor_peers(env: Mapping[str, str]) -> str | None:
    """Describe a DDS vendor config in ``env`` that lists peers (or can't be read), else ``None``.

    An unreadable file is reported too: what it adds is unknown, so it is not called
    host-confined.
    """
    for var, markers in _VENDOR_PEER_MARKERS.items():
        value = env.get(var, "").strip()
        if not value:
            continue
        try:
            text = vendor_config_text(value).lower()
        except OSError:
            return f"{var}={value} (unreadable, so the peers it adds are unknown)"
        if any(m in text for m in markers):
            return f"{var}={value} (its XML lists remote peers)"
    return None


def ros_domain(env: Mapping[str, str]) -> str:
    """The ROS domain ``env`` names, as rcl reads it (C's ``strtoul``, any base).

    Anything but a whole number in one of C's spellings stays as it is, so it is not taken
    for a domain (rcl reads the ``4`` of ``4_3``, and ``08`` as 0).

    Example:
        >>> [ros_domain({"ROS_DOMAIN_ID": text}) for text in ("", "+31", "0156", "0x9c", "4_3")]
        ['0', '31', '110', '156', '4_3']
    """
    text = (env.get("ROS_DOMAIN_ID") or "").strip() or "0"
    digits = text.removeprefix("+")
    if not re.fullmatch(r"0[0-7]*|[1-9][0-9]*|0[xX][0-9a-fA-F]+", digits):
        return text
    return str(int(digits, 8 if digits.isdigit() and digits[0] == "0" else 0))


def discovery_range_is_ros_default(env: Mapping[str, str]) -> bool:
    """Whether ``ROS_AUTOMATIC_DISCOVERY_RANGE`` in ``env`` is ROS's default, not a choice.

    Unset or empty is the default to rcl. ``SUBNET`` is too unless
    ``OPENRAL_ALLOW_NETWORK_ROS=1`` is set: ``setup.bash`` exports it into every
    sourced shell, so the variable alone cannot say an operator chose the LAN —
    the OpenRAL opt-in can. Every other value (``LOCALHOST``, ``OFF``,
    ``SYSTEM_DEFAULT``) is something ROS never exports, so it is a choice.
    ``ROS_LOCALHOST_ONLY`` is not consulted; callers that honour it check it first.

    Example:
        >>> discovery_range_is_ros_default({"ROS_AUTOMATIC_DISCOVERY_RANGE": "SUBNET"})
        True
        >>> discovery_range_is_ros_default(
        ...     {"ROS_AUTOMATIC_DISCOVERY_RANGE": "SUBNET", ALLOW_NETWORK_ROS_ENV: "1"}
        ... )
        False
        >>> discovery_range_is_ros_default({"ROS_AUTOMATIC_DISCOVERY_RANGE": "LOCALHOST"})
        False
    """
    discovery = env.get("ROS_AUTOMATIC_DISCOVERY_RANGE", "").strip().upper()
    if not discovery:
        return True
    return discovery == _ROS_DEFAULT_RANGE and env.get(ALLOW_NETWORK_ROS_ENV) != "1"


def networked_ros_scope(env: Mapping[str, str]) -> str | None:
    """Describe the scope when ``env`` lets the graph reach other hosts, else ``None``.

    Reads ``env`` as rcl (Jazzy) does: an unset or empty
    ``ROS_AUTOMATIC_DISCOVERY_RANGE`` is ``SUBNET``; any ``ROS_STATIC_PEERS``
    reaches out; ``ROS_LOCALHOST_ONLY=1`` overrides both ("'automatic_discovery_range'
    and 'static_peers' will be ignored"). Whatever those say, a Fast DDS
    ``ROS_DISCOVERY_SERVER``, ``RMW_IMPLEMENTATION=rmw_zenoh_cpp`` (which reads
    neither variable; its router listens on every interface), or a vendor XML
    config that lists peers (``CYCLONEDDS_URI`` ``<Peers>``, a Fast DDS profiles
    file's ``initialPeersList`` or ``discoveryServersList``; an unreadable one
    counts too) reaches other hosts.

    Example:
        >>> networked_ros_scope({"ROS_AUTOMATIC_DISCOVERY_RANGE": "LOCALHOST"}) is None
        True
        >>> networked_ros_scope({}) is None
        False
    """
    if env.get("RMW_IMPLEMENTATION", "").strip() == _ZENOH_RMW:
        return f"RMW_IMPLEMENTATION={_ZENOH_RMW} (no discovery-range confinement)"
    server = env.get("ROS_DISCOVERY_SERVER", "").strip()
    if server:
        return f"ROS_DISCOVERY_SERVER={server}"
    vendor = _vendor_peers(env)
    if vendor is not None:
        return vendor
    if env.get("ROS_LOCALHOST_ONLY", "").strip() == "1":
        return None
    discovery = env.get("ROS_AUTOMATIC_DISCOVERY_RANGE", "").strip().upper()
    peers = env.get("ROS_STATIC_PEERS", "").strip()
    if not peers and discovery in _HOST_CONFINED_RANGES:
        return None
    return (
        f"ROS_AUTOMATIC_DISCOVERY_RANGE={discovery or '(unset = SUBNET)'} "
        f"ROS_STATIC_PEERS={peers or '(unset)'}"
    )


def require_host_confined_ros_scope(env: Mapping[str, str]) -> str | None:
    """Refuse a networked ROS scope for a real robot unless ``env`` opts in and runs SROS2.

    Args:
        env: The environment the robot's graph runs under. The opt-in
            (``OPENRAL_ALLOW_NETWORK_ROS=1``) is read from it too.

    Returns:
        ``None`` when the scope is host-confined; the scope description when it
        is networked and opted in, so the caller logs the hazard.

    Raises:
        ROSConfigError: A networked scope without the opt-in or without SROS2
            Enforce (ADR-0130), or ``ROS_SECURITY_ENABLE=true`` with a keystore
            ``require_secure_ros_graph`` refuses.

    Example:
        >>> require_host_confined_ros_scope({"ROS_LOCALHOST_ONLY": "1"}) is None
        True
    """
    if (
        env.get("ROS_LOCALHOST_ONLY", "").strip() != "1"
        and env.get("ROS_AUTOMATIC_DISCOVERY_RANGE", "").strip().upper() == "OFF"
    ):
        # Jazzy's OFF hides nodes even from each other on this host: the robot's
        # lifecycle nodes would never find one another.
        raise ROSConfigError(
            "ROS_AUTOMATIC_DISCOVERY_RANGE=OFF stops a real robot's own nodes from "
            "discovering each other; use LOCALHOST to keep the graph on this host."
        )
    if ros_security_enabled(env):
        # A secured graph is checked whatever its scope: a broken keystore must
        # fail here, not as nodes that silently never join.
        require_secure_ros_graph(env)
    scope = networked_ros_scope(env)
    if scope is None:
        return None
    if env.get(ALLOW_NETWORK_ROS_ENV) != "1":
        raise ROSConfigError(
            f"refusing to start a real robot on a ROS graph that reaches other hosts "
            f"({scope}). Any host that can discover this graph can publish "
            f"/openral/safe_action (the HAL executes it), call /openral/estop_reset, "
            f"and spoof /joint_states. Keep the graph on this "
            f"host with ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST and no ROS_STATIC_PEERS "
            f"(`openral deploy run` sets this by default; sourcing ROS's setup.bash "
            f"exports SUBNET when the range is unset, so a hand-run launch must export "
            f"LOCALHOST itself), or, when the graph must span "
            f"machines, set {ALLOW_NETWORK_ROS_ENV}=1, run it under SROS2 "
            f"(`openral security init <robot_id>`) and export the same ROS_DOMAIN_ID on "
            f"every host.",
        )
    if env.get("RMW_IMPLEMENTATION", "").strip() == _ZENOH_RMW:
        # ADR-0130: Zenoh's access control is its own session/router config, not the
        # DDS keystore, so a valid keystore says nothing about who may join a Zenoh graph.
        raise ROSConfigError(
            f"refusing to start a real robot on a networked {_ZENOH_RMW} graph: SROS2 "
            f"enclaves secure DDS only. Use rmw_cyclonedds_cpp or rmw_fastrtps_cpp with "
            f"`openral security init`, or keep the Zenoh graph on this host."
        )
    if not ros_security_enabled(env):
        # ADR-0130: the opt-in alone is not enough; there is no unsecured networked cell.
        raise ROSConfigError(
            f"refusing to start a real robot on a networked ROS graph ({scope}) without "
            f"SROS2: {ALLOW_NETWORK_ROS_ENV}=1 acknowledges the network but does not stop a "
            f"peer from publishing /openral/safe_action. Run `openral security init "
            f"<robot_id>` and export ROS_SECURITY_ENABLE=true, ROS_SECURITY_STRATEGY=Enforce "
            f"and ROS_SECURITY_KEYSTORE on every host."
        )
    return scope


def require_host_confined_real_bringup(
    launch: str, env: Mapping[str, str], *, included_by_deploy: bool
) -> None:
    """The gate every in-tree vendor ``real_bringup`` launch runs before composing any node.

    Applies ``require_host_confined_ros_scope`` to ``env`` (the launch's own
    ``os.environ``: its nodes inherit it). An opted-in networked scope is logged
    (``ros_graph_scope.real_bringup_networked``) only on a hand run: under
    ``deploy_e2e.launch.py`` its own gate is the one emitter per deploy (#558).

    Args:
        launch: The bringup's package name, logged with the hazard.
        env: The environment the bringup's nodes run under.
        included_by_deploy: Whether ``deploy_e2e.launch.py`` included the bringup
            (its ``hal_mode`` launch configuration is set).

    Raises:
        ROSConfigError: Whatever ``require_host_confined_ros_scope`` refuses.

    Example:
        >>> require_host_confined_real_bringup(
        ...     "openral_hal_openarm",
        ...     {"ROS_AUTOMATIC_DISCOVERY_RANGE": "LOCALHOST"},
        ...     included_by_deploy=False,
        ... )
    """
    scope = require_host_confined_ros_scope(env)
    if scope is not None and not included_by_deploy:
        structlog.get_logger(__name__).warning(
            "ros_graph_scope.real_bringup_networked",
            launch=launch,
            scope=scope,
            hazard="every host on this network can command the robot",
        )
