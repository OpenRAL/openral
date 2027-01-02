# SPDX-License-Identifier: Apache-2.0
"""Bind a host-only ROS graph's DDS sockets to loopback.

``ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST`` (and ``ROS_LOCALHOST_ONLY=1``) only limit
whom a participant announces itself to, which does not keep out another computer that
addresses this one directly. ``bind_host_only_graph`` does: it is the one place that
decides the binding. The deploys, the operator commands, and (through ``bind_robot_graph``)
OpenRAL's launch files, the HAL and the E-STOP nodes call it before their first
``rclpy.init()``, because a Cyclone process that is not bound cannot reach one that is. Any
other process needs ``openral deploy env``.

* **Cyclone DDS** gets ``CYCLONEDDS_URI`` with 127.0.0.1 as its only interface.
  Its receive sockets stay on every address, so the binding also sets a discovery tag
  that processes on this host compute; a participant without it is ignored.
* **Fast DDS** gets ``fastdds_host_only.xml``: the deploy's large-data profile with
  the UDP transport's ``interfaceWhiteList`` set to 127.0.0.1, and
  ``SKIP_DEFAULT_XML_FILE=1``, so that no profiles file in the working directory is
  loaded besides it.

``require_loopback_sockets`` then checks the result on the HAL's own sockets, and
``require_closed_launch_graph`` before a launch starts anything.

An operator's own DDS configuration is merged when it does not conflict, and refused
with the lines to change when it does. It is never replaced.
"""

from __future__ import annotations

import hashlib
import re
import shlex
import subprocess
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from collections.abc import Mapping, MutableMapping
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import Final

from openral_core.exceptions import ROSConfigError
from openral_core.ros_graph_scope import (
    ALLOW_NETWORK_ROS_ENV,
    ROS_SCOPE_VARS,
    discovery_range_is_ros_default,
    networked_ros_scope,
    ros_domain,
    vendor_config_text,
)
from openral_core.ros_security import ENCLAVE_OVERRIDE_ENV, ros_security_enabled

__all__ = [
    "CYCLONEDDS_URI_ENV",
    "CYCLONE_CONFIG",
    "FASTDDS_HOST_ONLY_PROFILE",
    "FASTDDS_PROFILES_ENV",
    "FASTDDS_SKIP_DEFAULT_ENV",
    "bind_host_only_graph",
    "bind_launch_graph",
    "bind_robot_graph",
    "own_cyclone_uri",
    "own_dds_configuration",
    "require_closed_launch_graph",
    "require_loopback_sockets",
    "scope_prefix",
    "unbind_host_only_graph",
]

#: Cyclone DDS's configuration: inline XML or files, comma-separated.
CYCLONEDDS_URI_ENV: Final[str] = "CYCLONEDDS_URI"
#: 99 programs, each announcing itself once a second (why: ``openral_cli._cyclone``). Why 99:
#: Cyclone's ports are ``7410 + 250 * domain + 2 * index``, so 119 is the last index that stays
#: inside its own domain, and every announcement goes to every possible index, so a higher limit
#: costs CPU all the time. The largest deploy we ship has about 35 programs, and more while it
#: starts.
CYCLONE_CONFIG: Final[str] = (
    "<CycloneDDS><Domain><Discovery>"
    "<MaxAutoParticipantIndex>99</MaxAutoParticipantIndex><SPDPInterval>1s</SPDPInterval>"
    "</Discovery>"
    # ``max`` alone: a computer that allows less gives what it has, and the program still starts.
    '<Internal><SocketReceiveBufferSize max="4MB"/></Internal>'
    "</Domain></CycloneDDS>"
)
#: The env var Fast DDS 2.x (Jazzy) reads its default XML profile from, once per process.
FASTDDS_PROFILES_ENV: Final[str] = "FASTRTPS_DEFAULT_PROFILES_FILE"
#: ``1`` keeps Fast DDS from also loading ``_FASTDDS_DEFAULT_FILE`` from the working directory.
FASTDDS_SKIP_DEFAULT_ENV: Final[str] = "SKIP_DEFAULT_XML_FILE"
_FASTDDS_DEFAULT_FILE: Final[str] = "DEFAULT_FASTRTPS_PROFILES.xml"
#: The deploy's large-data profile, bound to loopback.
FASTDDS_HOST_ONLY_PROFILE: Final[Path] = Path(__file__).with_name("fastdds_host_only.xml")
#: Profiles OpenRAL ships, by name: a path into another checkout is still ours to replace.
_OUR_FASTDDS_PROFILES: Final[frozenset[str]] = frozenset(
    {FASTDDS_HOST_ONLY_PROFILE.name, "fastdds_large_data.xml"}
)

#: What a UDPv4 ``<transport_descriptor>`` may hold (Fast DDS 2.14's XSD) that opens no other
#: interface than ``interfaceWhiteList`` names. ``interfaces`` (its newer list) is not read.
_FASTDDS_UDP_ELEMENTS: Final[frozenset[str]] = frozenset(
    {
        "transport_id", "type", "sendBufferSize", "receiveBufferSize", "TTL", "non_blocking_send",
        "maxMessageSize", "maxInitialPeersRange", "interfaceWhiteList", "output_port",
        "default_reception_threads", "reception_threads",
    }
)  # fmt: skip

_CYCLONE_RMW: Final[str] = "rmw_cyclonedds_cpp"
_FASTDDS_RMWS: Final[frozenset[str]] = frozenset({"rmw_fastrtps_cpp", "rmw_fastrtps_dynamic_cpp"})
_LOOPBACK_INTERFACE: Final[str] = (
    '<General><Interfaces><NetworkInterface address="127.0.0.1"/></Interfaces></General>'
)
_IPV4_HEX_DIGITS: Final[int] = 8
#: What a socket on every address has: IPv4, and IPv6 as ``/proc`` writes it.
_EVERY_ADDRESS: Final[frozenset[str]] = frozenset({"0.0.0.0", "0" * 32})
#: Random per boot, readable by every local user and container, never sent off the host.
_BOOT_ID: Final[Path] = Path("/proc/sys/kernel/random/boot_id")
#: The fragment ``_cyclone_fragment`` writes, wherever it sits in ``CYCLONEDDS_URI``.
_OUR_CYCLONE_FRAGMENT: Final[re.Pattern[str]] = re.compile(
    r",?<CycloneDDS><Domain>"
    rf"(?:{re.escape(_LOOPBACK_INTERFACE)})?"
    r"(?:<Discovery><Tag>openral-[0-9a-f]+</Tag></Discovery>)?"
    r"</Domain></CycloneDDS>"
)


def bind_host_only_graph(env: MutableMapping[str, str]) -> bool:
    """Bind DDS to loopback in ``env`` when its ROS scope is host-only, in place.

    Host-only is ``openral_core.ros_graph_scope.networked_ros_scope(env) is None``. On
    a networked scope the binding is removed instead, so a shell that carried it can
    still opt in to the network. Calling it again changes nothing, except that a
    binding from before a reboot is renewed. Without ``RMW_IMPLEMENTATION`` both DDS
    vendors are bound, since which one runs depends on what is installed. Cyclone also gets
    ``CYCLONE_CONFIG`` unless the operator has a configuration: with its own limit of 32
    programs, a stop source started by hand beside a large deploy would not start.

    Args:
        env: A process environment, before that process's first ``rclpy.init()``.

    Returns:
        Whether ``env`` changed.

    Raises:
        ROSConfigError: The operator's own DDS configuration conflicts with the
            binding, or the RMW is one this module cannot bind. ``env`` is untouched.

    Example:
        >>> env = {
        ...     "ROS_AUTOMATIC_DISCOVERY_RANGE": "LOCALHOST",
        ...     "RMW_IMPLEMENTATION": "rmw_cyclonedds_cpp",
        ... }
        >>> bind_host_only_graph(env), "127.0.0.1" in env["CYCLONEDDS_URI"]
        (True, True)
        >>> bind_host_only_graph(env)
        False
        >>> bind_host_only_graph({"ROS_AUTOMATIC_DISCOVERY_RANGE": "SUBNET"})
        False
    """
    if networked_ros_scope(env) is not None:
        return unbind_host_only_graph(env)
    rmw = env.get("RMW_IMPLEMENTATION", "").strip()
    if rmw and rmw != _CYCLONE_RMW and rmw not in _FASTDDS_RMWS:
        raise ROSConfigError(
            f"cannot keep the ROS graph on this host with RMW_IMPLEMENTATION={rmw}: OpenRAL "
            f"binds only Cyclone DDS and Fast DDS to loopback. Use {_CYCLONE_RMW} or "
            f"rmw_fastrtps_cpp."
        )
    bound: dict[str, str] = {}
    if rmw in ("", _CYCLONE_RMW):
        bound[CYCLONEDDS_URI_ENV] = _bound_cyclone_uri(env.get(CYCLONEDDS_URI_ENV, ""))
    if rmw != _CYCLONE_RMW:
        bound[FASTDDS_PROFILES_ENV] = _bound_fastdds_profile(env.get(FASTDDS_PROFILES_ENV, ""))
        bound[FASTDDS_SKIP_DEFAULT_ENV] = "1"
        if env.get(FASTDDS_SKIP_DEFAULT_ENV) != "1" and Path(_FASTDDS_DEFAULT_FILE).exists():
            print(  # stderr: `openral deploy env`'s stdout is evaluated by a shell
                f"openral: ignoring {Path(_FASTDDS_DEFAULT_FILE).absolute()}: this ROS graph is "
                f"set to this host only. Name your profile in {FASTDDS_PROFILES_ENV} instead.",
                file=sys.stderr,
            )
    changed = any(env.get(key) != value for key, value in bound.items())
    env.update(bound)
    return changed


def bind_robot_graph(env: MutableMapping[str, str]) -> bool:
    """Put a process started by hand on the graph an ``openral deploy`` in ``env`` runs on.

    The deploy's own rule: ROS's default range becomes ``LOCALHOST``, then the binding.
    ``setup.bash`` exports ``SUBNET`` into every sourced shell, so ``bind_host_only_graph``
    alone would leave such a process unbound, and on Cyclone DDS it would find nobody.

    Args:
        env: A process environment, before that process's first ``rclpy.init()``.

    Returns:
        Whether ``env`` changed.

    Raises:
        ROSConfigError: Whatever ``bind_host_only_graph`` refuses, or SROS2 is on with the
            default range: the robot may then be on another computer, and a wrong guess
            would reach nobody. ``env`` is untouched.

    Example:
        >>> env = {"ROS_AUTOMATIC_DISCOVERY_RANGE": "SUBNET"}
        >>> bind_robot_graph(env), env["ROS_AUTOMATIC_DISCOVERY_RANGE"]
        (True, 'LOCALHOST')
    """
    if env.get("ROS_LOCALHOST_ONLY", "").strip() == "1" or not discovery_range_is_ros_default(env):
        return bind_host_only_graph(env)
    if ros_security_enabled(env):
        raise ROSConfigError(
            "SROS2 is on, but this terminal does not say where the robot's ROS graph is. "
            "Robot on this computer only: export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST. "
            f"Graph over the network: export ROS_AUTOMATIC_DISCOVERY_RANGE=SUBNET "
            f"{ALLOW_NETWORK_ROS_ENV}=1."
        )
    scoped = {**env, "ROS_AUTOMATIC_DISCOVERY_RANGE": "LOCALHOST"}
    bind_host_only_graph(scoped)  # raises before `env` is touched
    for name in set(env) - set(scoped):  # an old binding, on a graph that reaches other hosts
        del env[name]
    env.update(scoped)
    return True


def unbind_host_only_graph(env: MutableMapping[str, str]) -> bool:
    """Remove the binding from ``env``, keeping the operator's own part.

    ``CYCLONE_CONFIG`` stays: it selects no interface, and fits a networked graph too.

    Args:
        env: The environment, updated in place.

    Returns:
        Whether ``env`` changed.

    Example:
        >>> env = {"ROS_LOCALHOST_ONLY": "1"}
        >>> bind_host_only_graph(env), unbind_host_only_graph(env), sorted(env)
        (True, True, ['CYCLONEDDS_URI', 'ROS_LOCALHOST_ONLY'])
        >>> env["CYCLONEDDS_URI"] == CYCLONE_CONFIG
        True
    """
    changed = False
    uri = env.get(CYCLONEDDS_URI_ENV, "")
    own = own_cyclone_uri(uri)
    if own != uri:
        changed = True
        if own:
            env[CYCLONEDDS_URI_ENV] = own
        else:
            del env[CYCLONEDDS_URI_ENV]
    if Path(env.get(FASTDDS_PROFILES_ENV, "")).name == FASTDDS_HOST_ONLY_PROFILE.name:
        changed = True
        del env[FASTDDS_PROFILES_ENV]
        env.pop(FASTDDS_SKIP_DEFAULT_ENV, None)
    return changed


def own_cyclone_uri(uri: str) -> str:
    """``CYCLONEDDS_URI`` without the binding: what was there before it.

    Example:
        >>> env = {"ROS_LOCALHOST_ONLY": "1", "CYCLONEDDS_URI": "<CycloneDDS/>"}
        >>> bind_host_only_graph(env), own_cyclone_uri(env["CYCLONEDDS_URI"])
        (True, '<CycloneDDS/>')
    """
    return _OUR_CYCLONE_FRAGMENT.sub("", uri).strip()


def require_loopback_sockets(env: Mapping[str, str], *, rmw: str, only_ros: bool = False) -> None:
    """Refuse a host-only robot whose DDS sockets are open to the network all the same.

    The binding is configuration, and a DDS library may read more of that than OpenRAL
    knows. So look at the result: call it in the robot's own process once its ROS node runs
    and before it touches a motor. Fast DDS must receive on 127.* only. Cyclone DDS receives
    on every address and ignores strangers by its discovery tag, so there only the address
    it sends from is checked. A vendor SDK's link to its robot looks just like that one, so
    beside a loopback address another one is not refused: a throwaway node under ``env``
    decides (``require_closed_launch_graph``). Without ``/proc`` (not Linux) nothing is checked.

    Args:
        env: This process's environment.
        rmw: ``rclpy.get_rmw_implementation_identifier()``.
        only_ros: Nothing but ROS opened a socket in this process.

    Raises:
        ROSConfigError: ``env`` is host-only and a DDS socket is not on loopback, or that
            node did not start.

    Example:
        >>> networked = {"ROS_AUTOMATIC_DISCOVERY_RANGE": "SUBNET"}
        >>> require_loopback_sockets(networked, rmw="rmw_fastrtps_cpp")
    """
    if networked_ros_scope(env) is not None or not Path("/proc/self/net/udp").exists():
        return
    sockets = _own_udp_sockets()
    if rmw == _CYCLONE_RMW:
        # An open Cyclone always holds a socket on the network address that it sends from.
        sending = {address for address, _port in sockets} - _EVERY_ADDRESS
        network = sorted(address for address in sending if not address.startswith("127."))
        if len(network) == len(sending):
            found = "it sends from no loopback address"
        elif not network:
            return
        elif not only_ros:
            require_closed_launch_graph(env)
            return
        else:
            found = f"it sends from {', '.join(network)}"
    else:
        network = [a for a in _dds_receivers(env, sockets) if not a.startswith("127.")]
        if not network:
            return
        found = f"it receives on {', '.join(network)}"
    raise ROSConfigError(
        f"this robot is set to this host only, but its DDS is open to the network: {found}. "
        f"Start it with `openral deploy run`, or run "
        f'`eval "$(openral deploy env --robot <robot_id>)"` in this terminal first.'
    )


def _dds_ports(env: Mapping[str, str]) -> range:
    """The UDP ports DDS uses for ``env``'s domain (RTPS: 7400, and 250 per domain)."""
    domain = ros_domain(env)
    if not re.fullmatch(r"0|[1-9]\d*", domain):
        raise ROSConfigError(f"ROS_DOMAIN_ID={domain} is not a number that ROS accepts")
    first = 7400 + 250 * int(domain)
    return range(first, first + 250)


def _dds_receivers(env: Mapping[str, str], sockets: set[tuple[str, int]]) -> list[str]:
    """The addresses on which ``sockets`` listen as a DDS node of ``env``'s domain does."""
    # DDS listens on ports in pairs (even, odd). A socket it only sends from has a random
    # port, which on a high domain falls among these now and then, but alone.
    ports, held = _dds_ports(env), {port for _address, port in sockets}
    return sorted({a for a, port in sockets if port in ports and port ^ 1 in held})


def _own_udp_sockets() -> set[tuple[str, int]]:
    """``(address, port)`` of every UDP socket this process holds; an IPv6 address in hex."""
    inodes = set()
    for descriptor in Path("/proc/self/fd").iterdir():
        try:
            target = str(descriptor.readlink())
        except OSError:  # closed meanwhile
            continue
        if target.startswith("socket:["):
            inodes.add(target[8:-1])
    sockets = set()
    for table in (Path("/proc/self/net/udp"), Path("/proc/self/net/udp6")):
        for line in table.read_text().splitlines()[1:] if table.exists() else ():
            fields = line.split()
            address, port = fields[1].split(":")
            if fields[9] in inodes:
                if len(address) == _IPV4_HEX_DIGITS:  # little-endian
                    address = ".".join(str(byte) for byte in bytes.fromhex(address)[::-1])
                sockets.add((address, int(port, 16)))
    return sockets


def bind_launch_graph(env: MutableMapping[str, str], *, launch: str) -> None:
    """``bind_robot_graph`` for a launch file run by hand: bind, and say so.

    ``openral deploy`` binds the environment it launches with, so there this does
    nothing. A hand run gets the binding here, before the launch composes a node,
    and prints what every other terminal needs: one without it cannot reach the
    robot on Cyclone DDS, not even to stop it. A hand run needs the Python that has OpenRAL:
    ``uv run python "$(which ros2)" launch <package> <file>``; plain ``ros2`` uses the system's.

    Args:
        env: The launch's own ``os.environ``; its nodes inherit it.
        launch: What to call the launch in the message.

    Raises:
        ROSConfigError: Whatever ``bind_robot_graph`` refuses, or this process
            already runs a ROS node, which would stay unbound.

    Example:
        >>> networked = {"ROS_AUTOMATIC_DISCOVERY_RANGE": "SUBNET", ALLOW_NETWORK_ROS_ENV: "1"}
        >>> bind_launch_graph(networked, launch="demo")
    """
    if not bind_robot_graph(env):
        return
    rclpy = sys.modules.get("rclpy")
    # launch_ros runs its node in an rclpy context of its own, which `rclpy.ok()` does not see
    # and a launch file has no handle to at the top: that node's sockets show it.
    here = Path("/proc/self/net/udp").exists() and _dds_receivers(env, _own_udp_sockets())
    if here or (rclpy is not None and rclpy.ok()):
        raise ROSConfigError(
            f"{launch}: a ROS node already runs in this launch without the loopback binding. "
            f'Run `eval "$(openral deploy env)"` in this terminal and launch again.'
        )
    if networked_ros_scope(env) is None:
        print(
            f"[{launch}] to stop the robot from a terminal: {scope_prefix(env)}openral estop\n"
            f"[{launch}] this graph is on this host only (DDS bound to loopback). A terminal "
            f"that runs `ros2` against it needs\n"
            f'[{launch}]   eval "$({scope_prefix(env)}openral deploy env)"\n'
            f"[{launch}] first. `openral` commands on the same ROS_DOMAIN_ID and range do this "
            f"themselves.",
            flush=True,
        )


def own_dds_configuration(env: Mapping[str, str]) -> dict[str, str]:
    """The DDS configuration in ``env`` that is the operator's, not OpenRAL's.

    Its ``<Tag>`` or peers decide who hears a command, so a printed command has to carry it.
    OpenRAL's own is set by every ``openral`` command.

    Example:
        >>> own_dds_configuration({"FASTRTPS_DEFAULT_PROFILES_FILE": "/etc/site.xml"})
        {'FASTRTPS_DEFAULT_PROFILES_FILE': '/etc/site.xml'}
        >>> own_dds_configuration({"CYCLONEDDS_URI": CYCLONE_CONFIG})
        {}
    """
    own: dict[str, str] = {}
    if (uri := own_cyclone_uri(env.get(CYCLONEDDS_URI_ENV, ""))) not in ("", CYCLONE_CONFIG):
        own[CYCLONEDDS_URI_ENV] = uri
    profile = env.get(FASTDDS_PROFILES_ENV, "").strip()
    # One of our names is ours too, unless it is a bound file elsewhere: that one stays in use.
    kept = Path(profile) != FASTDDS_HOST_ONLY_PROFILE and not _fastdds_leaves_host(Path(profile))
    if profile and (kept or Path(profile).name not in _OUR_FASTDDS_PROFILES):
        own[FASTDDS_PROFILES_ENV] = profile
    return own


def scope_prefix(env: Mapping[str, str]) -> str:
    """What picks ``env``'s ROS graph, as an assignment prefix for an ``openral`` command.

    Example:
        >>> scope_prefix({"ROS_AUTOMATIC_DISCOVERY_RANGE": "LOCALHOST"})
        'ROS_DOMAIN_ID=0 '
    """
    scope = {key: env[key].strip() for key in ROS_SCOPE_VARS if env.get(key, "").strip()}
    # Always the domain: unset is 0 to ROS and the sim's to an `openral` command.
    scope = {"ROS_DOMAIN_ID": "0", **scope}
    if scope.get("ROS_AUTOMATIC_DISCOVERY_RANGE") == "LOCALHOST":  # the commands' default
        del scope["ROS_AUTOMATIC_DISCOVERY_RANGE"]
    if networked_ros_scope(env) is not None:
        scope[ALLOW_NETWORK_ROS_ENV] = "1"  # without it the command would confine itself
    scope |= own_dds_configuration(env)
    return "".join(f"{key}={shlex.quote(value)} " for key, value in scope.items())


#: Starts one participant under the launch's environment and checks its sockets.
_SOCKET_PROBE: Final[str] = """
import sys
sys.path[:] = sys.argv[1:]  # the launch's: it may have added the OpenRAL venv itself
del sys.argv[1:]
import os
import rclpy
from openral_core.dds_loopback import require_loopback_sockets
from openral_core.exceptions import ROSConfigError
rclpy.init()
node = rclpy.create_node(
    "openral_graph_check", enable_rosout=False, start_parameter_services=False
)
try:
    require_loopback_sockets(
        os.environ, rmw=rclpy.get_rmw_implementation_identifier(), only_ros=True
    )
except ROSConfigError as exc:
    print("OPENRAL_GRAPH_OPEN", exc, flush=True)
else:
    print("OPENRAL_GRAPH_CLOSED", flush=True)
os._exit(0)
"""


def require_closed_launch_graph(env: Mapping[str, str]) -> None:
    """``require_loopback_sockets`` for a launch, before it starts anything.

    A vendor ``ros2_control`` opens the motors itself and does not wait for the HAL's own
    check. So one throwaway node runs in ``env`` first. A result is kept for the process, also
    for another SROS2 enclave, which changes no socket: a vendor bringup inside a deploy starts
    once the kernel is not stopped, and a second check there would leave time for a stop that
    the bringup does not see.

    Args:
        env: The launch's environment, already bound.

    Raises:
        ROSConfigError: ``env`` is host-only and that node's DDS was open to the network, or
            the node did not start.

    Example:
        >>> require_closed_launch_graph({"ROS_AUTOMATIC_DISCOVERY_RANGE": "SUBNET"})
    """
    if networked_ros_scope(env) is None:
        rest = {name: value for name, value in env.items() if name != ENCLAVE_OVERRIDE_ENV}
        _probe_sockets(_ProbeEnv(tuple(sorted(rest.items())), env.get(ENCLAVE_OVERRIDE_ENV)))


@dataclass(frozen=True)
class _ProbeEnv:
    """An environment, equal to one that differs in the SROS2 enclave alone."""

    rest: tuple[tuple[str, str], ...]
    enclave: str | None = field(compare=False)


@cache
def _probe_sockets(probe: _ProbeEnv) -> None:
    env = dict(probe.rest)
    if probe.enclave is not None:
        env[ENCLAVE_OVERRIDE_ENV] = probe.enclave
    try:
        done = subprocess.run(
            # Not "", the working directory.
            [sys.executable, "-c", _SOCKET_PROBE, *(entry for entry in sys.path if entry)],
            env=env, capture_output=True, text=True, timeout=60, check=False,
        )  # fmt: skip
        said = done.stdout + done.stderr
    except (OSError, subprocess.SubprocessError) as exc:
        said = str(exc)
    if "OPENRAL_GRAPH_CLOSED" in said:
        return
    _, is_open, why = said.partition("OPENRAL_GRAPH_OPEN ")
    if is_open:
        raise ROSConfigError(why.splitlines()[0])
    raise ROSConfigError(
        "cannot check that this robot's DDS stays on this computer, so nothing is started: a "
        f"ROS node did not start ({' '.join(said.split())[-400:] or 'no output'})"
    )


def _host_tag() -> str | None:
    """A discovery tag every process on this host computes and no other host can."""
    try:
        boot_id = _BOOT_ID.read_text().strip()
    except OSError:  # not Linux: the binding still leaves other hosts unanswered
        return None
    return f"openral-{hashlib.sha256(boot_id.encode()).hexdigest()[:32]}"


def _cyclone_fragment(*, interface: bool, tag: str | None) -> str:
    parts = _LOOPBACK_INTERFACE if interface else ""
    if tag is not None:
        parts += f"<Discovery><Tag>{tag}</Tag></Discovery>"
    return f"<CycloneDDS><Domain>{parts}</Domain></CycloneDDS>" if parts else ""


def _bound_cyclone_uri(uri: str) -> str:
    """The operator's ``CYCLONEDDS_URI``, or ``CYCLONE_CONFIG``, with the loopback fragment."""
    own = own_cyclone_uri(uri)
    text = _cyclone_config_text(own)
    # ElementTree cannot read a comma-separated list or Cyclone's ${VAR}: look for elements.
    interfaces = re.findall(r"<networkinterface\b([^>]*)>", text)
    if re.search(r"""<domain\b[^>]*\bid\s*=\s*["'](?!any["'])""", text) and (
        "<tag" in text or interfaces
    ):
        raise ROSConfigError(
            f"{CYCLONEDDS_URI_ENV}={uri} sets <Tag> or <NetworkInterface> for one <Domain Id=...> "
            f"only, so OpenRAL cannot tell what this robot's domain gets. Remove the Id, or write "
            f'<Domain Id="any">.'
        )
    if "<networkinterfaceaddress" in text or any(
        not re.search(r"""(?:address\s*=\s*["']127\.|name\s*=\s*["']lo["'])""", attributes)
        for attributes in interfaces
    ):
        raise ROSConfigError(
            f"{CYCLONEDDS_URI_ENV}={uri} selects a network interface, but this ROS graph is set "
            f"to this host only. Remove <Interfaces> (or <NetworkInterfaceAddress>) from it, or "
            f'write <NetworkInterface address="127.0.0.1"/>; the rest of the file is kept.'
        )
    # An empty <Tag> is Cyclone's default, no tag at all; the one appended here then wins.
    tag = None if re.search(r"<tag\s*>\s*[^<\s]", text) else _host_tag()
    fragment = _cyclone_fragment(interface=not interfaces, tag=tag)
    return ",".join(part for part in (own or CYCLONE_CONFIG, fragment) if part)


def _cyclone_config_text(uri: str) -> str:
    """The configuration ``uri`` names, lower-cased, without comments."""
    # `networked_ros_scope` counts an unreadable file as networked: these all open.
    text = vendor_config_text(uri)
    return re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL).lower()


def _bound_fastdds_profile(value: str) -> str:
    """The profile to load: the shipped one, or the operator's when it is bound already."""
    path = Path(value.strip())
    if not value.strip():
        return str(FASTDDS_HOST_ONLY_PROFILE)
    problem = _fastdds_leaves_host(path)
    if problem is not None and path.name in _OUR_FASTDDS_PROFILES:
        return str(FASTDDS_HOST_ONLY_PROFILE)
    if problem is not None:
        raise ROSConfigError(
            f"{FASTDDS_PROFILES_ENV}={value} would open this robot's DDS on the network "
            f"({problem}), but this ROS graph is set to this host only. In that file's default "
            f"participant profile set <useBuiltinTransports>false</useBuiltinTransports>, list "
            f"one UDPv4 transport (and SHM if you want it), and give its <transport_descriptor> "
            f"<interfaceWhiteList><address>127.0.0.1</address></interfaceWhiteList>. Or unset "
            f"{FASTDDS_PROFILES_ENV} to use OpenRAL's profile ({FASTDDS_HOST_ONLY_PROFILE}), "
            f"which you can also copy as a start."
        )
    return value


def _fastdds_leaves_host(path: Path) -> str | None:
    """Why the profiles file at ``path`` lets DDS leave this host, or ``None``."""
    try:
        root = ET.parse(path).getroot()  # reason: the operator's own local file
    except (OSError, ValueError, LookupError, ET.ParseError) as exc:  # the middle two: encoding
        return f"it cannot be read: {exc}"
    for element in root.iter():
        element.tag = element.tag.rpartition("}")[2]
    defaults = [
        p for p in root.iter("participant") if p.get("is_default_profile", "").lower() == "true"
    ]
    if not defaults:
        return "it has no default participant profile, so Fast DDS uses every interface"
    descriptors = [
        ((t.findtext("transport_id") or "").strip(), t) for t in root.iter("transport_descriptor")
    ]
    names = Counter(name for name, _transport in descriptors)
    repeated = [name for name, times in names.items() if times > 1]
    if repeated:
        return f"it defines transport {repeated[0]} more than once"
    problems = (_participant_leaves_host(p, dict(descriptors)) for p in defaults)
    return next((problem for problem in problems if problem is not None), None)


def _participant_leaves_host(
    participant: ET.Element, transports: Mapping[str, ET.Element]
) -> str | None:
    """Why a default ``<participant>`` profile lets DDS leave this host, or ``None``."""
    builtin = (participant.findtext(".//useBuiltinTransports") or "true").strip().lower()
    if builtin not in ("false", "0"):
        return "its default participant profile uses the builtin transports"
    kinds = set()
    for used in participant.findall(".//userTransports/transport_id"):
        name = (used.text or "").strip()
        transport = transports.get(name)
        kind = (transport.findtext("type") or "").strip() if transport is not None else "?"
        if transport is None or kind not in ("SHM", "UDPv4"):
            return f"transport {name} is {kind}"
        problem = _udp_leaves_host(transport) if kind == "UDPv4" else None
        if problem is not None:
            return f"transport {name} {problem}"
        kinds.add(kind)
    if "UDPv4" not in kinds:
        # rmw_fastrtps then adds a UDP transport of its own, on every interface.
        return "its default participant profile has no UDPv4 transport on 127.0.0.1"
    return None


def _udp_leaves_host(transport: ET.Element) -> str | None:
    """Why a UDPv4 ``<transport_descriptor>`` is not limited to loopback, or ``None``.

    Whatever is not known here counts as a way out: Fast DDS may read it as an interface.
    """
    unknown = sorted({child.tag for child in transport} - _FASTDDS_UDP_ELEMENTS)
    if unknown:
        return f"has <{unknown[0]}>, which OpenRAL does not know"
    allowed = transport.findall("interfaceWhiteList/*")
    for entry in allowed:
        value = (entry.text or "").strip()
        loopback = value.startswith("127.") or (entry.tag == "interface" and value == "lo")
        if entry.tag not in ("address", "interface") or not loopback:
            return f"listens on <{entry.tag}>{value}</{entry.tag}>"
    return None if allowed else "listens on every interface"
