# SPDX-License-Identifier: Apache-2.0
"""SROS2 (DDS-Security) enclaves for an OpenRAL graph (ADR-0130).

A networked real cell runs under DDS-Security in Enforce mode: every
participant authenticates with an enclave's certificate and is held to that
enclave's signed permissions. The policy (rendered per robot by
``openral security init``) denies the safety surfaces — publishing
``/openral/safe_action`` or a controller's command topic, calling
``/openral/estop_reset``, cycling or re-parameterising the kernel, HAL and
E-stop producers — to every enclave that does not need them.

This module holds the enclave names and the keystore check shared by the
scope gate (``ros_graph_scope``), ``openral deploy`` and the deploy launch.
See ``docs/reference/ros-graph-security.md``.
"""

from __future__ import annotations

import email
import email.message
import os
import xml.etree.ElementTree as ET
from collections.abc import Collection, Iterator, Mapping, MutableMapping, Sequence
from fnmatch import fnmatchcase
from pathlib import Path
from typing import TYPE_CHECKING, Final

import structlog

from openral_core.exceptions import ROSConfigError

if TYPE_CHECKING:
    from openral_core.schemas import RobotDescription

__all__ = [
    "DEFAULT_ENCLAVE",
    "ENCLAVE_OVERRIDE_ENV",
    "HAL_ENCLAVE",
    "KERNEL_ENCLAVE",
    "LAUNCH_ENCLAVE",
    "OPENRAL_ENCLAVES",
    "OPERATOR_ENCLAVE",
    "ROBOT_HAL_ENV",
    "base_command_topics",
    "default_operator_enclave",
    "keystore_in_use",
    "missing_keys_hint",
    "render_sros2_policy",
    "require_secure_ros_graph",
    "ros_security_enabled",
    "running_robot_security",
    "unprotected_command_topics",
]

#: rcl reads it before ``--enclave``, so it pins one process's enclave.
ENCLAVE_OVERRIDE_ENV: Final[str] = "ROS_SECURITY_ENCLAVE_OVERRIDE"

#: The deploy sets it for its safety kernel: the robot's HAL node name. Two robots can share a
#: ROS domain, and an operator command must take the keys of the one it is meant for.
ROBOT_HAL_ENV: Final[str] = "OPENRAL_ROBOT_HAL"

#: Every process the launch does not name: vendor drivers, perception, peers.
DEFAULT_ENCLAVE: Final[str] = "/"
#: The C++ safety kernel, the only publisher of ``/openral/safe_action``.
KERNEL_ENCLAVE: Final[str] = "/openral/safety_kernel"
#: The HAL plus the vendor ``ros2_control`` bringup and scene drivers.
HAL_ENCLAVE: Final[str] = "/openral/hal"
#: ``ros2 launch`` itself and its lifecycle autostart subprocesses.
LAUNCH_ENCLAVE: Final[str] = "/openral/launch"
#: The dashboard, ``openral estop reset`` and ``openral prompt``.
OPERATOR_ENCLAVE: Final[str] = "/openral/operator"

OPENRAL_ENCLAVES: Final[tuple[str, ...]] = (
    DEFAULT_ENCLAVE,
    KERNEL_ENCLAVE,
    HAL_ENCLAVE,
    LAUNCH_ENCLAVE,
    OPERATOR_ENCLAVE,
)

#: A keystore enclave directory is usable only with all of these.
_ENCLAVE_FILES: Final[tuple[str, ...]] = (
    "cert.pem",
    "key.pem",
    "governance.p7s",
    "identity_ca.cert.pem",
    "permissions_ca.cert.pem",
    "permissions.p7s",
)


#: The safety kernel's program: how an unsecured robot, which has no enclave, is told.
_KERNEL_EXECUTABLE: Final[bytes] = b"safety_kernel_node"


def ros_security_enabled(env: Mapping[str, str]) -> bool:
    """Whether rcl runs ``env``'s nodes under DDS-Security (exactly ``"true"``, as rcl reads it).

    Example:
        >>> ros_security_enabled({"ROS_SECURITY_ENABLE": "true"})
        True
        >>> ros_security_enabled({"ROS_SECURITY_ENABLE": "1"})
        False
    """
    return env.get("ROS_SECURITY_ENABLE") == "true"


#: Writes every enclave but the kernel's must be denied in its *signed* permissions, so a
#: hand-made allow-everything keystore (``ros2 security create_enclave``) is refused.
_REQUIRED_DENIALS: Final[dict[str, frozenset[str]]] = {
    enclave: frozenset(
        {"rt/openral/safe_action"}
        # #847: a jog step moves the arm; only the operator (and the kernel) may send one.
        | ({"rt/openral/jog_step"} if enclave != OPERATOR_ENCLAVE else set())
        | (
            {
                "rq/openral/estop_resetRequest",
                "rq/openral/jog_startRequest",
                "rq/openral/jog_stopRequest",
                "rq/openral_safety_kernel/change_stateRequest",
            }
            if enclave == DEFAULT_ENCLAVE
            else set()
        )
    )
    for enclave in OPENRAL_ENCLAVES
    if enclave != KERNEL_ENCLAVE
}


#: What a keystore made before a surface was protected lacks. It still works, with a warning:
#: refusing it would stop a deployed robot from starting after an update.
_ADVISED_DENIALS: Final[frozenset[str]] = frozenset(
    {
        "rq/openral_skill_runner/change_stateRequest",
        "rq/openral_skill_runner/set_parametersRequest",
        "rq/openral_skill_runner/set_parameters_atomicallyRequest",
    }
)


def _signed_xml(p7s: Path) -> ET.Element:
    """The XML a signed keystore document carries: what DDS loads, not the unsigned copy.

    sros2 and ``openssl smime -sign -text`` write S/MIME ``multipart/signed``; the
    first part is the document. The signature itself is checked by DDS against the
    keystore's CA at participant creation.
    """
    message = email.message_from_bytes(p7s.read_bytes())
    if not message.is_multipart():
        raise ValueError("not an S/MIME multipart/signed document")
    part = message.get_payload(0)
    if not isinstance(part, email.message.Message):
        raise ValueError("signed document has no first part")
    body = part.get_payload(decode=True)
    if not isinstance(body, bytes):
        raise ValueError("signed part has no body")
    return ET.fromstring(body)


def _governance_domains(governance: ET.Element) -> set[int]:
    """The domain ids a governance document admits (``<id>`` and ``<id_range>``)."""
    domains: set[int] = set()
    for rule in governance.iter("domains"):
        for child in rule:
            if child.tag == "id" and child.text:
                domains.add(int(child.text))
            elif child.tag == "id_range":
                low = int(child.findtext("min", "0"))
                domains.update(range(low, int(child.findtext("max", str(low))) + 1))
    return domains


def require_secure_ros_graph(env: Mapping[str, str]) -> Path:
    """Refuse unless ``env`` runs the graph under SROS2 Enforce with a usable OpenRAL keystore.

    Usable: ``ROS_SECURITY_KEYSTORE`` holds every enclave in ``OPENRAL_ENCLAVES``
    with its keys and signed files, its signed governance admits ``ROS_DOMAIN_ID``
    (unset = 0), and every enclave but the kernel's has signed permissions that
    deny publishing ``/openral/safe_action`` (the default enclave also the E-stop
    reset and the kernel's ``change_state``). rcl would otherwise fail one node at
    a time, a node in a missing enclave would silently not join, or an
    allow-everything keystore would pass for a policy. A keystore made before the skill
    runner was protected passes with a warning.

    Returns:
        The keystore path.

    Raises:
        ROSConfigError: Security off, Permissive, or a missing/incomplete keystore.

    Example:
        >>> try:
        ...     require_secure_ros_graph({"ROS_SECURITY_ENABLE": "false"})
        ... except ROSConfigError:
        ...     print("refused")
        refused
    """
    remedy = "Run `openral security init <robot_id>` and export what it prints."
    if not ros_security_enabled(env) or env.get("ROS_SECURITY_STRATEGY") != "Enforce":
        raise ROSConfigError(
            "SROS2 is required here: export ROS_SECURITY_ENABLE=true and "
            "ROS_SECURITY_STRATEGY=Enforce (got "
            f"ROS_SECURITY_ENABLE={env.get('ROS_SECURITY_ENABLE', '(unset)')}, "
            f"ROS_SECURITY_STRATEGY={env.get('ROS_SECURITY_STRATEGY', '(unset)')}). {remedy}"
        )
    raw = env.get("ROS_SECURITY_KEYSTORE", "").strip()
    if not raw:
        raise ROSConfigError(f"ROS_SECURITY_KEYSTORE is not set. {remedy}")
    keystore = Path(raw).expanduser()
    enclaves = keystore / "enclaves"
    for enclave in OPENRAL_ENCLAVES:
        directory = enclaves / enclave.lstrip("/")
        missing = [f for f in _ENCLAVE_FILES if not (directory / f).is_file()]
        if missing:
            raise ROSConfigError(
                f"keystore {keystore} has no usable enclave {enclave!r} "
                f"(missing {', '.join(missing)} in {directory}). {remedy}"
            )
    governance = enclaves / "governance.p7s"
    try:
        domains = _governance_domains(_signed_xml(governance))
        for enclave, required in _REQUIRED_DENIALS.items():
            signed = enclaves / enclave.lstrip("/") / "permissions.p7s"
            denied = {
                t.text for t in _signed_xml(signed).iterfind(".//deny_rule/publish/topics/topic")
            }
            if missing_denials := sorted(required - denied):
                raise ROSConfigError(
                    f"keystore {keystore}: enclave {enclave!r}'s signed permissions do not "
                    f"deny {missing_denials}; it is not an OpenRAL policy, or one made before "
                    f"these surfaces existed (regenerate it with --force). {remedy}"
                )
            if enclave == DEFAULT_ENCLAVE and not denied >= _ADVISED_DENIALS:
                structlog.get_logger(__name__).warning(
                    "ros_security.keystore_outdated",
                    keystore=str(keystore),
                    effect="any node may change the skill runner's state or parameters",
                    remedy="stop the robot, then: openral security init <robot_id> --force",
                )
    except (OSError, ET.ParseError, ValueError) as exc:
        raise ROSConfigError(f"cannot read keystore {keystore}: {exc}. {remedy}") from exc
    from openral_core.ros_graph_scope import ros_domain  # noqa: PLC0415  # reason: a cycle

    raw_domain = ros_domain(env)
    if not raw_domain.isdigit() or str(int(raw_domain)) != raw_domain:
        raise ROSConfigError(f"ROS_DOMAIN_ID={raw_domain!r} is not a domain number.")
    domain = int(raw_domain)
    if domain not in domains:
        raise ROSConfigError(
            f"keystore {keystore} admits ROS domain(s) {sorted(domains)}, not "
            f"ROS_DOMAIN_ID={domain}; every node would fail to join. Regenerate it for this "
            f"domain: `ROS_DOMAIN_ID={domain} openral security init <robot_id> --force`."
        )
    return keystore


def unprotected_command_topics(env: Mapping[str, str], topics: Sequence[str]) -> list[str]:
    """Which of ``topics`` the keystore in ``env`` lets a participant other than the HAL publish.

    A keystore keeps the rules of the OpenRAL version that made it. ``topics`` is
    ``base_command_topics`` of the robot. Empty when SROS2 is off: there is no rule then.

    Raises:
        ROSConfigError: A signed permissions document cannot be read.

    Example:
        >>> unprotected_command_topics({}, ["/base/cmd_vel"])
        []
    """
    if not ros_security_enabled(env) or not topics:
        return []
    enclaves = Path(env.get("ROS_SECURITY_KEYSTORE", "")).expanduser() / "enclaves"
    open_topics: set[str] = set()
    for enclave in set(OPENRAL_ENCLAVES) - {KERNEL_ENCLAVE, HAL_ENCLAVE}:
        signed = enclaves / enclave.lstrip("/") / "permissions.p7s"
        try:
            rules = _signed_xml(signed).iterfind(".//deny_rule/publish/topics/topic")
            denied = {rule.text or "" for rule in rules}  # patterns, as DDS matches them
        except (OSError, ET.ParseError, ValueError) as exc:
            raise ROSConfigError(f"cannot read {signed}: {exc}") from exc
        open_topics.update(
            topic for topic in topics if not any(fnmatchcase(f"rt{topic}", d) for d in denied)
        )
    return sorted(open_topics)


def default_operator_enclave(env: MutableMapping[str, str]) -> None:
    """Put an operator CLI (estop reset, prompt, dashboard) in ``OPERATOR_ENCLAVE`` when secured.

    An exported override wins. Without security the variable is left alone.

    Example:
        >>> env = {"ROS_SECURITY_ENABLE": "true"}
        >>> default_operator_enclave(env)
        >>> env[ENCLAVE_OVERRIDE_ENV]
        '/openral/operator'
    """
    if ros_security_enabled(env):
        env.setdefault(ENCLAVE_OVERRIDE_ENV, OPERATOR_ENCLAVE)


def _kernel_processes(
    enclaves: Collection[str] = (KERNEL_ENCLAVE,),
) -> Iterator[tuple[Path, dict[str, str] | None]]:
    """``/proc/<pid>`` of every safety kernel on this host, with its environment.

    Also of every secured process in one of ``enclaves``.
    ``None`` where only the command line is readable: another user's, or one with more rights
    than this process (Linux capabilities).
    """
    for proc in Path("/proc").glob("[0-9]*"):
        named = False
        try:
            program = (proc / "cmdline").read_bytes().split(b"\0", 1)[0]
            named = program.rpartition(b"/")[2] == _KERNEL_EXECUTABLE
            readable = proc.stat().st_uid == os.getuid()
            raw = os.fsdecode((proc / "environ").read_bytes()) if readable else ""
        except PermissionError:
            readable = False
        except OSError:  # it ended
            continue
        if not readable:
            if named:
                yield proc, None
            continue
        env = dict(item.split("=", 1) for item in raw.split("\0") if "=" in item)
        if named or (ros_security_enabled(env) and env.get(ENCLAVE_OVERRIDE_ENV) in enclaves):
            yield proc, env


def _kernel_keystore(proc: Path, env: Mapping[str, str]) -> tuple[Path, Path]:
    """The keystore path of the kernel ``proc``, and where this process finds that directory."""
    path = (proc / "cwd").readlink() / env.get("ROS_SECURITY_KEYSTORE", "")
    return path, Path(f"{proc}/root{path}")


def keystore_in_use(keystore: Path) -> bool:
    """Whether a robot runs on ``keystore`` on this host, or may: its process is unreadable.

    A container's counts wherever it mounts the keystore. The HAL counts too: it drives the motors
    also when its kernel has died, and only a process with these keys can stop it.

    Example:
        >>> keystore_in_use(Path("/no/such/keystore"))
        False
    """
    if not keystore.exists():
        return False
    for proc, env in _kernel_processes((KERNEL_ENCLAVE, HAL_ENCLAVE)):
        if env is None:
            return True
        if not ros_security_enabled(env) or not env.get("ROS_SECURITY_KEYSTORE"):
            continue
        try:
            if _kernel_keystore(proc, env)[1].samefile(keystore):
                return True
        except PermissionError:
            return True
        except OSError:  # it ended, or its keystore is gone
            continue
    return False


def _kernels_on(
    domain: str, robot_hal: str | None
) -> tuple[list[tuple[Path, dict[str, str]]], bool]:
    """The safety kernels on ``domain`` not marked for another robot, and if one is unreadable."""
    from openral_core.ros_graph_scope import ros_domain  # noqa: PLC0415  # reason: a cycle

    kernels: list[tuple[Path, dict[str, str]]] = []
    foreign = False
    for proc, env in _kernel_processes():
        if env is None:
            foreign = True
        elif ros_domain(env) == ros_domain({"ROS_DOMAIN_ID": domain}) and (
            not robot_hal or env.get(ROBOT_HAL_ENV, robot_hal) == robot_hal
        ):
            kernels.append((proc, env))
    return kernels, foreign


def running_robot_security(domain: str, *, robot_hal: str | None = None) -> dict[str, str]:
    """The SROS2 variables of the robot running on ``domain`` on this host; empty if none.

    A process without the robot's keys neither sees a secured graph nor stops it, so an
    operator command takes them from the running robot instead of asking for four exports.
    The sign is the safety kernel's own process: only a secured deploy puts one in
    ``KERNEL_ENCLAVE``, and it is gone with the robot, unlike a keystore on disk, which says
    nothing about how the robot runs. Only this user's processes are read: another user's
    environment is not readable, and root must not take a keystore from one. A robot started
    by another user or on another host therefore gives no keys, nor one in a container unless
    this process is root too: then it is found, but its keystore path means nothing here.
    A domain does not name a robot: a kernel marked for another one than ``robot_hal``
    (``ROBOT_HAL_ENV``) is passed over, and when an unsecured robot's runs there too, no keys
    are given, or the caller would leave the graph of that one.

    Args:
        domain: The ``ROS_DOMAIN_ID`` to look on; empty is 0, as ROS reads it.
        robot_hal: The HAL node name of the robot meant (``openral_hal_<robot_id>``); ``None``
            for whichever runs there.

    Raises:
        ROSConfigError: The robot runs under SROS2, but its keystore is not at that path for
            this process: it is in a container, or was moved. Or several secured robots with
            different keystores run on this domain, or another user's robot runs beside ours.

    Example:
        >>> running_robot_security("not-a-domain")
        {}
    """
    names = ("ROS_SECURITY_ENABLE", "ROS_SECURITY_STRATEGY", "ROS_SECURITY_KEYSTORE")
    elsewhere = ""
    robots: list[dict[str, str]] = []
    kernels, foreign = _kernels_on(domain, robot_hal)
    if not all(ros_security_enabled(env) for _, env in kernels):
        return {}
    for proc, env in kernels:
        found = {name: env[name] for name in names if name in env}
        if "ROS_SECURITY_KEYSTORE" in found:
            path = Path(found["ROS_SECURITY_KEYSTORE"])
            try:
                path, its_own = _kernel_keystore(proc, env)
                ours = path.is_dir() and its_own.is_dir() and path.samefile(its_own)
            except PermissionError:
                ours = False
            except OSError:  # it ended
                continue
            if not ours:
                elsewhere = str(path)
                continue
            found["ROS_SECURITY_KEYSTORE"] = str(path)
        if found not in robots:
            robots.append(found)
    ours_is_meant = robot_hal and any(env.get(ROBOT_HAL_ENV) == robot_hal for _, env in kernels)
    if robots and foreign and not ours_is_meant:
        raise ROSConfigError(
            "another user, or a service with more rights, runs a robot on this computer too, and "
            "its ROS domain can't be read. Export the ROS_SECURITY_* values that the deploy of "
            "the robot you mean printed, or "
            "ROS_SECURITY_ENABLE=false if it runs without SROS2."
        )
    if len(robots) + bool(elsewhere) > 1:
        stores = sorted({elsewhere, *(r.get("ROS_SECURITY_KEYSTORE", "?") for r in robots)} - {""})
        raise ROSConfigError(
            f"more than one robot runs under SROS2 on ROS_DOMAIN_ID={domain or '0'} "
            f"({', '.join(stores)}): export "
            "the ROS_SECURITY_* values that the deploy of the one you mean printed."
        )
    if robots:
        return robots[0]
    if elsewhere:
        raise ROSConfigError(
            f"the robot on ROS_DOMAIN_ID={domain or '0'} runs under SROS2 and its keystore "
            f"{elsewhere} is not on this file system. Run the command where the robot runs: "
            "inside the container (`docker exec <name> /entrypoint.sh openral ...`). Or copy the "
            "keystore out and export the ROS_SECURITY_* values that its deploy printed, with the "
            "new path."
        )
    return {}


def missing_keys_hint(env: Mapping[str, str], *, robot_hal: str | None = None) -> str:
    """Why a process running on ``env`` may see no robot: it has no SROS2 keys. Empty with them.

    ``robot_hal`` as for ``running_robot_security``.

    Example:
        >>> missing_keys_hint({"ROS_SECURITY_ENABLE": "true"})
        ''
    """
    if ros_security_enabled(env):
        return ""
    try:
        found = running_robot_security(env.get("ROS_DOMAIN_ID", "").strip(), robot_hal=robot_hal)
    except ROSConfigError as exc:
        return f" {str(exc)[0].upper()}{str(exc)[1:]}"
    if found and (exported := env.get("ROS_SECURITY_ENABLE", "").strip()):
        return (
            f" The robot here runs under SROS2 and ROS_SECURITY_ENABLE={exported} is exported: "
            "unset it and start this again."
        )
    if found:
        return (
            " The robot here runs under SROS2 and this process started without its keys: "
            "start it again."
        )
    return (
        " A robot under SROS2 that another user, a container or another host runs is not "
        "visible without its keys: export the ROS_SECURITY_* values its deploy printed."
    )


#: Publishing these moves or releases the robot without the kernel: the kernel's
#: output, the stop release (the kernel's alone since ADR-0140), an operator jog step
#: (#847, through the kernel but the operator's alone), and the ``ros2_control`` command
#: conventions.
_COMMAND_TOPICS: Final[tuple[str, ...]] = (
    "/openral/safe_action",
    "/openral/estop_cleared",
    "/openral/jog_step",
    "/*/commands",
    "/*/joint_trajectory",
)
_COMMAND_ACTIONS: Final[tuple[str, ...]] = ("/*/follow_joint_trajectory",)
#: The joint states the kernel and the HAL check commands against.
_STATE_TOPICS: Final[tuple[str, ...]] = ("/joint_states", "/openral_hal_*/joint_states")
#: Nodes whose lifecycle or parameters gate a stop, a limit or a motor.
_PROTECTED_NODES: Final[tuple[str, ...]] = (
    "openral_safety_kernel",
    "openral_hal_*",
    "openral_deadman_watchdog",
    "openral_hardware_estop",
    "openral_human_estop_forwarder",
    "openral_compliance_recorder",
    "openral_skill_runner",
    "safety_controller",
)
_NODE_SERVICES: Final[tuple[str, ...]] = (
    "change_state",
    "set_parameters",
    "set_parameters_atomically",
)
_OPERATOR_PARAMETER_SERVICES: Final[frozenset[str]] = frozenset(
    {"/safety_controller/set_parameters", "/safety_controller/set_parameters_atomically"}
)
#: ``onboard_compute`` keys that name a vendor command or state topic.
_MANIFEST_COMMAND_KEYS: Final[tuple[str, ...]] = ("command_topic", "gripper_command_topic")
_MANIFEST_STATE_KEYS: Final[tuple[str, ...]] = ("joint_state_topic",)


def _manifest_topics(onboard_compute: Mapping[str, object], keys: tuple[str, ...]) -> list[str]:
    return [
        value
        for key in keys
        if isinstance(value := onboard_compute.get(key), str) and value.startswith("/")
    ]


def base_command_topics(description: RobotDescription) -> list[str]:
    """The topics on which the HAL sends a platform the base twist the kernel checked.

    Each is the ``cmd_vel_topic`` of ``hal.parameters`` or of a part in it
    (``PlatformBaseHAL``). One that only a scene sets is not in the manifest and not here.

    Raises:
        ROSConfigError: A topic is named after the HAL's node (``~/cmd_vel``, ``{node}/cmd_vel``).
            A rule for the name as written would protect another topic than the base listens to.

    Example:
        >>> from openral_core import RobotDescription
        >>> base_command_topics(RobotDescription.from_yaml("robots/openamrobot_v2/robot.yaml"))
        []
    """
    parameters = description.hal.parameters
    defaults = parameters.defaults if parameters is not None else {}
    parts = defaults.get("parts")
    items = parts if isinstance(parts, list) else []
    params = [defaults, *(part.get("params") for part in items if isinstance(part, dict))]
    topics = [p.get("cmd_vel_topic") for p in params if isinstance(p, dict)]
    names = [topic for topic in topics if isinstance(topic, str) and topic]
    if private := [name for name in names if "~" in name or "{" in name]:
        raise ROSConfigError(
            f"cmd_vel_topic {private[0]!r} depends on the name of the node that uses it, so SROS2 "
            "cannot protect it. Write the whole topic name, such as /base/cmd_vel."
        )
    return [f"/{name.lstrip('/')}" for name in names]


def render_sros2_policy(
    onboard_compute: Mapping[str, object], *, base_topics: Sequence[str] = ()
) -> str:
    """Render the sros2 policy (0.2.0) for one robot: the ADR-0130 enclave table.

    Each enclave denies the protected surfaces it does not need, as a client and,
    for ``estop_reset``, the controller manager and the trajectory action, as a
    server too; then allows the rest. sros2 emits deny rules before allow rules,
    so the denials win.

    Args:
        onboard_compute: The robot's ``RobotDescription.onboard_compute``; its
            ``command_topic`` / ``gripper_command_topic`` join the command topics
            and ``joint_state_topic`` the state topics.
        base_topics: ``base_command_topics`` of the robot; they join the command topics.

    Returns:
        The policy XML, for ``ros2 security generate_artifacts -p``.

    Example:
        >>> xml = render_sros2_policy({"command_topic": "/arm/joint_target"})
        >>> "<topic>/arm/joint_target</topic>" in xml
        True
    """
    commands = [
        *_COMMAND_TOPICS,
        *_manifest_topics(onboard_compute, _MANIFEST_COMMAND_KEYS),
        *base_topics,
    ]
    states = [*_STATE_TOPICS, *_manifest_topics(onboard_compute, _MANIFEST_STATE_KEYS)]
    node_services = [f"/{node}/{srv}" for node in _PROTECTED_NODES for srv in _NODE_SERVICES]
    # The G1 operator blends the S0 policy in with `ros2 param set /safety_controller
    # blend_ratio` (openral_hal_unitree README); only the operator keeps that.
    operator_node_services = [s for s in node_services if s not in _OPERATOR_PARAMETER_SERVICES]
    controller = ["/controller_manager/*"]
    # #847: opening a jog session clears the latch as a reset does, and its end hands the robot
    # back: the same callers and the same single server (the kernel).
    reset = ["/openral/estop_reset", "/openral/jog_start", "/openral/jog_stop"]
    operator_topics = ("/openral/safe_action", "/openral/jog_step")
    # ADR-0140: only the kernel releases a stop; the operator asks it (estop_reset / jog_start).
    hal_only = [t for t in commands if t not in (*operator_topics, "/openral/estop_cleared")]
    actions = list(_COMMAND_ACTIONS)
    # Per enclave: publish-denied topics, request-denied services, reply-denied services
    # (serving them would let the enclave answer the real server's callers first: a fake
    # estop_reset "success" makes `openral estop reset` report a reset that never
    # happened), call-denied and execute-denied actions. Only the kernel
    # serves estop_reset; only the HAL's vendor stack serves the controller manager and
    # the trajectory action.
    denied: dict[str, tuple[list[str], ...]] = {
        KERNEL_ENCLAVE: ([], [], [], [], []),
        HAL_ENCLAVE: (
            ["/openral/safe_action", "/openral/estop_cleared", "/openral/jog_step"],
            reset + node_services,
            reset,
            [],
            [],
        ),
        LAUNCH_ENCLAVE: (commands + states, [], reset + controller, actions, actions),
        OPERATOR_ENCLAVE: (
            ["/openral/safe_action", "/openral/estop_cleared", *hal_only, *states],
            operator_node_services + controller,
            reset + controller,
            actions,
            actions,
        ),
        DEFAULT_ENCLAVE: (
            commands + states,
            reset + node_services + controller,
            reset + controller,
            actions,
            actions,
        ),
    }
    root = ET.Element("policy", version="0.2.0")
    enclaves = ET.SubElement(root, "enclaves")
    for path in OPENRAL_ENCLAVES:
        topics, requests, replies, calls, executes = denied[path]
        profile = ET.SubElement(
            ET.SubElement(ET.SubElement(enclaves, "enclave", path=path), "profiles"),
            "profile",
            ns="/",
            node="openral",
        )
        if topics:
            _names(profile, "topics", "topic", topics, publish="DENY")
        if requests:
            _names(profile, "services", "service", requests, request="DENY")
        if replies:
            _names(profile, "services", "service", replies, reply="DENY")
        if calls:
            _names(profile, "actions", "action", calls, call="DENY")
        if executes:
            _names(profile, "actions", "action", executes, execute="DENY")
        _names(profile, "topics", "topic", ["/*"], publish="ALLOW", subscribe="ALLOW")
        _names(profile, "services", "service", ["/*"], request="ALLOW", reply="ALLOW")
        _names(profile, "actions", "action", ["/*"], call="ALLOW", execute="ALLOW")
    ET.indent(root)
    return '<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(root, encoding="unicode")


def _names(parent: ET.Element, group: str, item: str, names: list[str], **rights: str) -> None:
    element = ET.SubElement(parent, group, rights)
    for name in names:
        ET.SubElement(element, item).text = name
