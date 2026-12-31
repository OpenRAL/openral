"""``openral security init`` — one SROS2 keystore per robot (ADR-0130).

A networked real cell runs under DDS-Security in Enforce mode. This command
renders the robot's policy (``openral_core.ros_security.render_sros2_policy``:
the five OpenRAL enclaves, each denied the safety surfaces it does not need,
plus the manifest's vendor command topics) and has ``ros2 security
generate_artifacts`` turn it into keys and signed permissions for the domain
the deploy will run on.

Requires a sourced ROS 2 install with ``sros2``.
"""

from __future__ import annotations

import copy
import os
import re
import shlex
import shutil
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Final

import typer

__all__ = ["default_keystore", "generate_keystore", "security_app"]

security_app = typer.Typer(
    name="security",
    help="SROS2 keystores for a networked real cell. Requires a sourced ROS 2 install.",
    no_args_is_help=True,
)


def default_keystore(robot_id: str) -> Path:
    """``$XDG_DATA_HOME/openral/sros2/<robot_id>`` (``~/.local/share`` when unset).

    Example:
        >>> default_keystore("openarm").parts[-3:]
        ('openral', 'sros2', 'openarm')
    """
    data = os.environ.get("XDG_DATA_HOME", "").strip() or str(Path.home() / ".local" / "share")
    return Path(data) / "openral" / "sros2" / robot_id


#: Runs ``ros2 <args>`` with sros2 able to make keys. sros2 (0.13.6, Jazzy) hands
#: ``generate_private_key`` the curve's class; cryptography releases newer than Ubuntu's take
#: only an instance, and ros2 finds one in a conda ROS or with a venv on PYTHONPATH.
#: The first line keeps the current folder's modules out, as ``-P`` does; Python 3.10 (Humble)
#: has no ``-P``, and this helper runs with the keystore's keys (``without_current_folder``).
_ROS2_WITH_CURVE_FIX: Final[str] = """
import sys; sys.path[:] = [entry for entry in sys.path if entry]
try:
    from cryptography.hazmat.primitives.asymmetric import ec
except ImportError:  # it comes with sros2: without both, ros2 itself says what is missing
    pass
else:
    make = ec.generate_private_key
    ec.generate_private_key = lambda curve, *rest: make(
        curve() if isinstance(curve, type) else curve, *rest)
from ros2cli.cli import main
sys.argv[0] = "ros2"
sys.exit(main())
"""


def _ros2_command(ros2: Path) -> list[str]:
    """``ros2`` as a command, through its own interpreter with ``_ROS2_WITH_CURVE_FIX``.

    The interpreter is the one the script names on its first lines (``#!/usr/bin/python3``, or
    conda's ``exec`` line); a script that names none is run as it is.
    """
    named = re.search(rb"/\S*/python[\d.]*(?!\S)", ros2.read_bytes()[:1024])
    if named is None:
        return [str(ros2)]
    return [named[0].decode(), "-c", _ROS2_WITH_CURVE_FIX]


def _require_tools() -> Path:
    """The ``ros2`` on PATH; raises ``ROSConfigError`` naming every missing tool's package."""
    from openral_core.exceptions import ROSConfigError

    ros2 = shutil.which("ros2")
    if ros2 is None:
        raise ROSConfigError("`ros2` is not on PATH; source ROS 2 (with sros2) first.")
    if shutil.which("openssl") is None:
        raise ROSConfigError(
            "`openssl` is not on PATH; it signs the enclave permissions. Install it "
            "(Ubuntu: `sudo apt install openssl`)."
        )
    return Path(ros2)


def generate_keystore(policy_xml: str, keystore: Path, *, domain: str) -> None:
    """Write a keystore at ``keystore`` (must not exist) for ``policy_xml`` on ROS ``domain``.

    Runs the system ``ros2 security generate_artifacts``, not the venv
    interpreter: sros2's CLI needs ROS's own Python deps (argcomplete, lxml).
    Each enclave's permissions then get ``_allow_the_other_side`` and are
    re-signed with the keystore's permissions CA (``openssl smime``, the format
    sros2 writes). The policy is kept as ``policy.xml`` beside the keys for
    audit; private keys are made owner-only.

    Raises:
        ROSConfigError: ``ros2``, sros2 or ``openssl`` is missing, or sros2 refused; nothing
            is left behind.
    """
    from openral_core.exceptions import ROSConfigError

    from openral_cli._dds_scope import without_current_folder

    ros2 = _require_tools()
    keystore.mkdir(parents=True, mode=0o700)
    policy = keystore / "policy.xml"
    policy.write_text(policy_xml)
    env = {
        **without_current_folder(os.environ),
        "ROS_DOMAIN_ID": domain,
        # sros2 adds the `ros_discovery_info` rule only for an RMW that needs it;
        # Cyclone and Fast DDS both do, so either default is fine.
        "RMW_IMPLEMENTATION": os.environ.get("RMW_IMPLEMENTATION") or "rmw_cyclonedds_cpp",
    }
    args = ["security", "generate_artifacts", "-k", str(keystore), "-p", str(policy)]
    try:
        result = subprocess.run(
            [*_ros2_command(ros2), *args], env=env, capture_output=True, text=True, check=False
        )
        if "invalid choice: 'security'" in result.stderr:
            raise ROSConfigError(
                "this ROS 2 has no `ros2 security`. Install sros2 (Ubuntu: "
                f"`sudo apt install ros-{os.environ.get('ROS_DISTRO', 'jazzy')}-sros2`)."
            )
        if result.returncode != 0:
            raise ROSConfigError(
                f"`ros2 {' '.join(args)}` failed ({result.returncode}):\n"
                f"{result.stdout}{result.stderr}"
            )
        for permissions in (keystore / "enclaves").rglob("permissions.xml"):
            _allow_the_other_side(permissions)
            _sign(permissions, keystore)
    except BaseException:
        shutil.rmtree(keystore)  # a half-made keystore would pass for a usable one
        raise
    # The private keys sign every enclave's identity; only the deploy user reads them.
    for key in keystore.rglob("*key.pem"):
        key.chmod(0o600)


def _allow_the_other_side(permissions: Path) -> None:
    """Grant the side of each denied surface that stays allowed, ahead of the deny rule.

    Cyclone DDS (0.10, Jazzy's default RMW) refuses to create a *topic* that any
    deny rule names, even a publish-only one: denying ``/openral/safe_action``
    publication stopped the HAL subscribing to it, and denying the watchdog's
    ``set_parameters`` requests stopped the watchdog serving them. Fast DDS
    follows the DDS-Security spec and does not. An allow rule listed first for
    the opposite direction lets Cyclone create the topic; the deny rule still
    refuses the denied writer or reader on both RMWs. Measured 2026-11-12, both RMWs.

    Only a one-sided denial is mirrored: a topic denied in both directions (a
    service whose client *and* server side are denied, such as ``estop_reset``
    outside the kernel) gets no allow rule, so the mirror never grants serving.
    """
    tree = ET.parse(permissions)
    for grant in tree.getroot().iter("grant"):
        deny = grant.find("deny_rule")
        if deny is None:
            continue
        sides = {
            side: {t.text for t in deny.iterfind(f"{side}/topics/topic") if t.text}
            for side in ("publish", "subscribe")
        }
        both = sides["publish"] & sides["subscribe"]
        allow = ET.Element("allow_rule")
        domains = deny.find("domains")
        if domains is not None:
            allow.append(copy.deepcopy(domains))
        for denied, granted in (("subscribe", "publish"), ("publish", "subscribe")):
            topics = sorted(sides[denied] - both)
            if topics:
                group = ET.SubElement(ET.SubElement(allow, granted), "topics")
                for topic in topics:
                    ET.SubElement(group, "topic").text = topic
        grant.insert(list(grant).index(deny), allow)
    tree.write(permissions, encoding="unicode")


def _sign(permissions: Path, keystore: Path) -> None:
    """Re-sign ``permissions.xml`` as ``permissions.p7s`` with the keystore's permissions CA."""
    from openral_core.exceptions import ROSConfigError

    openssl = shutil.which("openssl")
    if openssl is None:
        raise ROSConfigError("`openssl` is not on PATH; it signs the enclave permissions.")
    cmd = [
        openssl,
        "smime",
        "-sign",
        "-text",
        "-in",
        str(permissions),
        "-out",
        str(permissions.with_suffix(".p7s")),
        "-signer",
        str(keystore / "public" / "permissions_ca.cert.pem"),
        "-inkey",
        str(keystore / "private" / "permissions_ca.key.pem"),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise ROSConfigError(f"signing {permissions} failed: {result.stderr}")


@security_app.command("init")
def security_init_command(
    robot_id: str = typer.Argument(..., help="Robot id (the directory under robots/)."),
    keystore: Path | None = typer.Option(
        None, "--keystore", help="Keystore directory (default: $XDG_DATA_HOME/openral/sros2/<id>)."
    ),
    domain_id: int | None = typer.Option(
        None,
        "--domain-id",
        help=(
            "ROS domain the keystore admits. Default: the exported ROS_DOMAIN_ID, else the "
            "robot's `openral deploy run` domain."
        ),
    ),
    force: bool = typer.Option(
        False, "--force", help="Delete and regenerate an existing keystore."
    ),
) -> None:
    """Generate the robot's SROS2 keystore: keys, governance and per-enclave permissions."""
    from openral_core import RobotDescription
    from openral_core.exceptions import ROSConfigError
    from openral_core.ros_security import (
        base_command_topics,
        keystore_in_use,
        render_sros2_policy,
        require_secure_ros_graph,
    )
    from openral_sim.policies.robots import (
        resolve_robot_manifest,
    )

    from openral_cli._dds_scope import real_domain_id
    from openral_cli.deploy_sim import repo_root_from

    try:
        description = RobotDescription.from_yaml(
            str(resolve_robot_manifest(robot_id, repo_root=repo_root_from(Path(__file__))))
        )
    except ROSConfigError as exc:
        typer.echo(f"openral security init: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    exported = os.environ.get("ROS_DOMAIN_ID", "").strip()
    domain = str(domain_id) if domain_id is not None else exported or real_domain_id(robot_id)
    path = (keystore or default_keystore(robot_id)).expanduser().resolve()
    if path.exists() and not force:
        typer.echo(f"openral security init: {path} exists; pass --force to regenerate.", err=True)
        raise typer.Exit(code=1)
    if keystore_in_use(path):
        typer.echo(
            f"openral security init: a running robot uses, or may use, {path}, and a new "
            "terminal could no longer stop it with new keys. Stop the robot first, or pass "
            "--keystore <new dir>.",
            err=True,
        )
        raise typer.Exit(code=1)
    # Generate beside it and swap on success, so a failed --force keeps the old keystore.
    staging = path.with_name(f".{path.name}.new")
    shutil.rmtree(staging, ignore_errors=True)
    try:
        policy = render_sros2_policy(
            description.onboard_compute, base_topics=base_command_topics(description)
        )
        generate_keystore(policy, staging, domain=domain)
    except ROSConfigError as exc:
        typer.echo(f"openral security init: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    exports = {
        "ROS_DOMAIN_ID": domain,
        "ROS_SECURITY_KEYSTORE": str(path),
        "ROS_SECURITY_ENABLE": "true",
        "ROS_SECURITY_STRATEGY": "Enforce",
    }
    try:
        require_secure_ros_graph({**exports, "ROS_SECURITY_KEYSTORE": str(staging)})
    except ROSConfigError as exc:
        shutil.rmtree(staging)
        typer.echo(f"openral security init: the new keystore is unusable: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    # The old keystore stays restorable until the new one is in place.
    previous = path.with_name(f".{path.name}.old")
    shutil.rmtree(previous, ignore_errors=True)
    if path.exists():
        path.rename(previous)
    try:
        staging.rename(path)
    except OSError:
        if previous.exists():
            previous.rename(path)
        raise
    shutil.rmtree(previous, ignore_errors=True)
    typer.echo(f"openral security init: keystore for {robot_id} (domain {domain}) at {path}")
    typer.echo("export " + " ".join(f"{k}={shlex.quote(v)}" for k, v in exports.items()))
