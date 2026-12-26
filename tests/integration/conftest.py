"""Shared integration fixtures — the live MoveIt panda demo harness.

Used by ``test_moveit_plan_arm_franka.py`` and
``test_look_at_franka.py``. Real components only: the fixture
spawns the upstream ``moveit_resources_panda_moveit_config`` demo (real
``move_group`` + ``ros2_control`` fake hardware + ``robot_state_publisher``)
and skips — never fakes — when the package or a ROS workspace is absent.

Also ``require_policy_runtime``, for the live reasoner tests that assert a VLA
reaches the seeded palette.
"""

from __future__ import annotations

import os
import subprocess
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import suppress
from typing import TYPE_CHECKING, Any

import pytest

from tests.integration._ros_pkg import ros_pkg_available

if TYPE_CHECKING:
    from openral_core import RSkillManifest


def moveit_panda_demo_available() -> bool:
    """Probe for the upstream MoveIt panda demo launch.

    Resolved via ``ros2 pkg prefix`` rather than importing because the package
    is a pure-ament resource package (no Python entry point).
    """
    return ros_pkg_available("moveit_resources_panda_moveit_config")


#: When ``ros_domain`` last gave a domain out in this run, counted from 1.
_GIVEN_AT: dict[int, int] = {}


def _localhost_domain(domain: int) -> bool:
    """Whether this process can open a node in ``domain`` with the discovery range now set.

    Cyclone keeps one range per domain and process: it refuses a domain in which a participant
    of an earlier test is still alive with another range.
    """
    rclpy = pytest.importorskip("rclpy")
    from rclpy._rclpy_pybind11 import RCLError

    context = rclpy.Context()
    rclpy.init(context=context, domain_id=domain)
    try:
        rclpy.create_node("openral_test_domain", context=context).destroy_node()
    except RCLError:
        return False
    finally:
        context.try_shutdown()
    return True


def domains_to_give() -> list[int]:
    """The domains ``ros_domain`` tries, in order, without those that the shell had exported."""
    shell = os.environ.get("OPENRAL_TEST_SHELL_ROS_DOMAINS", "").split()  # the root conftest
    start = os.getpid() + int(time.time())
    domains = [100 + (start + i) % 100 for i in range(100)]
    return sorted((d for d in domains if str(d) not in shell), key=lambda d: _GIVEN_AT.get(d, 0))


@pytest.fixture
def ros_domain(monkeypatch: pytest.MonkeyPatch) -> Iterator[int]:
    """A private DDS domain on localhost for this test's graph.

    The one given out longest ago in this run, if at all: a node that an earlier test left behind
    in this process is then not in it. It does not notice another process that uses the domain,
    such as a second run on this computer. It is never one that the shell had exported: a robot
    may be on it.
    """
    monkeypatch.setenv("ROS_AUTOMATIC_DISCOVERY_RANGE", "LOCALHOST")
    monkeypatch.delenv("ROS_LOCALHOST_ONLY", raising=False)
    domain = next(d for d in domains_to_give() if _localhost_domain(d))
    _GIVEN_AT[domain] = max(_GIVEN_AT.values(), default=0) + 1
    monkeypatch.setenv("ROS_DOMAIN_ID", str(domain))
    yield domain


@pytest.fixture
def require_policy_runtime() -> Callable[[RSkillManifest], None]:
    """Skip unless an rSkill's policy runtime imports in this venv.

    The reasoner's palette seed drops every rSkill whose ``model_family`` runtime
    is not installed (``openral_sim.policy_deps.filter_importable_manifests``), so
    whether a VLA reaches the palette depends on the venv's dependency groups: a
    dev venv without ``--group sim`` (transformers) or ``sidecar-wire`` (pyzmq)
    drops what the ``openral:x86`` image admits. Call it before ``rclpy.init``.

    With ``OPENRAL_TEST_REQUIRE_POLICY_RUNTIMES=1`` (the docker-build workflow
    sets it) a missing runtime fails instead: the image is meant to carry every
    group these tests need, and a skip there would hide one dropped from it.
    """
    from openral_sim.policy_deps import can_import_policy_manifest, manifest_install_hint

    def require(manifest: RSkillManifest) -> None:
        ok, reason = can_import_policy_manifest(manifest)
        if ok:
            return
        why = (
            f"the reasoner palette drops {manifest.name!r} in this venv ({reason}). "
            f"{manifest_install_hint(manifest)}"
        )
        if os.environ.get("OPENRAL_TEST_REQUIRE_POLICY_RUNTIMES") == "1":
            pytest.fail(why)
        pytest.skip(why)

    return require


@pytest.fixture(scope="session")
def move_group_subprocess() -> Iterator[None]:
    """Spawn the upstream MoveIt panda demo and wait for ``/move_action``.

    The demo brings up ``move_group``, ``ros2_control`` fake hardware
    (publishes ``/joint_states``), and ``robot_state_publisher``; RViz is
    suppressed. Teardown SIGTERMs the whole process group, escalating to
    SIGKILL after 5 s.
    """
    if not moveit_panda_demo_available():
        pytest.skip(
            "ros-${ROS_DISTRO}-moveit-resources-panda-moveit-config is not installed; "
            "install it (apt) to run the live MoveIt integration tests."
        )

    proc = subprocess.Popen(
        [
            "ros2",
            "launch",
            "moveit_resources_panda_moveit_config",
            "demo.launch.py",
            "use_rviz:=false",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        # New process group so teardown can `killpg` the whole tree
        # (move_group + robot_state_publisher + spawners). Without this,
        # `proc.terminate()` only kills the `ros2 launch` parent and leaves
        # orphans that pollute later test runs.
        start_new_session=True,
    )

    try:
        # Wait for /move_action. ``ros2 action list`` is the simplest
        # cross-distro probe.
        deadline = time.monotonic() + 60.0
        ready = False
        while time.monotonic() < deadline:
            try:
                result = subprocess.run(
                    ["ros2", "action", "list"],
                    check=False,
                    capture_output=True,
                    text=True,
                    timeout=5,
                )
            except subprocess.TimeoutExpired:
                continue
            if "/move_action" in result.stdout:
                ready = True
                break
            time.sleep(1.0)
        if not ready:
            proc.terminate()
            proc.wait(timeout=10)
            pytest.skip(
                "MoveIt demo launch did not register /move_action within 60s — "
                "host may be too slow or the upstream package may have changed."
            )
        # Settling delay so internal pipelines (planning scene monitor, FK/IK
        # init, controller spawners) finish coming up — MoveIt takes 5-8 s to
        # fully accept goals after /move_action registers.
        time.sleep(8.0)
        yield
    finally:
        import signal as _signal

        with suppress(ProcessLookupError):
            os.killpg(os.getpgid(proc.pid), _signal.SIGTERM)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            with suppress(ProcessLookupError):
                os.killpg(os.getpgid(proc.pid), _signal.SIGKILL)
            proc.wait(timeout=5)


# ── Safety-kernel place-* live-ROS test harness (shared by
# test_safety_kernel_place_allowance_band.py and
# test_safety_kernel_place_target_geometry.py, whose 1-DoF carriage rig,
# grid and helper-node wiring are byte-identical) ──────────────────────────
#
# Factories, not fixtures that build the harness themselves: both tests
# construct their own kernel subprocess, rclpy node, publishers and
# subscribers inline (real DDS graph, CLAUDE.md §1.11), and these three
# small pieces are the only closures byte-identical between them. Each
# fixture returns a callable so the test keeps owning its own `helper`
# node / publishers / `spin` and this file never imports ROS at module
# level (only inside the returned callable, matching the tests' own lazy
# `import rclpy` — modules that skip via ``pytestmark`` when ROS isn't
# live must never eagerly import it here).


@pytest.fixture
def publish_occupancy_grid() -> Callable[..., None]:
    """Factory: publish an ``OccupancyVoxels`` lattice and settle.

    Returns ``publish_grid(voxel_pub, helper, spin, *, grid_origin_m,
    resolution_m, grid_n, occ_index)``; ``occ_index`` is one occupied cell's flat
    index, or a sequence of them.
    """

    def _publish_grid(
        voxel_pub: Any,
        helper: Any,
        spin: Callable[[float], None],
        *,
        grid_origin_m: float,
        resolution_m: float,
        grid_n: int,
        occ_index: int | Sequence[int],
    ) -> None:
        from geometry_msgs.msg import Point, Quaternion
        from openral_msgs.msg import OccupancyVoxels

        grid = OccupancyVoxels()
        grid.header.frame_id = "base"
        grid.header.stamp = helper.get_clock().now().to_msg()
        grid.origin = Point(x=grid_origin_m, y=grid_origin_m, z=grid_origin_m)
        # `OccupancyVoxels` is an oriented grid and its unset orientation is
        # the all-zero quaternion, which every consumer refuses rather than
        # reading as identity — so say identity.
        grid.orientation = Quaternion(x=0.0, y=0.0, z=0.0, w=1.0)
        grid.resolution = resolution_m
        grid.size_x = grid_n
        grid.size_y = grid_n
        grid.size_z = grid_n
        occupancy = [0] * (grid_n**3)
        for index in [occ_index] if isinstance(occ_index, int) else occ_index:
            occupancy[index] = 1
        grid.occupancy = occupancy

        # Republished at 5 Hz, freshly stamped, as the octomap bridge does: the
        # kernel caps `world_voxel_deadline_ms` at 2 s and budgets the world's
        # age from `source_stamp` (unset reads as stale), so a grid sent once
        # would expire mid-test.
        def _publish() -> None:
            grid.header.stamp = helper.get_clock().now().to_msg()
            grid.source_stamp = grid.header.stamp
            voxel_pub.publish(grid)

        _publish()
        helper.create_timer(0.2, _publish)
        spin(0.4)

    return _publish_grid


@pytest.fixture
def publish_carriage_joint_state() -> Callable[..., None]:
    """Factory: publish one ``JointState`` for the 1-DoF place-* carriage rig and settle.

    Returns ``publish_joint_state(joint_pub, helper, spin, *, joint_names,
    positions)``.
    """

    def _publish_joint_state(
        joint_pub: Any,
        helper: Any,
        spin: Callable[[float], None],
        *,
        joint_names: list[str],
        positions: list[float],
    ) -> None:
        from sensor_msgs.msg import JointState

        js = JointState()
        js.header.stamp = helper.get_clock().now().to_msg()
        js.name = list(joint_names)
        js.position = list(positions)
        joint_pub.publish(js)
        spin(0.2)

    return _publish_joint_state


@pytest.fixture
def reset_kernel_estop() -> Callable[..., None]:
    """Factory: call ``/openral/estop_reset`` and wait for it to clear.

    Returns ``reset_estop(reset_client, executor, spin, estops)`` —
    ``estops`` is the caller's ``/openral/estop`` capture list, cleared
    once the reset lands so a later phase's assertions see only its own
    estop.
    """

    def _reset_estop(
        reset_client: Any,
        executor: Any,
        spin: Callable[[float], None],
        estops: list[Any],
    ) -> None:
        from std_srvs.srv import Trigger

        assert reset_client.wait_for_service(timeout_sec=5.0)
        spin(0.3)  # clear the reset cooldown
        future = reset_client.call_async(Trigger.Request())
        end = time.time() + 5.0
        while time.time() < end and not future.done():
            executor.spin_once(timeout_sec=0.02)
        assert future.done() and future.result().success, "estop reset refused"
        estops.clear()
        spin(0.3)

    return _reset_estop
