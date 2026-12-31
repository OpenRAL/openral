"""Repo-root pytest conftest — runs for every pytest invocation under this repo.

Discovered by pytest because ``pyproject.toml`` lives in this directory, so
this conftest is loaded for both the standard ``pytest tests/...`` runs and
for the ``pytest --doctest-modules python/...`` subprocess that
:mod:`tests.unit.test_doctest_runner` spawns.

Responsibilities
----------------
- **Silence structlog logging during tests.**  Several public modules emit
  ``log.info(...)`` from constructors / ``connect()`` / ``disconnect()``
  (e.g. :class:`openral_world_state.WorldStateAggregator`,
  :class:`openral_hal.RosControlHAL`,
  :class:`openral_hal.SO100FollowerHAL`).  structlog's default
  ``PrintLoggerFactory`` writes those records to *stdout*, which breaks
  doctest matching for any docstring example that constructs one of these
  objects.  Production deployments configure structlog with an OTel handler
  per CLAUDE.md §2; tests deserve the same explicit configuration so that
  test stdout reflects only the test's own assertions.

This conftest is intentionally narrow — Rich console neutering still lives
in ``tests/conftest.py`` because it only matters when running tests under
``tests/``.
"""

from __future__ import annotations

import contextlib
import gc
import importlib.util
import logging
import os
import pathlib
import re
import signal
import socket
import subprocess
import sys
import warnings
from collections.abc import Iterator, Sequence

import pytest
import structlog

# Make ROS-package-bundled pure-Python modules importable when running
# pytest from the repo root (i.e. outside of a colcon/ament environment).
# Each entry mirrors ``packages/<name>/<name>/`` — the ament_python_install
# tree the ROS build copies to ``install/<name>/lib/python.../<name>``.
# We only add packages that ship pure-Python code we want to unit-test
# without a sourced ROS install; rclpy-gated tests still skip when ROS
# isn't available (CLAUDE.md §1.11).
_REPO_ROOT = pathlib.Path(__file__).resolve().parent
for _pkg in (
    "openral_safety",
    "openral_safety_watchdog",
    "openral_human_estop",
    # pure-Python image_convert (no rclpy) — tests/unit/test_image_convert.py
    "openral_perception_ros",
    # pure-Python sensor_leg (rclpy deferred) — tests/unit/test_sensor_leg.py
    "openral_rskill_ros",
):
    _pkg_dir = _REPO_ROOT / "packages" / _pkg
    if _pkg_dir.is_dir() and str(_pkg_dir) not in sys.path:
        sys.path.insert(0, str(_pkg_dir))

# Filter out anything below WARNING.  CLAUDE.md §2 forbids logging at INFO
# at module import; this also keeps construction / connect / disconnect
# records out of test stdout, where they would race doctest expected output.
structlog.configure(
    wrapper_class=structlog.make_filtering_bound_logger(logging.WARNING),
    # Capture fixtures replace processors; cached loggers would retain an earlier pipeline.
    cache_logger_on_first_use=False,
)

# A hardware deploy refuses to start without the unit's serial (issue #467,
# ``openral_core.resolve_unit_identity``). The test host is one unit; tests that
# exercise the refusal delete the variable themselves.
os.environ.setdefault("OPENRAL_UNIT_SERIAL", "TEST-UNIT-0001")


# ── ROS 2 `launch` swaps the global logger class ────────────────────────────
# Importing `launch` runs `launch.logging.reset()` at module scope, which calls
# `logging.setLoggerClass(LaunchLogger)` — process-wide and permanent. Every
# logger created after that point, in any package, is a `LaunchLogger` whose
# `__init__` sets `self.propagate = False`.
#
# In production that is harmless: `launch` lives in the launcher process and
# the nodes it spawns are separate processes that never import it. In a test
# session it is not, because one `importorskip("launch.actions")` silently
# changes how every later test's loggers behave. It broke
# `test_sim_attached_hal.py::test_task_success_logger_reaches_the_openral_otel_bridge_namespace`,
# which asserts that `openral.sim.task_success` records reach the `openral`
# logger the OTel bridge is attached to — true in isolation, false after any
# test in the same worker had imported `launch`, and invisible in CI's ordering
# for a long while.
#
# Restoring the class is not enough on its own: loggers *already* built inside
# the polluted window keep `propagate = False` forever, so the `openral`
# namespace is repaired too. `openral.otel_bridge` is deliberately left alone —
# `install_structlog_bridge` sets `propagate = False` there on purpose, to stop
# double-emission through the root logger.
_BRIDGE_LOGGER = "openral.otel_bridge"


def _restore_stdlib_logging() -> None:
    """Put the stdlib logger class back and re-arm the `openral` namespace."""
    if logging.getLoggerClass() is not logging.Logger:
        logging.setLoggerClass(logging.Logger)
    for name, logger in list(logging.Logger.manager.loggerDict.items()):
        if not name.startswith("openral") or name == _BRIDGE_LOGGER:
            continue
        # `type(...) is not` rather than `isinstance`: LaunchLogger subclasses
        # Logger, so an isinstance check matches it and repairs nothing.
        if isinstance(logger, logging.Logger) and type(logger) is not logging.Logger:
            logger.propagate = True


@pytest.fixture(autouse=True)
def _stdlib_logger_class() -> Iterator[None]:
    """Undo ROS 2 `launch`'s global `setLoggerClass` around every test.

    Run on the way in as well as out: `launch` is imported at module scope by
    several test modules, so the swap can happen during collection — before any
    fixture of the polluting test exists to tear down.
    """
    _restore_stdlib_logging()
    yield
    _restore_stdlib_logging()


# ── No DDS participant may outlive the session (#381) ───────────────────────
# A live-ROS test that leaks an rclpy node/context into a reference cycle keeps
# its DDS participant alive past the last test. Interpreter finalization does
# not reliably destroy it, so the Cyclone threads (``tev``, ``recv``, ...) are
# still running when libc's ``exit()`` runs C++ static destructors (torch,
# nvjpeg) and unmaps their code: an intermittent SIGSEGV (exit 139) after
# every test has passed. Reclaim the cycles and shut rclpy down while the
# interpreter is still whole, and say so if a participant survives anyway.
#
# A failed test pins one more: pytest stores the last failure in
# ``sys.last_exc`` / ``sys.last_traceback``, whose frames hold that test's
# executor. A suspended ``_wait_for_ready_callbacks`` generator in it keeps
# every node handle marked in use, so ``destroy_node()`` stays deferred and
# the participant lives on. Drop that reference before collecting.
#
# A recorded warning pins another: rclpy's "coroutine
# 'ActionServer._execute_goal' was never awaited" ``WarningMessage`` keeps the
# coroutine as ``.source`` (coroutine -> ActionServer -> node -> context), and
# pytest reports warnings through a *historic* hook, whose call arguments
# pluggy keeps for the whole session. ``_drop_warning_source`` releases it.
_DDS_THREAD_NAMES = frozenset({"tev", "recv", "recvMC", "recvUC", "dq.builtins", "gc", "lease"})


def _live_dds_threads() -> list[str]:
    names = []
    for task in pathlib.Path("/proc/self/task").glob("*/comm"):
        try:
            name = task.read_text().strip()
        except OSError:  # the thread exited between glob and read
            continue
        if name in _DDS_THREAD_NAMES:
            names.append(name)
    return names


def _release_ros_nodes() -> list[str]:
    """Destroy every ROS node in this process, and name those that nobody had shut down.

    ``rclpy.shutdown()`` ends no DDS participant: that takes ``destroy_node()``, or the garbage
    collector at some later time. Until then the middleware goes on answering for the node, on
    both RMWs, and a later test in the same ROS domain finds a reader that nobody spins. For a
    lifecycle node ``destroy_node()`` is not enough either: its state machine holds the ROS node.

    A destroyed node keeps its participant while an action client or server of it exists, and
    ``destroy_node()`` ends neither: ``ros_action_rskill`` holds its last client on purpose until
    the next one, so those are destroyed here too.
    """
    rclpy_node = sys.modules.get("rclpy.node")  # never import it here: without it, no node
    if rclpy_node is None:
        return []
    running = []
    for node in [o for o in gc.get_objects() if issubclass(type(o), rclpy_node.Node)]:
        try:
            name, runs = node.get_fully_qualified_name(), node.context.ok()
        except (AttributeError, RuntimeError):  # half made, or destroyed (InvalidHandle)
            pass
        else:
            node.destroy_node()
            if runs:
                running.append(name)
        if state_machine := getattr(node, "_state_machine", None):
            state_machine.destroy_when_not_in_use()
    action = [sys.modules.get(f"rclpy.action.{side}") for side in ("client", "server")]
    kinds = tuple(
        getattr(module, kind)
        for module, kind in zip(action, ("ActionClient", "ActionServer"), strict=True)
        if module is not None
    )
    for waitable in [o for o in gc.get_objects() if issubclass(type(o), kinds)]:
        # Half made, or its node has already let go of it: the handle is freed before that.
        with contextlib.suppress(AttributeError, RuntimeError, ValueError):
            waitable.destroy()
    return running


@pytest.fixture(autouse=True, scope="module")
def _no_dead_program_keeps_shared_memory() -> Iterator[None]:
    """Free what killed Fast DDS programs left in ``/dev/shm``, where docker-build asks for it.

    That is 17 MB each with OpenRAL's profile: the files of one shard left 1.3 GB in its 1 GB,
    and the next program failed with "Failed to create segment: No such file or directory"
    (no space left, in Boost's words). Fast DDS's cleaner takes only what nobody has locked.
    Off elsewhere: a program that starts at that moment has made its lock file but not locked it.
    """
    yield
    if os.environ.get("OPENRAL_TEST_CLEAN_SHM") == "1":
        subprocess.run(["fastdds", "shm", "clean"], check=True, stdout=subprocess.DEVNULL)


@pytest.fixture(autouse=True, scope="module")
def _no_ros_node_outlives_its_file(request: pytest.FixtureRequest) -> Iterator[None]:
    """Release the nodes that a test file has shut down, and fail for one that still runs.

    The next file starts on the run's graph again: ``start_kernel`` and others leave their own
    domain in the environment.
    """
    yield
    if not _asks_for_hardware(request.config):
        _join_run_graph(request.config)
    running = _release_ros_nodes()
    assert not running, f"{request.path.name} leaves ROS nodes running in this process: {running}"


# ── No test talks to a robot (except tests/hil under --hil) ─────────────────
# Tests publish e-stops and arm commands on the topics a robot listens to. On a lab computer
# the shell often exports the robot's ROS_DOMAIN_ID, and ROS's default domain and discovery
# range reach every robot on the network. So a run gets a domain of its own, on this host
# only. It is set in the environment before any test file is imported: a module-level
# ``rclpy.init()``, a session fixture and every child process take it from there. A test that
# sets a domain itself still can.
#: 215-230 lie above Linux's ephemeral ports; the rest are for when those are taken. All are
#: reserved (``openral_core.ros_graph_scope.RESERVED_DOMAINS``), as are the 100-199 of the
#: ``ros_domain`` fixture and the 50-99 of ``isolated_domain_id``: no robot derives one.
_RUN_DOMAINS: tuple[int, ...] = (*range(215, 231), *range(200, 215))
#: Cleared for the run. Peers and vendor config files reach other hosts whatever the range says,
#: and a robot's SROS2 keystore has no permissions for the run's domain.
_SHELL_GRAPH_ENV = (
    "ROS_LOCALHOST_ONLY",
    "ROS_STATIC_PEERS",
    "ROS_DISCOVERY_SERVER",
    "CYCLONEDDS_URI",
    "FASTRTPS_DEFAULT_PROFILES_FILE",
    "FASTDDS_DEFAULT_PROFILES_FILE",
    "FASTDDS_ENVIRONMENT_FILE",
    "ZENOH_SESSION_CONFIG_URI",
    "ZENOH_ROUTER_CONFIG_URI",
    "ZENOH_CONFIG_OVERRIDE",
    "ROS_SECURITY_ENABLE",
    "ROS_SECURITY_STRATEGY",
    "ROS_SECURITY_KEYSTORE",
    "ROS_SECURITY_ENCLAVE_OVERRIDE",
)
#: It knows no range at all, so a run falls back to ROS's default middleware.
_NETWORK_ONLY_RMW = "rmw_zenoh_cpp"
#: The domains that the shell exported (and that of an outer run): a robot put by hand on a
#: domain that tests use. No test picks one of them; child processes read it too.
_SHELL_DOMAINS_ENV = "OPENRAL_TEST_SHELL_ROS_DOMAINS"
_RUN_DOMAIN_KEY = pytest.StashKey[int]()


def _asks_for_hardware(config: pytest.Config) -> bool:
    return bool(config.getoption("--hil", default=False))


def _domain_that_ros_reads(value: str) -> set[str]:
    """``ROS_DOMAIN_ID`` as a decimal number, if it is one: ROS takes ``0xd7`` and ``+215`` too.

    It reads with C's ``strtoul(value, &end, 0)`` and lets text after the number pass.
    """
    number = re.match(r"\s*\+?(?:0[xX]([0-9a-fA-F]+)|(0[0-7]*)|([1-9][0-9]*))", value)
    if number is None:
        return set()
    hexadecimal, octal, decimal = number.groups()
    return {str(int(hexadecimal or octal or decimal, 16 if hexadecimal else 8 if octal else 10))}


def _claim_run_domain(config: pytest.Config) -> int:
    """A domain that no other test run on this host has, claimed until this process ends.

    The claim is an abstract socket name: the kernel drops it with the process. Where there is
    none (not Linux), or all are taken, runs may share a domain with each other.
    """
    start = os.getpid() % 16
    order = [*_RUN_DOMAINS[start:16], *_RUN_DOMAINS[:start], *_RUN_DOMAINS[16:]]
    free = [d for d in order if str(d) not in os.environ[_SHELL_DOMAINS_ENV].split()]
    if sys.platform == "linux":
        for domain in free:
            claim = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
            try:
                claim.bind(f"\0openral-test-ros-domain-{domain}")
            except OSError:
                claim.close()
                continue
            config.add_cleanup(claim.close)
            return domain
    return free[0]


def _join_run_graph(config: pytest.Config) -> None:
    os.environ["ROS_DOMAIN_ID"] = str(config.stash[_RUN_DOMAIN_KEY])
    os.environ["ROS_AUTOMATIC_DISCOVERY_RANGE"] = "LOCALHOST"
    for name in _SHELL_GRAPH_ENV:
        os.environ.pop(name, None)
    if os.environ.get("RMW_IMPLEMENTATION", "").strip() == _NETWORK_ONLY_RMW:
        del os.environ["RMW_IMPLEMENTATION"]
    _bind_ros_tests()


def pytest_report_header(config: pytest.Config) -> str:
    """Say which ROS graph the tests use, so that a person can look into it."""
    if _asks_for_hardware(config):
        return "ROS graph: this shell's own (--hil)"
    middleware = os.environ.get("RMW_IMPLEMENTATION") or "ROS's default middleware"
    domain = config.stash[_RUN_DOMAIN_KEY]
    return f"ROS graph: ROS_DOMAIN_ID={domain}, on this host only ({middleware})"


def pytest_collection_modifyitems(config: pytest.Config, items: Sequence[pytest.Item]) -> None:
    """Refuse to run any other test together with the hardware tests: it would reach the robot."""
    if not _asks_for_hardware(config):
        return
    paths = {i.path.resolve() for i in items}  # it may be named through a link to the repo
    others = {p for p in paths if not p.is_relative_to(_REPO_ROOT / "tests" / "hil")}
    if others:
        raise pytest.UsageError(
            "--hil runs on the robot's own ROS graph, so it takes files in tests/hil only, not "
            + ", ".join(sorted(map(str, others)))
        )


def pytest_configure(config: pytest.Config) -> None:
    """Give the run its ROS graph, and let its child processes hear SIGINT and SIGHUP."""
    if not _asks_for_hardware(config):
        known = {*os.environ.get(_SHELL_DOMAINS_ENV, "").split()}
        known |= _domain_that_ros_reads(os.environ.get("ROS_DOMAIN_ID", ""))
        os.environ[_SHELL_DOMAINS_ENV] = " ".join(sorted(known))
        config.stash[_RUN_DOMAIN_KEY] = _claim_run_domain(config)
        _join_run_graph(config)
    else:
        _bind_ros_tests()
    _hear_signals()


def _bind_ros_tests() -> None:
    """Bind the tests to loopback as a deploy is, before any rclpy context, where there is ROS.

    The commands and safety nodes that they start bind themselves, and on Cyclone DDS a bound
    process and an unbound one do not see each other. With ``--hil`` a graph that the shell
    opened to the network is left alone. Both vendors are bound, whatever RMW the shell has: some
    tests start their nodes on the other one.
    """
    if importlib.util.find_spec("rclpy") is None:
        return
    from openral_core.dds_loopback import (  # noqa: PLC0415  # reason: after the path setup
        bind_robot_graph,
    )

    rmw = os.environ.pop("RMW_IMPLEMENTATION", None)
    try:
        bind_robot_graph(os.environ)
    finally:
        if rmw is not None:
            os.environ["RMW_IMPLEMENTATION"] = rmw


def _hear_signals() -> None:
    """Let the processes that tests start hear SIGINT and SIGHUP, however pytest was started.

    A shell script's ``&`` starts it with SIGINT ignored, ``nohup`` with SIGHUP, and children
    inherit that: the tests that end a node with one waited for ever. A handler is not inherited.
    This one does nothing, so pytest itself goes on ignoring the signal.
    """
    for signum in (signal.SIGINT, signal.SIGHUP):
        if signal.getsignal(signum) is signal.SIG_IGN:
            signal.signal(signum, lambda *_: None)


@pytest.hookimpl(trylast=True)
def pytest_warning_recorded(warning_message: warnings.WarningMessage) -> None:
    """Drop the warned-about object once every reporter has formatted it."""
    warning_message.source = None


def pytest_unconfigure(config: pytest.Config) -> None:
    """Release every leaked DDS participant before the process exits."""
    rclpy = sys.modules.get("rclpy")  # never import it here: no ROS, nothing to release
    if rclpy is None:
        return
    for name in ("last_exc", "last_type", "last_value", "last_traceback"):
        if hasattr(sys, name):
            delattr(sys, name)
    gc.collect()
    rclpy.try_shutdown()
    gc.collect()
    if leftover := _live_dds_threads():
        sys.stderr.write(
            f"conftest: DDS threads still alive at session end {sorted(leftover)}; "
            "a test leaks an rclpy node or context (#381)\n"
        )


@pytest.fixture(autouse=True)
def _undo_dds_binding() -> Iterator[None]:
    """Take back the loopback binding a CLI command or launch set in this process.

    ``openral_core.dds_loopback`` binds ``os.environ`` for the rest of the process, which is
    right for a command and wrong for the next test.
    """
    names = ("CYCLONEDDS_URI", "FASTRTPS_DEFAULT_PROFILES_FILE", "SKIP_DEFAULT_XML_FILE")
    before = {name: os.environ.get(name) for name in names}
    yield
    for name, value in before.items():
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value
