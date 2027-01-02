# Tests · sim helpers

> Part of the OpenRAL [public-symbol inventory](../METHODS.md). Hand-curated; `(LNN)` markers are refreshed by `tools/refresh_methods_linenos.py`.

Shared subprocess + envelope wiring for the C++ safety-kernel digital-twin sim tests, pulled out of the four per-robot kernel-twin tests so each stays focused on its embodiment-specific assertions.

### `tests/sim/safety/_kernel_subprocess.py`
_Shared lifecycle helpers for kernel-twin tests._

- `isolated_domain_id(offset=0) -> int` — A `ROS_DOMAIN_ID` in 50-99 picked by pytest PID, so concurrent kernel subprocesses don't cross-talk; never the one that the shell had exported. `offset` picks a second one. (L43)
- `start_kernel(*, domain_id, robot_yaml, ...) -> subprocess.Popen` — Launch the `openral_safety_kernel` binary with the test's robot manifest under an isolated DDS domain. (L139)
- `terminate_kernel(proc, *, sigint_grace_s=2.0) -> int | None` — SIGINT → SIGKILL teardown; returns the exit status (`None` if it outlived the SIGKILL wait). (L233)
- `activate_kernel_node(domain_id, *, node_name="openral_safety_kernel") -> None` — Run the configure → activate lifecycle transitions against the spawned kernel node (uses `ros2 lifecycle set …`); extracted from the four kernel-twin tests so the lifecycle ceremony lives once. (L262)
- `kernel_param_args_from_dict(params) -> list[str]` — Format a dict of kernel parameters as `-p key:=value` argv pairs, for tests that hand-roll specific envelope values rather than drive the kernel from a real `RobotDescription`. (L92)
- `kernel_param_args(robot_description) -> list[str]` — Synthesise the safety envelope from a robot manifest and emit each canonical field as a `--ros-args -p key:=value` argv list (mirrors `deploy_e2e.launch.py` in-process). (L107)

### `tests/integration/_ros2_control_stack.py`
_A real `ros2_control` graph with only the motors left out — `controller_manager` (`ros2_control_node`), real `JointTrajectoryController`s, a real `joint_state_broadcaster`, `mock_components/GenericSystem` as the hardware. Shared by `tests/sim/test_openarm_hal_ros2_control.py` (the actuation path) and `tests/integration/test_real_hal_estop_ros2_control_live.py` (the e-stop path, issue #295)._

- `unavailable() -> str | None` — Why this host cannot run the stack (`ros2` CLI, `rclpy`, message packages, the five ros2_control packages), or None. Callers `pytest.skip` on it; the dependency is never faked. (L48)
- `write_generic_system_urdf(path, *, name, joints) -> Path` — Minimal serial-chain URDF whose `<ros2_control>` block is `GenericSystem`, one revolute joint per name with a position command interface and position + velocity state interfaces. The mock echoes commands into state, so a joint reads back what it was last told. (L79)
- `write_controller_config(path, controllers, *, update_rate=100) -> Path` — `controller_manager` params: a broadcaster plus one JTC per `{name: joints}` entry. (L118)
- `spawn(argv, log, env)` / `terminate(process)` — One ROS node per process group; SIGINT → SIGKILL teardown that takes `ros2 run`'s child with it. (L141)
- `bring_up(tmp, *, urdf, config, controllers)` [contextmanager] — `robot_state_publisher` + `ros2_control_node`, then the spawner per controller (its exit code is the readiness signal). Children inherit the run's `ROS_DOMAIN_ID` and discovery range (root `conftest.py`). (L164)
- `driver_node(name)` [contextmanager] — `(node, spin)` on a private rclpy context. (L257)
- `wait_until(spin, predicate, timeout_s) -> bool` — Poll, never a bare sleep; DDS discovery takes a beat. (L289)

### `tests/integration/openarm_hold/`
_A C++ harness, not a Python helper: the vendor `openarm_hardware` plugin and `openarm_can` built from their pinned sources with only the SocketCAN socket replaced (`fake_can_bus.cpp`, eight simulated Damiao motors). `tests/integration/test_openarm_holds_on_activate.py` builds it with and without `packages/openral_hal_openarm/patches/0002-…`._

### `tests/integration/_ros_pkg.py`
_The skip probe for pure-ament packages (an RMW, a vendor launch package) that have no Python module to `importorskip`. Shared by the integration `conftest.py` (MoveIt demo), `test_cumotion_moveit_franka.py`, `test_large_cloud_transport_live.py` and `test_sros2_enclaves_live.py`._

- `ros_pkg_available(name: str) -> bool` — Whether `ros2 pkg prefix name` resolves (10 s timeout); False without a `ros2` CLI on PATH. (L19)
- `with_openral_venv(env: Mapping[str, str]) -> dict[str, str]` — `env` with the workspace venv first (`OPENRAL_VENV_SITE`, `PYTHONPATH`, `PATH`), as `openral deploy` gives a launch. Used by the live tests that start `deploy_e2e.launch.py` themselves. (L34)

### `packages/openral_rskill_ros/test/_launch_test_common.py`
_The `deploy_e2e.launch.py` loader and launch walker for launch tests, plus the ROS scope those tests compose under. `tests/integration/test_real_bringup_graph_gate_live.py` loads it by path._

- `ROS_SCOPE_VARS: tuple[str, ...]` — Every variable `openral_core.ros_graph_scope` reads to decide a graph's reach (range, peers, opt-in, RMW, discovery server, vendor XML, SROS2 trio). (L24)
- `set_ros_scope(monkeypatch, env) -> None` — Clear every `ROS_SCOPE_VARS` entry, then export `env`, for one test. Only for a graph that runs in that environment alone, since it also drops the range that keeps a test run on this host. The package conftest's `host_confined_ros_graph` fixture applies the scope `openral deploy run` gives a real robot through it. (L40)
