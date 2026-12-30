# ROS graph security on a real robot

A ROS 2 graph has no authentication by default: any participant that discovers
it can publish, subscribe, call services and set parameters. On an OpenRAL
deploy that includes commanding the arm.

## Threat

With the ROS defaults (`ROS_DOMAIN_ID` unset = 0, discovery over the subnet),
anyone on the same network as the robot host can:

| Surface | Effect |
| --- | --- |
| publish `ActionChunk` on `/openral/safe_action` | the HAL executes it; the safety kernel is bypassed |
| call `/openral/estop_reset` | clears a latched E-stop once the cooldown has passed |
| call `/openral/jog_start`, publish `/openral/jog_step` | clears a latched E-stop and moves one joint at a time through the kernel's checks (#847, when `operator_jog_enabled`) |
| `ros2 param set` on the safety kernel | relaxed `joint_velocity_max`, `workspace_box_*`, … would apply on the next configure |
| `ros2 param set /safety_controller blend_ratio` (Unitree G1) | blends the S0 locomotion policy in, up to 1.0 at ≤ 1 /s (`max_blend_ratio_speed` is refused at runtime); see below |
| publish `/openral/prompt` | instructs the reasoner |
| publish `/joint_states`, the deadman heartbeat | the kernel checks against a fake state; a dead operator looks alive |

## What `openral deploy run` does

**Host confinement (default).** A real deploy (`hal_mode=real`) runs with
`ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST` and a per-robot `ROS_DOMAIN_ID`
(`openral_cli._dds_scope.confine_real_scope`):

- The domain is a stable hash of the `robot_id` into 10-101 (above 101 collides
  with Linux ephemeral ports), re-hashed if it lands on a reserved domain
  (`RESERVED_DOMAINS`): 0, 42 (`tools/_demo_env.sh`), 77 (the sim), 50-99
  (per-PID test domains and lab harnesses) and 100-230 (test runs).
  39 domains remain free (10-49 minus 42), so several robot ids can share one
  (`openarm`, `makermods_metal` and `openamrobot_v2` all derive 43).
- An exported non-empty `ROS_DOMAIN_ID` wins; an exported empty value of either
  variable counts as unset. Simulations use the same range rule on domain 77
  (`confine_sim_scope`).
- The chosen scope is printed as `ros scope:` before launch, followed by the
  `export` line another terminal needs. `openral prompt` and `openral estop
  reset` run `rclpy` on their own shell's environment, so they reach the robot
  only on the same domain and range. Pass `--robot <robot_id>` instead and they
  derive the scope themselves (`join_robot_scope`), print the domain and where
  it came from, and act only if `openral_hal_<robot_id>` is on the joined graph
  (`require_robot_on_graph`, exit 3 otherwise). `openral dashboard --robot <robot_id>`
  joins the same way and prints the scope, but starts even when the robot is not up yet:
  its E-STOP answers "NOT CONFIRMED" until the safety kernel reports
  the stop and `openral_hal_<robot_id>` is on its graph, and it refuses reset, prompt, jog and skills
  while that HAL is absent (checked at every action, not only at start).
- DDS is bound to loopback ([below](#the-loopback-binding)).
- Before starting, the deploy refuses a graph that is already occupied
  (`assert_graph_unoccupied`; no env var overrides that). The separate refusal
  for a graph that cannot be *read* (`rclpy` fails to import) can be bypassed
  with `OPENRAL_ALLOW_UNVERIFIED_GRAPH=1`.

**An exported `SUBNET` is ROS's default, not a choice.** `source
/opt/ros/jazzy/setup.bash` exports `ROS_AUTOMATIC_DISCOVERY_RANGE=SUBNET`
whenever it is unset, so every freshly sourced shell carries it. The deploy
therefore treats `SUBNET` like an unset range and replaces it with `LOCALHOST`,
unless `OPENRAL_ALLOW_NETWORK_ROS=1` says the LAN is wanted. Any other exported
range (`LOCALHOST`, `OFF`, `SYSTEM_DEFAULT`) is the operator's and wins
(`openral_core.ros_graph_scope.discovery_range_is_ros_default`).

**Networked graphs need an explicit opt-in.** If `ROS_STATIC_PEERS` or a Fast DDS
`ROS_DISCOVERY_SERVER` is set, `RMW_IMPLEMENTATION=rmw_zenoh_cpp` (Zenoh reads
neither discovery variable and its router listens on every interface), a DDS
vendor config lists peers (`CYCLONEDDS_URI` with `<Peers>`, a
`FASTRTPS_DEFAULT_PROFILES_FILE` / `FASTDDS_DEFAULT_PROFILES_FILE` with
`initialPeersList` or `discoveryServersList`; a file that cannot be read counts too), or
`ROS_AUTOMATIC_DISCOVERY_RANGE` is anything but `LOCALHOST`, the deploy
refuses with `ROSConfigError` unless `OPENRAL_ALLOW_NETWORK_ROS=1` is set **and** the
graph runs under SROS2 in Enforce mode ([below](#sros2-enclaves-adr-0130)); when both
hold, `deploy_e2e.launch.py` logs one `deploy_e2e.real_robot_graph_networked` warning
per deploy (hand-run or `deploy run`). An unset
range still defaults to `LOCALHOST` when only `ROS_STATIC_PEERS` is exported,
so an opted-in graph reaches the listed peers, not the whole subnet. Opt in
only on a trusted, isolated network (a robot-only VLAN or a direct cable). `OFF` is refused outright: in Jazzy it hides nodes
even from each other on one host, so the robot's lifecycle nodes would never
find one another.

**A stop device on another machine is an addition, never the only one.** While the network is
out, a press there does nothing: the robot moves on until the connection is back, and only the
device's own log says that the stop is not confirmed. After the connection returned it took up to
5 s more with Cyclone DDS without the setting below and up to 1.7 s with Fast DDS (simulated robot,
cable out for 12 and 25 s, no SROS2). Keep a hardware e-stop wired to the robot within reach.

**After a cut, Cyclone nodes find each other again within a second.** Two processes that hear nothing
of each other for 10 s (a cable out, a machine that hangs) drop each other and meet again with the
next announcement, which Cyclone DDS sends every 8 s. An E-STOP pressed in that gap was unheard for
up to 7 s. Every `openral` command therefore sets `CYCLONEDDS_URI` to announce every second
(`apply_cyclone_config`). With it all 47 stops pressed 1 s after a cut of 12 or 25 s were heard
within 0.15 s, 22 of them with the setting on the robot's side only, so a stop device started by
hand on another machine needs nothing.

This is about a stop pressed **after** the link is back. During the cut use the robot's
hardware stop. A software stop pressed then can be lost, because a program repeats it for a few
seconds only: press it again until it is confirmed.

- Your own `CYCLONEDDS_URI` is left as it is; add the settings from
  [Middleware on a real robot](real-robot-middleware.md) to it. The `dds_transport_ready:` line
  says whose config is used (`cyclonedds_uri=openral` or `operator`).
- The same variable raises Cyclone's limit from 32 to 99 programs per computer.
- Whatever binds itself to loopback ([below](#the-loopback-binding)) sets it too: this repo's
  launch files when run by hand, the HAL and the stop sources. Any other program, and every one on
  a graph that you opened to the network, needs `eval "$(openral deploy env --robot <robot_id>)"`
  first, or it may not start beside 32 others.
- Under SROS2 Enforce it works the same: 20 of 20 stops pressed 1 s after a cut were heard within
  0.6 s. Without the setting 11 of 12 came up to 4 s late.
- Cost, measured on a 2.1 GHz Xeon: 32 idle nodes on one host used 6.7 % of one CPU core instead of
  1.6 %, and under SROS2 11 % instead of 6 %. 8 nodes on a network sent 3.8 kB/s instead of 0.6.
  With `ROS_STATIC_PEERS` each program announces itself 99 times a second to **each** peer: 38 kB/s
  instead of 1.5, measured without SROS2. For 35 programs that is about 11 Mbit/s for each peer, so
  on Wi-Fi use `SUBNET` where multicast works.
  *Estimate, not measured:* on a Jetson whose cores are half as fast, a graph of that size would use
  about 14 % of one core, or 22 % under SROS2.
- Measured with a simulated robot.

**Kernel limits are fixed after configure.** The safety kernel refuses every
`set_parameters` call once it has left `UNCONFIGURED`, and after a failed configure or any cleanup,
so a peer cannot relax a limit loaded from the manifest. Change a limit in
`robot.yaml` and relaunch.

**A hand-run launch is checked too.** `openral deploy run` sets the defaults
above; a hand-run
`ros2 launch openral_rskill_ros deploy_e2e.launch.py hal_mode:=real` (any
`hal_mode` other than `sim`) gets no
defaults but applies the same decision to the environment it was started with,
and refuses with `ROSConfigError` when the graph would reach other hosts —
including when `ROS_AUTOMATIC_DISCOVERY_RANGE` is unset, which ROS reads as
`SUBNET`, and when it is the `SUBNET` that `setup.bash` exports. The launch
checks rather than defaults: its own ROS node and every node it starts inherit
the environment `ros2 launch` was started with. It does add the
[loopback binding](#the-loopback-binding) and prints the line other terminals need. Export `ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST` and a non-zero,
non-reserved `ROS_DOMAIN_ID` first, or set `OPENRAL_ALLOW_NETWORK_ROS=1`.
`ROS_LOCALHOST_ONLY=1` (deprecated) also counts as host-confined, since rcl lets
it override both variables. The shared decision is
`openral_core.ros_graph_scope.require_host_confined_ros_scope`; the launch hook
is `_require_host_confined_real_graph` in `deploy_e2e.launch.py`.

**So is a hand-run vendor bringup.** Every in-tree `hal.real_bringup` launch
(`openral_hal_openarm` and `openral_hal_unitree` `real_bringup.launch.py`) applies the
same decision to its own environment before composing any node, through
`openral_core.ros_graph_scope.require_host_confined_real_bringup`; a new real bringup
must call it first too (`tests/integration/test_real_bringup_graph_gate_live.py` runs every
in-tree manifest bringup on a networked environment and fails when it is not refused). An
opted-in scope is logged by the bringup on a hand run and by the deploy launch's gate
under `deploy run`, once either way. An upstream vendor launch named in `hal.real_bringup`
carries no gate of its own: run it by hand only on a host-confined environment. The
check imports `openral_core`, so a hand run uses the OpenRAL venv interpreter:

```bash
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
.venv/bin/python "$(command -v ros2)" launch openral_hal_openarm real_bringup.launch.py
```

**The deadman watchdog and hardware E-stop: parameters fixed once configured.**
`openral_deadman_watchdog` and `openral_hardware_estop` refuse every
`set_parameters` on an already-declared parameter from the start of their first
`on_configure` on, also after a failed configure and after a cleanup, so a peer
cannot raise `safe_action_deadline_s` / `first_chunk_deadline_s` on a running
cell. A set before the first configure still works (nothing is supervised yet);
see `packages/openral_safety_watchdog/README.md`.

**Unitree G1: the blend parameters.** The G1 bringup runs NVIDIA's
`SafetyController` as `openral_hal_unitree/GuardedSafetyController`: it refuses
to configure with `max_blend_ratio_speed` outside (0, 1.0] /s, refuses every
runtime change to it, and resets `blend_ratio` to 0.0 on activation so the
policy starts blended out. `blend_ratio` itself stays writable (it is the
operator's gantry blend-in, at <= 1 /s), so under SROS2
([below](#sros2-enclaves-adr-0130)) only the operator enclave may set it;
without SROS2, host confinement is the only control on who that is, and a
networked graph cannot start without SROS2. Controller details are in
`packages/openral_hal_unitree/README.md`.

### The loopback binding

`ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST` and `ROS_LOCALHOST_ONLY=1` only limit
whom a participant announces itself to. They do not keep out another computer that
addresses this one directly. So a graph that stays on this host is also bound to
loopback, in one place, `openral_core.dds_loopback.bind_host_only_graph`:

- **Cyclone DDS:** `CYCLONEDDS_URI` gets 127.0.0.1 as the only interface, and a
  discovery tag derived from the host's boot id; a participant without it is ignored.
- **Fast DDS:** `FASTRTPS_DEFAULT_PROFILES_FILE` names `fastdds_host_only.xml`, the
  large-data profile with an `interfaceWhiteList` of 127.0.0.1, and
  `SKIP_DEFAULT_XML_FILE=1` leaves out a `DEFAULT_FASTRTPS_PROFILES.xml` in the working
  directory, which is named on stderr.

**`SUBNET` alone is nobody's choice.** `setup.bash` exports it into every sourced terminal, so
without `OPENRAL_ALLOW_NETWORK_ROS=1` everything below that binds itself reads it as "this host
only". With SROS2 on it refuses to guess and names both exports.

**A real robot's HAL checks the result** before it opens the motors, however it was started: a
graph that reaches other hosts needs the opt-in and SROS2, and on a host-only graph its own DDS
sockets must be on loopback (`require_loopback_sockets`). A HAL counts as real unless its class
says `simulated = True`, whatever `hal_mode` says. A simulated HAL checks its sockets too, and
warns when its graph is open to the network without encryption. A HAL whose vendor SDK holds
network sockets too is judged by a throwaway node in the same environment. Where the vendor's
`ros2_control` opens the motors itself, the launch makes the same socket check with one
throwaway node before it starts anything (`require_closed_launch_graph`), and not again when a
deploy starts the vendor's driver: that happens once nothing stops the robot, and at once. On Cyclone DDS only
the address it sends from can be checked, not the discovery tag.

**To stop a robot from a terminal, run `openral estop --robot <robot_id>`** (`openral estop`
for a sim). It binds itself, sends the stop until the safety kernel confirms it, and says
so when it is not confirmed. A terminal that is frozen (Ctrl+S) does not hold it back. Without `--robot` it says which ROS domain it stopped, and
names every real robot of this user on this computer that it did not stop. Do not type a `ros2` command for this: a process without the
binding cannot reach a bound robot on Cyclone DDS, and `ros2 topic pub` then only waits.

These set it themselves: `openral deploy sim|run`, `dashboard`, `estop`, `estop reset`,
`jog`, `prompt`, this repo's launch files when run by hand (except
`octomap_voxel_bridge.launch.py`), and the watchdog, pendant, human E-stop, compliance
and HAL nodes started with `ros2 run`. `record` and `calibrate camera` do with
`--robot`; `detect` does not. A stop source that hears no safety kernel for 6 s logs
`safety.no_kernel_heard` and repeats it until it does. The stop source's terminal needs the
robot's own `OPENRAL_ALLOW_NETWORK_ROS`: 1 for a robot you opened to the network, unset for one
on this host only. **After an update, start every stop source that you start by hand once, press
it, and look for `safety.stop_confirmed` in its log.** A plain `ros2` command does not, and
neither does `ros2 run` of any other node (the safety kernel, a perception or map node,
`foxglove_bridge`) or a vendor's own launch file. Before the first one in a terminal, and
again after a reboot:

```bash
eval "$(openral deploy env --robot <robot_id>)"      # `openral deploy env` for a sim
ros2 topic echo --once /openral/safety_status
```

The deploy prints the exact line for its own scope, and so does a hand-run launch. The line also
removes the binding of an earlier one that no longer fits, and carries the opt-in of a graph over
the network.
Restart a `ros2` daemon that was started without the binding: `ros2 daemon stop`. In a container, run the line inside it: the
Fast DDS path is that container's own. A container must share the host's network
(`network_mode: host`) to reach a robot on the host at all.

**Your own DDS configuration is kept.** A `CYCLONEDDS_URI` that selects no interface is
extended. One that selects a network interface, and a Fast DDS profile whose default
participant is not proven to use only 127.0.0.1 (at least one UDPv4 transport, every entry of its
`interfaceWhiteList` on loopback), are refused with the lines to change. A graph
that may leave the host (`OPENRAL_ALLOW_NETWORK_ROS=1`) is not bound. Without
`RMW_IMPLEMENTATION` both vendors are bound; other RMWs are refused, since they cannot be.

The vendor SDKs with a DDS of their own keep reaching the robot over its network
interface: Unitree's gets the interface named in code, and Flexiv's builds its own
transports (read from RDK 1.9; neither was tried on hardware with the binding).

The binding does not separate users of this host: any local process can join. SROS2
does ([below](#sros2-enclaves-adr-0130)).

## Setups that must opt in

Every in-tree real HAL runs on the deploy host (the vendor `ros2_control`
bringup and scene `drivers:` are started inside the same launch), so the
default needs nothing. Opt in when a node of the graph lives on another
computer, for example:

- a camera driver, HAL or `ros2_control` stack on a second machine (a Jetson
  next to the arm, a Thor/Orin cell driven from a workstation);
- `rviz2` / `ros2 topic echo` from a laptop (the Foxglove bridge and the robot
  dashboard are WebSocket/HTTP and need no DDS opt-in).

Run `openral security init <robot_id>` on the robot host and copy the keystore
(see [what each host needs](#set-it-up)). Then, on **every** host of that graph:

```bash
export ROS_DOMAIN_ID=23                     # same value everywhere; 1-49, not 42
export ROS_AUTOMATIC_DISCOVERY_RANGE=SUBNET # or LOCALHOST + ROS_STATIC_PEERS=<ip>
export ROS_SECURITY_ENABLE=true ROS_SECURITY_STRATEGY=Enforce ROS_SECURITY_KEYSTORE=<keystore>
export OPENRAL_ALLOW_NETWORK_ROS=1          # on every host: without it OpenRAL reads SUBNET
                                            # as setup.bash's own export and stays on this host
```

A same-host driver started by hand in another terminal (not from the scene's
`drivers:` block) must use the same scope: read the `ros scope:` line the deploy
printed and run `eval "$(openral deploy env --robot <robot_id>)"` in that terminal. Under SROS2 it must also run in the HAL enclave
(`export ROS_SECURITY_ENCLAVE_OVERRIDE=/openral/hal`): a driver in the default
enclave is refused publishing joint states and controller commands.

## SROS2 enclaves (ADR-0130)

Confinement limits who can reach the graph. SROS2 (DDS-Security) controls what a
participant that reaches it may do: every participant authenticates with an enclave's certificate and
is held to that enclave's signed permissions. **A networked real cell must run
under it**: with `OPENRAL_ALLOW_NETWORK_ROS=1`, `openral deploy run` and a hand-run
real launch also require `ROS_SECURITY_ENABLE=true`, `ROS_SECURITY_STRATEGY=Enforce`
and a keystore that holds the five OpenRAL enclaves for the graph's
`ROS_DOMAIN_ID`. There is no flag around it. A host-confined cell and a sim may
run secured too; whenever `ROS_SECURITY_ENABLE=true` is exported the keystore is
checked before launch (`openral_core.ros_security.require_secure_ros_graph`): every
enclave present, the signed governance admits the domain, and the signed permissions
really deny the protected surfaces (an allow-everything keystore made with plain
`ros2 security create_enclave` is refused).

A robot with peers (`OPENRAL_SCENE_PEERS`, ADR-0137) cannot run secured yet: its
`peer_voxels` node joins each peer's `ROS_DOMAIN_ID`, and the keystore covers only
this robot's domain, so under Enforce the peer grid would never arrive and the kernel
would refuse every chunk (`peer_voxel_unavailable`): the robot would start and never
move. `openral deploy run` and the deploy launch refuse peers up front while
`ROS_SECURITY_ENABLE=true` (`openral_core.scene_paths.refuse_peers_under_sros2`) until
the keystore covers the peer domains (#793). Until then a scene with peers runs without
SROS2, so every robot of it stays on one host under LOCALHOST discovery: a networked
real robot must run SROS2.

### Set it up

```bash
openral security init <robot_id>   # prints the exports below
export ROS_DOMAIN_ID=<id> ROS_SECURITY_KEYSTORE=~/.local/share/openral/sros2/<robot_id> \
       ROS_SECURITY_ENABLE=true ROS_SECURITY_STRATEGY=Enforce
openral deploy run --config <scene>.yaml
```

`openral security init` renders the robot's policy
(`openral_core.ros_security.render_sros2_policy`, kept as `policy.xml` in the
keystore), runs `ros2 security generate_artifacts` for the deploy's domain (the
exported `ROS_DOMAIN_ID`, else the robot's hashed one; `--domain-id` overrides,
77 for a sim), and makes the private keys owner-only. `--force` regenerates, but
not while a robot runs on that keystore here, in a container too, or another user's robot runs
here: a new terminal could no longer stop it.
A keystore keeps the policy of the release that made it. One made before `openral_skill_runner`
was a protected node still works, but does not protect that node: the deploy warns
(`ros_security.keystore_outdated`); stop the robot and regenerate it with `--force`.
Needs a sourced ROS 2 with `sros2` and `openssl` (`just bootstrap` and the OpenRAL images
install both); it names the package when one is missing. It also works where ROS finds a newer
`cryptography` than Ubuntu's (a conda ROS, or a venv on `PYTHONPATH`), which plain
`ros2 security` does not.

**Operator commands find the keys of a robot running here.** `openral estop`, `estop reset`,
`openral jog`, `openral prompt` and `openral dashboard` take the keystore from the running
safety kernel (`openral_core.ros_security.running_robot_security`), so a fresh terminal of
the user who runs the deploy, on the same host or in the same container, needs no
`ROS_SECURITY_*` export; the `ros scope:` line names the keystore. They cannot find it when
the safety kernel has died (use the hardware E-stop; the exports still reach the HAL), or when
another user, a container or another host runs the robot: export the variables there, or the
command does not see the robot. The deploy marks its kernel with the robot's HAL node
(`OPENRAL_ROBOT_HAL`), so with `--robot` a command never takes the keys of another model that
shares the derived domain. Without `--robot`, or beside a deploy without that mark, no keys are
taken when a robot without SROS2 runs on the same domain, and the command stops when two secured
robots run there or another user's robot runs on this computer beside yours; the dashboard that `openral sim run` starts
never looks for keys. Export the
variables of the one you mean. Root on the host does see a robot that root runs in a container:
the command then stops and names the keystore; run it inside the container. A dashboard started
before the robot must be started again. An exported `ROS_SECURITY_ENABLE` that is not empty is
left as it is. Plain `ros2` commands and vendor tools always need the exports.

A second host joins with the same keystore and exports. Give it only what it
needs: a laptop running `rviz2` needs the default enclave (`enclaves/` files plus
`public/`), never `private/` or another enclave's `key.pem`.

### Enclaves

| Enclave | Who | Denied |
| --- | --- | --- |
| `/openral/safety_kernel` | the C++ kernel | nothing |
| `/openral/hal` | the HAL, the vendor `ros2_control` bringup, scene `drivers:` | publishing `safe_action` / `estop_cleared` / `jog_step`; calling `estop_reset` / `jog_start` / `jog_stop`; lifecycle and parameter writes on protected nodes |
| `/openral/launch` | `ros2 launch` and `tools/lifecycle_autostart.py` | publishing command and state topics; the trajectory action |
| `/openral/operator` | the dashboard, `openral estop`, `openral estop reset`, `openral jog`, `openral prompt` | publishing `safe_action`, controller commands and state topics; the trajectory action; `/controller_manager/*`; lifecycle and parameter writes on protected nodes except `/safety_controller` parameters (the G1 blend-in) |
| `/` (default) | everything else, including any peer given the default key | all of the above |

- **Command topics:** `/openral/safe_action`, `/openral/estop_cleared`, `/openral/jog_step`.
  Only the kernel publishes `/openral/estop_cleared` (ADR-0140): the operator enclave asks it
  for a release through `estop_reset` / `jog_start` and may not publish one itself.
  Also `/*/commands`,
  `/*/joint_trajectory`, the action `/*/follow_joint_trajectory`, and the manifest's
  `onboard_compute.command_topic` / `gripper_command_topic`.
- **State topics:** `/joint_states`, `/openral_hal_*/joint_states`, and
  `onboard_compute.joint_state_topic`.
- **Protected nodes:** `openral_safety_kernel`, `openral_hal_*`,
  `openral_deadman_watchdog`, `openral_hardware_estop`,
  `openral_human_estop_forwarder`, `openral_compliance_recorder`, `openral_skill_runner`
  (its parameters hold the real-robot gates) and `safety_controller`
  (`change_state`, `set_parameters`, `set_parameters_atomically`).

Every enclave may subscribe to every topic and publish `/openral/estop` and
`/openral/stop_held` (a HAL's or runner's stop count: it can stop the robot, never release it).
**Serving** is denied where a fake server could answer the real one's callers
first: only the kernel may serve `/openral/estop_reset`, `/openral/jog_start` and
`/openral/jog_stop` (a fake "success" would make `openral estop reset` or `openral jog start`
report a release that never happened), and
only the HAL and kernel enclaves may serve `/controller_manager/*` and the
trajectory action. A protected node's own `change_state` / `set_parameters` stay
servable wherever it runs.

The reasoner runs in `/`, so under SROS2 it cannot cycle the kernel, the HAL or the
E-stop producers; such a `LifecycleTransitionTool` is logged as refused.

**How a process gets its enclave.** `ROS_SECURITY_ENCLAVE_OVERRIDE`, per process.
`openral deploy` starts `ros2 launch` in `/openral/launch`. The launch creates its own
ROS node, then hands its children `/` and names the kernel, HAL and dashboard
explicitly. The vendor bringup and scene drivers are wrapped in a scope that sets
`/openral/hal`. That scope covers what starts while the include is visited; a
bringup that defers a process (the Unitree `switch_controllers` step) pins the
enclave on it itself. A hand-run secured launch must export
`ROS_SECURITY_ENCLAVE_OVERRIDE=/openral/launch` or it is refused.

**Cyclone DDS quirk.** Cyclone DDS 0.10 (the version in Jazzy, and the RMW the OpenRAL images set; a bare Jazzy host defaults to Fast DDS) refuses to create a topic
that any deny rule names, even a publish-only rule: the HAL could not subscribe to
`safe_action` and the watchdog could not serve its own `set_parameters`. Fast DDS
does not have this problem. The keystore therefore lists an allow rule for the
opposite direction ahead of each one-sided deny (never for a surface denied in
both directions, so it grants no serving) and re-signs the permissions
(`openral_cli.security._allow_the_other_side`). The live test
`tests/integration/test_sros2_enclaves_live.py` checks both directions per enclave, on
Cyclone and Fast DDS. The `openral:x86` image ships Cyclone only, so docker-build's live
step installs Fast DDS for that run; a host without it skips the Fast DDS lane, never the
Cyclone one.

**Stops under SROS2.** `tests/integration/test_sros2_estop_sources_live.py` runs the real
kernel under Enforce and stops it from every source: the deadman watchdog, the hardware
pendant bridge, the human e-stop forwarder, the compliance recorder, the HAL, the dashboard
(its own node and the `ros2` fallback), `openral jog start` and `ros2 topic pub` in a secured
terminal. A process without the robot's keys cannot reach it, so its E-STOP does not arrive. On
the robot's host the dashboard finds the keys itself ([above](#set-it-up)); on another host, in
another container, as another user, or for a plain `ros2` command, export the four variables in
every terminal you may have to stop it from.

Under a secured Fast DDS, a publisher and a subscriber inside one process never match (they do
under Cyclone). A node must therefore not rely on hearing its own topics; the HAL latches its
tracking fault directly for that reason.

**Measured cost** (dev host, Cyclone): 1280×720 RGB at 30 Hz was received at 24.0 Hz
under encryption vs 26.6 Hz without, with 18 % more subscriber CPU.

### What it does not cover

- **Same-user key access.** Keys are files: a process running as the deploy user can
  read any enclave's key. Keep the keystore on the robot, owner-only, and give
  remote hosts only the default enclave.
- **Unlisted topics.** `/openral/prompt*`, perception topics, `/openral/result_only_goal`,
  `/openral/result_only_goal_watched` and `/cmd_vel` stay writable by every enclave. On a real
  robot OpenRAL reads `/cmd_vel` only through the relay, so what is written there passes the
  safety kernel's speed bound. The topic on which the HAL sends a platform its checked twist
  does not stay writable: a base part's `cmd_vel_topic` joins the command topics. Set it, then
  re-run `openral security init --force`; the deploy warns at start-up while the keystore is
  older than that rule.
- **Vendor topics outside the conventions.** Declare a HAL's controller topic under
  `onboard_compute` (`command_topic`, `gripper_command_topic`, `joint_state_topic`)
  so the policy names it, then re-run `openral security init --force`.
- **Rotation.** sros2 certificates last ten years and cannot be revoked; regenerate
  and redistribute to rotate.
- **Policy upgrades.** A release that adds a protected surface (e.g. `/openral/jog_step`,
  #847) refuses a keystore signed before it, whether or not the robot uses that surface: an
  older policy lets every enclave publish it. Generate the new one beside it
  (`openral security init <robot_id> --keystore <new dir>`), copy it to every host of the
  cell, point `ROS_SECURITY_KEYSTORE` at it and restart all of them together (nodes on
  different keystores cannot talk to each other); delete the previous keystore only once
  every host runs the new one.
- **Zenoh.** `rmw_zenoh_cpp` stays refused on a networked real cell.
