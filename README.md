<div align="center">

<img src="docs/assets/openral-logo.svg" alt="OpenRAL" width="96"/>

# OpenRAL

**The open harness for physical AI.**

Put AI-driven robots to work. OpenRAL takes a goal in plain words, plans it, runs it on the robot, checks every motion before it reaches the motors, and keeps the record of what happened.

[![Website](https://img.shields.io/badge/openral.com-white?logo=googlechrome&logoColor=black)](https://openral.com)
[![docker-build](https://github.com/OpenRAL/openral/actions/workflows/docker-build.yml/badge.svg?branch=master&event=push)](https://github.com/OpenRAL/openral/actions/workflows/docker-build.yml?query=branch%3Amaster)
[![ROS 2 Jazzy](https://img.shields.io/badge/ROS%202-Jazzy-22314E?logo=ros&logoColor=white)](https://docs.ros.org/en/jazzy/)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.12-blue)](pyproject.toml)
[![lerobot](https://img.shields.io/badge/lerobot-0.7.0-FF6F00)](https://github.com/huggingface/lerobot)
[![CUDA](https://img.shields.io/badge/CUDA-supported-76B900?logo=nvidia&logoColor=white)](docker/inference/Dockerfile.x86)
[![Docker](https://img.shields.io/badge/Docker-ready-2496ED?logo=docker&logoColor=white)](docker/inference/Dockerfile.x86)
[![Docs](https://img.shields.io/badge/📖%20Docs-developing-2088FF)](https://docs.openral.com/)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-OpenRAL-FFD21E)](https://huggingface.co/OpenRAL)
[![Discord](https://img.shields.io/badge/Discord-Join%20us-5865F2?logo=discord&logoColor=white)](https://discord.gg/3paXT2bVyB)

[Deploy](#deploy-on-a-robot) · [Safety](#safety) · [Fleet](#run-a-fleet) · [Audit](#ready-to-audit) · [What's in this repo](#whats-in-this-repo) · [Architecture](#architecture) · [Open and Pro](#open-and-openral-pro) · [Docs](https://docs.openral.com/) · [Discord](https://discord.gg/3paXT2bVyB)

<a href="https://openral.com"><img src="docs/assets/readme/hero.webp" alt="Animation: a humanoid, two robot arms and a mobile robot pack one order together while the reasoner's trace shows who does what" width="100%"/></a>

<sub>One goal, four robots. Rendered film of where OpenRAL is going; <a href="https://openral.com">watch it in full quality</a>.</sub>

</div>

---

## What is OpenRAL?

A robot policy can pick up a box. A deployment also needs something to decide which box, notice when it went wrong, stop the arm before it hits the rack, and show afterwards what happened. That something is OpenRAL, the open-source **Robot Agentic Layer**: the runtime between your AI models and your robot's motors, built on ROS 2.

- **Give it a goal, not a script.** An LLM reasoner splits "restock the shelf" into steps, picks a skill for each, checks the result, and retries or asks a person.
- **Swap skills like apps.** Every capability is an **rSkill**: a policy, detector, planner or navigation action, packaged on the Hugging Face Hub and installed with one command.
- **Keep the last word away from the model.** A separate C++ safety kernel checks every command. AI proposes; the kernel decides.
- **See and record everything.** A live console for the operator, traces for the engineer, and a compliance log for the auditor.
- **Change robots, keep the stack.** Each robot is one typed manifest. The same runtime drives an arm, a bimanual cell, a mobile manipulator or a humanoid, in a digital twin first and then on hardware.

It is Apache-2.0, safety kernel included.

---

## Deploy on a robot

<div align="center">

<a href="https://openral.com/fleet"><img src="docs/assets/readme/console.webp" alt="The operator console: a mobile manipulator restocks shelves, with its cameras, occupancy map, 3D world, reasoning trace, task list and E-STOP button" width="100%"/></a>

<sub>The operator console during a shelf-restocking mission. Recorded in simulation; a real deploy serves the same console.</sub>

</div>

You need Linux (Ubuntu 24.04 recommended) and [`just`](https://github.com/casey/just).

```bash
git clone https://github.com/OpenRAL/openral && cd openral
just bootstrap                          # uv + ROS 2 Jazzy + system deps
just sync --group sim                   # workspace + simulators (never bare `uv sync`)
source /opt/ros/jazzy/setup.bash
just ros2-build && source install/setup.bash
uv run openral doctor                   # check the host
```

Then take one workcell file from your desk to the real robot:

```bash
# Find the robot, cameras and GPU, and write the robot's manifest
uv run openral detect
# Rehearse on a digital twin
uv run openral deploy sim --config scenes/deploy/<cell>.yaml
# Check that the real cell is ready, then run on hardware
uv run openral deploy validate --config scenes/deploy/<cell>.yaml
uv run openral deploy run --config scenes/deploy/<cell>.yaml
# Give it a task
uv run openral prompt --robot <robot_id> "put the pen back in the cup"
```

`deploy sim` and `deploy run` boot the same ROS graph: driver, safety kernel, reasoner, world state and console. The [deployment guide](docs/tutorials/deploy/deploy-run-and-dashboard.md) covers the rest: choosing a reasoner model, the unit's serial number, and the reset a robot asks for on its first start.

**No robot yet?** [Run your first policy in simulation](docs/tutorials/sim/first-rollout.md), on a CPU. For the CLI without a clone, or the x86 deploy image, see [other install paths](docs/quickstart/index.md#other-install-paths).

### Where real hardware stands

OpenRAL is pre-1.0. OpenArm v2 and Galaxea A1 have been driven on physical benches, with a person attending. Hardware adapters also ship for SO-100/101, UR5e/UR10e, ALOHA, dual Flexiv Rizon, Unitree G1/H2 and OpenAMRobot 2.0; most of them still need their first validated run on a physical robot. [Status per robot](docs/reference/robots.md) · [Roadmap](docs/roadmap/index.md)

**Have one of these robots? [Tell us on Discord](https://discord.gg/3paXT2bVyB).** A bring-up on real hardware is the most useful contribution you can make.

---

## Safety

<div align="center">

<a href="https://openral.com/safety"><img src="docs/assets/readme/safety.webp" alt="Animation: the safety kernel predicts that an arm will hit a rack, refuses the command and stops it; an operator then jogs the arm clear from the console" width="100%"/></a>

<sub>The kernel predicts a collision, refuses the command and latches the stop. A person jogs the arm clear. Rendered film; <a href="https://openral.com/safety">watch it in full</a>.</sub>

</div>

**Nothing moves until the kernel says yes.** Python proposes, C++ disposes: every action chunk passes a separate, deny-by-default C++ process before a driver may execute it.

- **Checks on each command:** joint position, velocity and torque limits, Cartesian workspace and end-effector speed, NaN/Inf, and collisions with the robot itself, the world and the live voxel map, including predicted ones. Stale state drops the chunk.
- **A stop stays a stop.** An E-stop latches until a person resets it. On a real robot it also outlives a crash, a restart and a power cut.
- **An independent deadman watchdog** survives a kernel crash, and a deploy starts its robot only when everything that can stop it is running.
- **Off the network by default.** `deploy run` keeps the robot's ROS graph on its own host. Spanning machines takes an explicit opt-in plus SROS2 ([ROS graph security](docs/reference/ros-graph-security.md)).

<div align="center">

<img src="docs/assets/readme/workspace-banana.webp" alt="Simulated Franka arm picking a banana, with its confirmed workspace and grasp target drawn over the voxel map" width="49%"/> <img src="docs/assets/readme/workspace-orange.webp" alt="Simulated arm picking an orange, with its confirmed workspace drawn over the voxel map" width="49%"/>

<sub>What the robot knows about its workspace, drawn over its voxel map. Recorded in simulation.</sub>

</div>

**Know the limits.** OpenRAL is not safety-certified, and it does not replace your risk assessment or a hardware E-stop. A bridge for hardware E-stops ships, but no vendor's pendant driver does. A joint-position target is checked for range and for collisions at the target, not for the size or speed of the step to it: set those limits in the robot's controller. Acceleration and jerk limits are open work.

---

## Run a fleet

<div align="center">

<a href="https://openral.com/fleet"><img src="docs/assets/readme/fleet.webp" alt="The fleet console: two mobile manipulators restock shelves, with their cameras, a shared 3D map, one trace and an E-STOP FLEET button" width="100%"/></a>

<sub>Two mobile manipulators in one fleet console. Recorded in simulation.</sub>

</div>

**Start with one robot, free.** `openral robot link <code>` connects it to [openral.com](https://openral.com/dashboard) through its own tunnel, with no port to open and nothing to host. You get its console from anywhere: cameras, 3D world, reasoning trace and E-STOP. Remote prompts and skills stay off until you turn them on.

**Scale with [OpenRAL Pro](https://openral.com/fleet):**

- **One goal.** A super reasoner splits it into steps, hands each to a robot's own reasoner, and follows them until the goal is done.
- **One view.** Every robot's cameras and 3D model in one scene, with one trace.
- **One stop.** E-STOP FLEET sends a stop to every robot. Like any remote stop it is best effort, so keep the physical E-stop in reach.

Each robot keeps its own reasoner and its own safety kernel, so autonomy and safety stay on the robot. `openral deploy fleet`, which launches a whole multi-robot scene from one file, runs in simulation today.

<div align="center">

<img src="docs/assets/readme/fleet-topdown.webp" alt="Top-down timelapse of two mobile manipulators restocking the same shelves" width="70%"/>

<sub>The same kind of mission from above: two robots, shared shelves. Simulation timelapse.</sub>

</div>

---

## Ready to audit

When someone asks "why did the robot do that?", you should have an answer. Every real deployment writes one as it runs.

- **A compliance log on the robot, always on.** Failures, safety stops, sessions, operator interventions and the installed software go into an append-only, hash-chained log, with no network needed. If the log can no longer be written, the robot stops.
- **Built around the rules.** Record types and retention periods follow the EU AI Act and the EU Machinery Regulation. Operators appear only as pseudonymous ids, and no camera frames are logged.
- **Tools for the day you need it:** `openral compliance verify`, `hold`, `export`, `ship` and `inventory`.
- **The full story of a run.** OpenTelemetry traces cover reasoning, skills and safety decisions. `openral replay` joins them with a ROS bag into one timeline, and `--dataset-out` records what the policy saw.

The log helps you gather evidence; it does not make a deployment compliant by itself. Its hash chain finds damage and loss, not deliberate rewriting, so ship a copy off the robot. [How the compliance log works](docs/reference/compliance-log.md)

Pro adds a self-hosted compliance plane for all your robots: incident triage, draft serious-incident reports (AI Act Art. 73), evidence packs and RFC 3161 timestamps.

---

## What's in this repo

Everything you need to run a robot, under one license:

| | What you get | Docs |
|---|---|---|
| **Reasoner** | LLM planner with a closed, typed tool palette and bounded replanning. Claude, GPT, Cosmos 3 Edge and Qwen3.5 are curated; other models run unmeasured | [Reasoner](docs/reference/reasoner.md) |
| **rSkills** | Installable policies, detectors, scene VLMs, reward monitors, MoveIt 2 and Nav2 actions, and reasoner playbooks: `openral rskill install <id>` | [rSkills](docs/reference/rskills.md) |
| **Safety** | The C++ kernel, deadman watchdog, E-stop and SROS2 setup | [Overview](docs/architecture/overview.md), [network](docs/reference/ros-graph-security.md) |
| **Robots** | 27 typed manifests: arms, bimanual cells, mobile manipulators and humanoids | [Robots](docs/reference/robots.md) |
| **Sensors and world state** | RealSense, OAK-D Pro, ZED mini, UVC cameras and force/torque; detections lifted to 3D, voxel map, SLAM | [Sensors](docs/reference/sensors_landscape.md) |
| **Console and telemetry** | On-robot dashboard, OpenTelemetry, compliance log, LeRobotDataset v3 recorder | [Dashboard](docs/quickstart/dashboard.md), [Telemetry](docs/reference/telemetry.md) |
| **Simulation and benchmarks** | Digital twins and scored suites on MuJoCo, Isaac Sim, LIBERO, RoboCasa and more, to test a skill before it touches a robot | [Sim environments](docs/reference/sim-environments.md) |
| **CLI** | `detect`, `deploy`, `rskill`, `estop`, `compliance`, `replay`, `security`, `sim`, `benchmark` and more | [CLI reference](docs/reference/cli.md) |

**Policies you can run:** SmolVLA, pi0.5, GR00T N1.7, xVLA, MolmoAct2, ACT, Diffusion Policy, 3D Diffuser Actor, OpenVLA(-OFT), RLDX-1, NaT VLA, Cosmos 3, LingBot-VLA/VA, Xiaomi XR-1 and InternVLA-N1. Licenses and versions differ per checkpoint: [VLA compatibility](docs/reference/vla_compatibility.md).

**Where it runs:** x86_64 with an NVIDIA GPU is the reference host, with a [deploy image](docker/inference/Dockerfile.x86) (driver >= 580.65). Jetson AGX Orin, Jetson Thor and DGX Spark run from source; support varies per model ([aarch64 support](docs/reference/aarch64-support.md)). Apple Silicon is for development only.

OpenRAL builds on ROS 2, tf2, MoveIt 2, Nav2, Isaac ROS and `ros2_control` instead of reinventing them.

---

## Architecture

Seven layers with typed contracts between them. A slow reasoner (S2) decides what to do, a fast policy (S1) does it, and the safety kernel stands between both and the motors.

```mermaid
flowchart TB
    subgraph S2["S2 · slow reasoning (event-driven, ~0.2 Hz)"]
        REASON["<b>4 · Reasoning</b><br/>LLM planner → typed ReasonerToolCall<br/>(execute_rskill · lifecycle_transition · emit_prompt · ...)"]
    end

    subgraph S1["S1 · fast policy (30–200 Hz, async action chunks)"]
        RSKILL["<b>3 · rSkill</b><br/>VLA visuomotor policy"]
    end

    HAL["<b>0 · HAL</b> — manifest-driven sim and real adapters"]
    SENSORS["<b>1 · Sensors</b> — SensorSpec → ROS 2 topics"]
    WORLD["<b>2 · World State</b> — tf2 snapshot @ 30 Hz<br/>+ lifted detected_objects"]
    SAFETY["<b>5 · Safety</b> — C++ kernel, deny-by-default<br/>E-stop on fault"]
    OBS["<b>6 · Observability</b><br/>OpenTelemetry spans + LeRobotDataset v3"]

    HAL --> SENSORS --> WORLD
    WORLD --> RSKILL
    WORLD --> REASON
    REASON -- execute_rskill --> RSKILL
    RSKILL -- action chunk --> SAFETY
    SAFETY -- vetted command --> HAL

    RSKILL -.- OBS
    REASON -.- OBS
    SAFETY -.- OBS

    classDef safety fill:#fde8e8,stroke:#c81e1e,color:#7a1010;
    classDef policy fill:#e8f0fe,stroke:#1a56db;
    classDef obs fill:#eafaf1,stroke:#057a55;
    class SAFETY safety;
    class RSKILL,REASON policy;
    class OBS obs;
```

Pydantic schemas in `python/core/` are the layer contracts. Details: [Architecture overview](docs/architecture/overview.md), [repo map](docs/architecture/repo-map.md).

---

## Open and OpenRAL Pro

The harness is free: runtime, safety kernel, console, compliance log and the open rSkill catalog. Pro makes it faster on the robot and ready for a fleet and an auditor. [Compare them](https://openral.com/pro#compare) or [talk to us](https://openral.com/?topic=pro#contact).

This repo is uniformly Apache-2.0 and ships the protocols plus the extension seams. Commercial capabilities live in the private `OpenRAL/openral-pro` monorepo and plug in through the `openral.runtime_backends`, `openral.policy_attach_hooks`, `openral.detector_tiers`, `openral.depth_estimator_backends` and `openral.pro_modules` entry-point groups. Open code never imports `openral_pro*` (`tools/check_no_pro_imports.py`).

| Capability | Where it lives |
|---|---|
| Typed runtime, reasoner, C++ safety kernel, E-stop, SROS2 | open |
| Operator console, one remote robot, on-robot compliance log | open |
| fp32 / fp16 / bf16 weights, PyTorch / ONNX runtimes | open |
| Fleet console and super reasoner, more robots, teammates and roles | Pro |
| Self-hosted compliance plane: incidents, evidence packs, timestamps | Pro |
| Weight formats of 8 bits or fewer (int8, fp8, NF4, nvfp4) | Pro; quantized rSkills stay in the catalog and refuse to load without it |
| TensorRT engine runtime, GStreamer / DeepStream NVMM zero-copy path | Pro (open has the entry-point seam and deploy-scene knobs) |
| World Action Model (WAM) implementations | Pro |
| Multi-robot launch (`openral deploy fleet`), premium rSkills | Pro |
| Safety-kernel contact exemptions that relax a verdict | Pro, behind the kernel's exemption-provider interface; every refusal-only check is open |

Rationale: [Design decisions](docs/decisions.md).

---

## Contributing and community

- Setup: [Development guide](docs/contributing/development.md), [toolchain cheatsheet](docs/contributing/toolchain.md), [test tiers](tests/README.md). Run `just test && just lint` before a PR.
- Rules: [CONTRIBUTING.md](CONTRIBUTING.md) and the engineering playbook [CLAUDE.md](CLAUDE.md). Search the [public-symbol inventory](docs/METHODS.md) before adding a helper.
- [Discord](https://discord.gg/3paXT2bVyB) for questions; [hello@openral.com](mailto:hello@openral.com) for general enquiries.
- Security and safety disclosures: [private vulnerability reporting](https://github.com/OpenRAL/openral/security/advisories/new) or [security@openral.com](mailto:security@openral.com), never a public issue. Conduct reports: [conduct@openral.com](mailto:conduct@openral.com).

See also [SUPPORT.md](SUPPORT.md) and [GOVERNANCE.md](GOVERNANCE.md).

## License

Apache-2.0, see [LICENSE](LICENSE). Third-party model weights keep their upstream licenses (Apache-2.0, MIT, NVIDIA non-commercial, ...); the loader shows each weight's license at install time.
