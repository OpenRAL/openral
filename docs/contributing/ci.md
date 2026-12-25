# CI overview

What runs on a pull request, what blocks the merge, and how the slow suites (heavy lanes, live-ROS, RoboCasa, HIL) are scheduled. Workflow definitions live in [`.github/workflows/`](https://github.com/OpenRAL/openral/tree/master/.github/workflows); which tests a diff selects is in [Selective testing](selective-testing.md).

## Workflows

| Workflow | Runs on | What it does |
| --- | --- | --- |
| `quality` | every PR, merge-queue entries | `uv lock --check`, everything `just lint` runs (ruff, mypy `--strict`, the drift checks), schema drift, `mkdocs build --strict`. |
| `test-selective` | every push, merge-queue entries | Selects the pytest targets your diff touches and runs them (`select-and-test`). |
| `DCO` | every PR (passes through on merge-queue entries) | `Verify Signed-off-by`: every commit must carry a `Signed-off-by` line. |
| `test-ros2` | every PR, merge-queue entries | `colcon build` + ctest for the C++ / ROS 2 subset (the safety kernel and its dependencies) that the Python selector skips. |
| `heavy-lanes` | merge-queue entries (deferred on the PR head), manual | One job per opt-in dependency group (LIBERO, RoboCasa, GR00T, ...). |
| `docker-build` | push to `master` (path-filtered), manual | Builds `openral:x86`, runs the live-ROS suite in it, pushes to GHCR. |
| `pages` | push to `master` | Deploys MkDocs to docs.openral.com. |
| `cache-warm` | `master` when `uv.lock`, `robots/**`, the robot asset pins in `openral_hal` or the test setup changes | Refills the uv and robot-asset caches that PR runs restore. An asset cache with a file missing is not saved; the log says which. The action names the reference schemes it covers. |
| `reasoner-models` | `master` when `REASONER_MODELS` changes | Exports the curated model list for the website. |
| `wheel-install` | PRs that change `python/*/src/`, a `python/*/pyproject.toml`, `scripts/install.sh` or the check itself, daily, on dispatch, and before `release-pypi` publishes | Builds the wheels, installs `openral-cli` from them without `uv.lock`, then runs `openral doctor` and imports both OTLP exporters, lerobot's policies and every module of the wheels. Except before a release, a second job runs the published one-line installer. Neither job is a required check: a broken release must not block its fix. |
| `dependency-audit` | weekly, manual | `pip-audit` over the versions in `uv.lock`. Never blocks a merge; a red run means a locked version has a published advisory. |
| `release-please`, `release-pypi` | `master` / tags | See [Releasing](releasing.md). |

Queueing needs `quality`, `select-and-test`, `heavy-lanes` and `Verify Signed-off-by` green on the PR head and every review thread resolved; merging needs the same four green on the PR's merge-queue entry (see [Merge flow](#merge-flow)). Stale runs on the same branch are cancelled when you push again, except `docker-build` on `master`.

## Review policy

Every change reaches `master` through a PR that the maintainer reviews and merges. The branch ruleset requires a PR, the four green checks and resolved threads, but **0 approving reviews**: GitHub does not let an author approve their own PR, so a required approval would force a ruleset bypass on every merge. Only `OrganizationAdmin` can bypass it.

When a second account gets write access, set required approvals back to 1 (with code-owner review) the same day, or that account could merge its own PRs unreviewed.

Fork PRs run CI like any other PR, except a brand-new GitHub account's first PR, which waits for a maintainer to click "Approve and run".

## Job graph

```
test-selective.yml (every push):
select ── core_selected (12 file-shards + isolated) ── select-and-test (required)

heavy-lanes.yml (merge-queue entry; on the PR head only the gate runs):
lanes-select ── lane (one job per dependency group) ── heavy-lanes (required)
```

Design points:

- `select` runs `select_tests.py` in an ephemeral `uv run --isolated --with pydantic` env, so selection costs seconds.
- `core_selected` and `lane` are skipped when nothing is selected; a docs-only PR does no test work. A blast-radius diff selects every test root, so it takes the same job.
- A shard with nothing to run exits before setup. Fork-isolated targets get their own shard.
- Lanes run in parallel, so wall time is the slowest lane, not the sum. The pure-CPU `lowering` lane runs round-robin over 4 processes.
- Only `master` saves the uv and asset caches (`cache-warm.yml`); PR runs restore them.

## Merge flow

`master` uses GitHub's merge queue (issue #807). When a PR is ready, click **Merge when ready** (or `gh pr merge <n> --squash`); do not merge `master` into it first. The queue builds each entry as `master` + the PRs queued ahead + this PR and runs every required check on that commit (`merge_group` event). Entries that pass are squash-merged in order. One that fails is removed from the queue and the entries behind it are rebuilt without it, so a batch of ready PRs lands in one CI cycle instead of one cycle per PR.

To enter the queue a PR needs the four required checks green on its head and every review thread resolved (the ruleset's conversation-resolution rule). Drafts cannot be queued. A push to a queued PR takes it out of the queue.

### Heavy lanes run in the queue

`heavy-lanes` runs its lanes only on the queue entry, which is exactly what will land. On the PR head its `pull_request` run executes the gate job alone and passes with "Heavy lanes run when this PR is added to the merge queue": GitHub requires every required check green on the head before queueing, and nothing reaches `master` without the entry's real run. A lane failure therefore shows up as the PR dropping out of the queue; open the entry's `heavy-lanes` run from the PR timeline, fix, push and queue again.

To see the lanes before queueing, dispatch them on your branch: Actions → heavy-lanes → "Run workflow". The result lands on that commit as a `heavy-lanes` commit status (a dispatched run's check runs are not linked to a PR), so a failed early run blocks queueing until the next push.

**Fork PRs** need nothing special: a queue entry runs in this repository on the merged commit, with the workflow's read-only `contents: read` token, and the lane jobs reference no secrets. The workflow file that runs is the one in the entry, so review a fork's `.github/` changes before queueing it, as before merging.

**The release PR** short-circuits in the queue too: a queue entry's ref is `gh-readonly-queue/master/pr-<n>-<sha>`, not the branch, so `tools/check_release_diff.py` alone decides that the diff is version churn. Queued behind other PRs, the entry's diff can include theirs and then selects tests normally; queue the release PR on its own.

### Queue settings

The `protect_default_branch` ruleset carries a `merge_queue` rule: squash merge, build up to 5 entries at once, merge 1–5 per group without waiting for a minimum, all entries green (`ALLGREEN`), and a 60-minute check timeout (heavy lanes take about 20 minutes plus runner queueing). Changing them is an `OrganizationAdmin` edit to the ruleset.

## `docker-build` and the live-ROS suite

`docker-build` builds the open GStreamer-free deploy image `openral:x86` from `docker/inference/Dockerfile.x86` (about 15-20 min). It is **not** a PR check. On push to `master` it runs only when something it builds or tests changes: any path the Dockerfile copies (`python/**`, `packages/**`, `cpp/**`, `robots/**`, `rskills/**`, `scenes/**`, `benchmarks/**`, `tools/**`, the lock files) or the tests (`tests/**` except `tests/hil/**`). A run on `master` is never cancelled by the next merge; a merge that lands meanwhile waits for it, and only the newest one waiting runs. Run it against your branch with `gh workflow run docker-build.yml --ref <branch>`; a manual run never pushes the image.

The job then commits a copy with Fast DDS, `ros2_control`, `ros2_controllers` and `example_interfaces` as `openral:x86-live` and runs the live-ROS suite in it. These tests (reasoner dispatch, Tier-C critic producer, HAL sim-sensor `/tf` guard, kernel bands, Nav2 scan filter, ...) need a real DDS graph and the colcon overlay, so they are gated behind `OPENRAL_TEST_ROS_LIVE=1`. `docker-build` is the only CI surface with a real ROS 2 install: the `test-selective` runner has none, so anything not run here would `importorskip` silently.

| Caller | Environment |
| --- | --- |
| `just test-ros-live` | Your host, after `source /opt/ros/jazzy/setup.bash && just ros2-build && source install/setup.bash`. No GPU needed. |
| `docker-build`, "Live ROS tests" step | `openral:x86-live`, one container per shard, each on its own Docker network (DDS discovery would otherwise cross containers). |

Both run [`scripts/ros_live_tests.sh`](https://github.com/OpenRAL/openral/blob/master/scripts/ros_live_tests.sh), which owns the target list. Narrow a local run with `just test-ros-live -k <expr>`; `OPENRAL_LIVE_SHARD=2/4 just test-ros-live` reproduces CI shard 2 of 4. Shards are balanced from wall times in `scripts/ros_live_durations.txt`. A test that asserts a wall-clock bound carries `@pytest.mark.wall_clock`; shards deselect it and `OPENRAL_LIVE_SHARD=quiet` runs it alone afterwards.

To add a live-ROS test:

1. Gate it on ROS (`pytest.importorskip("rclpy")`, `ROS_DISTRO`, ...), so it skips on a host without it.
2. Add the file to `TARGETS` in `scripts/ros_live_tests.sh`, or to `ISOLATED_TARGETS` if it needs its own process or MuJoCo.

`tests/unit/test_ros_live_targets.py` fails if any ROS-gated test file outside `tests/hil/` is in neither list. A file the image cannot run goes in that test's `NOT_IN_THE_LIVE_SUITE` with the reason.

A skip in CI fails the shard unless `[ros_live_gaps]` or `[capability_gaps]` in [`tools/test_selection.toml`](https://github.com/OpenRAL/openral/blob/master/tools/test_selection.toml) declares it (except `ros`: the image has ROS). Each shard ends with what it skipped and why. Local runs are not judged; set `OPENRAL_LIVE_REPORT=1` to get the same check.

`rclpy.shutdown()` does not end a node's DDS participant; `destroy_node()` does. After each test file the root `conftest.py` destroys the nodes that the file has shut down, so they cannot reach the next file in the process, and fails the file for a node that still runs (`leaves ROS nodes running in this process`). Destroy that node in the test's teardown.

If a run prints `DDS threads still alive at session end`, a test leaked an rclpy node or context. Fix that test's teardown; the repo-root `conftest.py` already shuts rclpy down at session end.

Tests that assert a VLA reaches the reasoner's palette use the `require_policy_runtime` fixture (`tests/integration/conftest.py`). Locally they skip, naming the missing `just sync --group`; CI sets `OPENRAL_TEST_REQUIRE_POLICY_RUNTIMES=1`, which turns that skip into a failure.

## The RoboCasa sim suite (manual)

The RoboCasa-gated tests under `tests/sim/` need the colcon overlay (they spawn the real `safety_kernel_node`), MuJoCo and a provisioned RoboCasa backend with about 23 GB of assets. No CI runner has that disk and a self-hosted runner is not safe on this public repo (below), so the suite is manual. `scripts/robocasa_sim_tests.sh` holds the target list; `tests/unit/test_robocasa_sim_targets.py` fails if a RoboCasa-gated file is missing from it.

```bash
source /opt/ros/jazzy/setup.bash && just ros2-build \
  && source install/setup.bash && just test-robocasa-sim
```

If the venv lacks `robocasa` after `just sync`, provision it:

```bash
OPENRAL_AUTO_INSTALL_DEPS=1 uv run --no-sync python -c \
  "from openral_sim._deps import ensure_backend_deps; ensure_backend_deps('robocasa_kitchen')"
```

Run it before merging anything that touches the kernel, the `panda_mobile` manifest, the HAL sim bridge or a `scenes/deploy/robocasa_*.yaml` pin. On a small machine narrow it with `-k` (a kitchen compose is memory-hungry; extra args are appended, so a path adds to the target list rather than selecting it).

## Lab HIL runners: none registered

No self-hosted runner is registered for this repository, and none should be until the blocker below clears. The `[self-hosted, lab-<robot>]` labels in `tests/hil/` docstrings say where a gate would run, not a lane that exists. HIL runs by hand on the cell; without `--hil` ([development](development.md#hardware-in-the-loop)) every HIL file is skipped unimported; with it, each still gates on a live hardware probe and skips off-rig. No workflow passes `--hil`.

**Why not.** A runner label is a routing request made by a workflow, not an access control. For `pull_request`, GitHub runs the workflow definition from the fork's ref, and this public repo has fork-reachable `pull_request` workflows (`dco`, `heavy-lanes`, `quality`, `test-ros2`, `test-selective`). A fork PR could add `runs-on: [self-hosted, lab-openarm]` with arbitrary steps and get code execution on the lab host: its SSH keys, `gh` credentials, LAN access to the robots and, for `lab-openarm`, the CAN buses of a powered arm. Safe triggers on the protected workflow do not help; the exposed asset is the runner.

Registering one needs **either** an organisation runner group restricted to selected repositories *and* selected workflows (an Enterprise feature; this org is on GitHub Free), **or** HIL moved to a private mirror repo with no fork-reachable triggers, dispatched only by `workflow_dispatch` / `repository_dispatch`. Neither exists.

If one is ever registered, the lane must be dispatch-only with a `timeout-minutes` at or under the 10-minute HIL budget, and the runner service must not run as root (a job that can write CAN as root can also edit the udev rules that keep left and right buses from swapping).

!!! warning "A `lab-openarm` lane must never start the OpenArm graph unattended"
    `just hil-openarm-deploy` is non-motion and attaches to a graph someone else started. Starting `openral deploy run` on real OpenArm hardware energises both arms, and must be treated as a motion event: upstream's plugin drives every joint to zero, and OpenRAL's patch that holds the present pose instead has not been tried on a real arm. A CI lane must never launch it, and `tests/hil/test_openarm_slot_group_motion.py` must keep its `OPENRAL_OPENARM_ATTENDED=1` gate unexported on any runner host.
