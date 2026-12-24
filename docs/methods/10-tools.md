# Tools

> Part of the OpenRAL [public-symbol inventory](../METHODS.md). Hand-curated; `(LNN)` markers are refreshed by `tools/refresh_methods_linenos.py`.

### `tools/lifecycle_autostart.py`
_Drives a lifecycle node through `configure` → `activate` after `ros2 launch` brings it up. Spawned per node by `deploy_e2e.launch.py` for the HAL, safety kernel, reasoner, E-stop sources, and (via its private `_poll_autostart`) the segmenter and the #418 object tracker._

- `--transition-timeout-s` — Per-transition spin budget, default `300.0`; the HAL's budget is derived per scene, not hardcoded — raise the scene's `backend_options.boot_timeout_s` instead of this flag.
- **Why the HAL's is derived.** The bound must cover the whole `on_configure`, including a sidecar's spawn — some backends need far more than 300 s to boot, so the timeout is set per scene rather than fixed.
- **SROS2 (ADR-0130).** Under `ROS_SECURITY_ENABLE=true` it joins as `LAUNCH_ENCLAVE`, the only enclave allowed `change_state` on the kernel, the HAL and the E-stop producers, so every autostart the launch spawns is covered without per-call wiring.
- `--required` (flag) — Treat an absent `change_state` service as a failure (exit 1) instead of informational, so a missing node cannot come up looking healthy; used for the deadman watchdog so a deploy without it refuses to run.
- **Transitions carry their label as well as their id.** rclpy refuses an invalid labelled `ChangeState` with `success=False`, but an id-only one raises out of the target's service callback and kills the node; with the label, a transition another activator already made redundant is refused harmlessly.
- **A dropped reply is noticed by polling.** The `change_state` wait is spun in `_POLL_SLICE_S` (2 s) slices with a `get_state` read between them, accepted as soon as the state is the transition's goal (`_GOAL_STATES`: CONFIGURE → `inactive`/`active`, ACTIVATE → `active` only). Jazzy can drop a reply (`failed to send response (timeout)`); the launch_ros event chain then never sends ACTIVATE, which left the segmenter and the tracker INACTIVE for whole #418 trials.
- `_GOAL_STATES: dict[str, set[str]]` (L49) — per-transition FSM states that mean it landed; `inactive` is not evidence an ACTIVATE advanced.
- `_CONFIRMED_STATE: dict[str, str]` (L51) — the state a transition answered `success=True` lands in (`_drive_transition`'s return).
- `_POLL_SLICE_S: float` (L54) — slice of the `change_state` wait between `get_state` reads.
- `_STATE_TO_TRANSITION: dict[str, list[int]]` (L41) — `--target` → the `Transition` constants to drive in order (`inactive` = CONFIGURE; `active` = CONFIGURE then ACTIVATE).
- `main() -> int` (L154) — CLI entry; parses `--node` / `--target` / `--required` / `--service-timeout-s` / `--transition-timeout-s` (documented above) and drives the transitions via `_drive_transition`. Exits 0 only when `--target` is confirmed: the state `_drive_transition` confirmed the last transition in (a read of its goal state, or `success=True` → `_CONFIRMED_STATE`), not one more `get_state` read, whose 5 s timeout on a busy node read `""`; with no transition to drive, the first read. `deploy_e2e.launch.py` gates Nav2 on the HAL autostart's exit code, and on a sim HAL a non-zero exit (the HAL never reached ACTIVE) ends the graph with exit 1 and an ERROR-level `FATAL:` line. Runs with `output="screen"` there, so its own reason (a transition timeout, an absent service) is on the console.

### `tools/profile_policy_load.py`
_One-shot wall-time breakdown of a single policy load. Drives `openral_sim.factory.make_policy` against an in-tree rSkill manifest and prints a phase-by-phase summary. Use when a launch or `openral sim run` is slow to first action, to see where the seconds go._
_Wired as `just profile-load <rskill> [args]`. Families whose adapter lacks a phase-timer helper report "no phase_timer events captured", but the end-to-end total is still valid._


- `class _PhaseCapture` — `structlog` processor that buffers `_start` / `_done` events and pairs them by name. Insertion-ordered so the rendered table mirrors the actual load order. (L35)
- `_parse_args(argv) -> argparse.Namespace` — `--rskill <dir>` (required), `--device` (default `auto`). (L69)
- `_build_env_cfg(rskill_dir, *, device) -> _SimpleEnvCfg` — Builds a minimal env_cfg from `<rskill_dir>/rskill.yaml`; mirrors `rskill_runner_node._SimpleEnvCfg`. (L103)
- `_render(pairs, total_s) -> str` — Formats the captured pairs as `phase / elapsed_s / share` columns plus an `(unaccounted)` row when phase coverage misses >1 s. (L122)
- `main(argv=None) -> int` (L149) — Late-imports `openral_sim.factory.make_policy` so the import cost lands inside the profiled total; reports `HF_HUB_OFFLINE` status alongside the result.

### `tools/viz_collision.py`
_Overlays a robot's kernel collision primitives — the shapes the C++ safety kernel checks — on its real meshes at any joint pose, for eyeballing whether they clear the robot without running a deploy. Standalone inspection tool, not a pytest test; run with `PYTHONPATH=packages/openral_safety`._

- `--viewer` — interactive MuJoCo window; `--screenshot PATH` writes an offscreen PNG; `--rviz` publishes the primitives as markers in RViz. `--robot <id>` (default `so101_follower`) and `--deg <j...>` set the pose in degrees.
- `main() -> None` (L334) — CLI entry; builds the robot's kernel collision primitives and dispatches to the viewer/screenshot/RViz renderer named above.

### `tools/openamrobot_v2_urdf.py`
_Builds `robots/openamrobot_v2_upstream/openamrobot_v2_upstream.urdf` (upstream's expansion at the grocery scene's pin with the ros2_control/transmission blocks dropped and the roadmap model's two totes added) and `robots/openamrobot_v2/openamrobot_v2.urdf` from upstream's vendored expansion (`robots/openamrobot_v2/upstream/combined_robot.urdf`) plus OpenRAL's camera overlay (OpenArm's wrist mount, the head ZED lens pose) with the `<ros2_control>` / `<transmission>` blocks dropped (the `<gazebo>` blocks stay: their `DiffDrive` plugin is upstream's declaration of the drive wheels, which `isaac_manifest_scene.urdf_diff_drive` reads). `--check` fails on a stale file (`tests/unit/test_openamrobot_v2_urdf_overlay.py`); `--expand UPPERBODY PLATFORM OPENARM_DESC [--robot openamrobot_v2|openamrobot_v2_upstream]` re-vendors that robot's upstream file from three checkouts with ROS 2 `xacro`._

- `UPSTREAM_URDF: Path` (L44) — the vendored upstream expansion.
- `OVERLAID_URDF: Path` (L45) — the overlaid file the manifest loads.
- `XACRO_ARGS: tuple[str, ...]` (L52) — the only non-default xacro argument, `sim_dynamics:=on`.
- `CAMERA_MOUNTS: dict[str, tuple[str | None, str, str]]` (L57) — joint → (new parent or `None`, xyz, rpy) for the four camera joints the overlay moves.
- `NON_DESCRIPTION_TAGS: tuple[str, ...]` (L98) — top-level tags dropped.
- `MARKERLESS_LINKS: tuple[str, ...]` (L100) — links whose placeholder boxes are dropped.
- const `UPSTREAM_ONLY_URDF: Path` (L48) — `openamrobot_v2_upstream`'s vendored expansion.
- const `STRIPPED_URDF: Path` (L49) — its stripped URDF.
- const `TOTE: dict[str, float]` (L84) — the roadmap model's totes fitted to this base: footprint (0.33 x 0.207 m, upstream 0.38 x 0.228), floor height, wall height (10 cm, upstream 20), rail/leg size, leg foot heights.
- `upstream_robot(upstream_xml) -> str` (L183) — `openamrobot_v2_upstream`'s URDF: `strip` plus the two tote links (thirteen boxes each: floor, walls, rails, legs; fixed to `base_link`).
- `strip(upstream_xml) -> str` (L103) — upstream's URDF with comments and the ros2_control/transmission blocks dropped.
- `overlay(upstream_xml) -> str` (L196) — the overlaid URDF text (comments dropped, `ET.indent`). The CLI's `--check` (read-only) and `--expand` (re-vendor: overlays the new expansion in memory before writing either file) are mutually exclusive.
- `expand(upperbody, platform, openarm_description) -> str` (L223) — runs upstream's `combined_robot.xacro` from a scratch ament prefix (path-independent header).
- `main(argv=None) -> int` (L269) — CLI entry: rewrite (default), `--check`, `--expand`.

### `tools/export_grocery_store_layout.py`
_Writes `scenes/deploy/assets/grocery_store/layout.json`, the grocery store the `grocery_store` sim scene composes, from an openamr-upperbody-sw checkout's `simulation/scenes/grocery/store.py` (`ea20059` + #169's `a9d0451`): `layout()` with the tote parts expanded, floats at 6 significant digits, one entry per line. `--check` compares instead, including the recorded `store_yaml_sha256`. Imports the checkout's `store.py`: trusted clones only._

- `LAYOUT: Path` (L26) — the committed layout file.
- `SOURCE: dict[str, object]` (L27) — the `source` block: upstream repository, pin, patches, licence and copyright.
- `export(checkout) -> str` (L47) — the `layout.json` text for that checkout.
- `main() -> int` (L92) — CLI entry: write (default) or `--check`.

### `tools/export_real_grocery_shop.py`
_Exports the OpenAMRobot roadmap's three.js dark store (docs.openamrobot.ai/assets/roadmap/robot.html) into `scenes/deploy/assets/real_grocery_shop/` and writes `scenes/deploy/openamrobot_v2_upstream_real_grocery_shop.yaml`. The live scene is dumped in a browser with `DUMP_JS`; `--dump`/`--page` convert it, a bare run rebuilds the layout and the deploy scene from the committed assets, `--check` compares them and writes nothing (run by `tests/unit/test_real_grocery_shop_layout.py`)._

- const `ROOT: Path` (L55) — the repo.
- const `OUT: Path` (L56) — the committed asset directory.
- const `ROBOT_YAML: Path` (L401) — the robot whose payload decides what is graspable.
- const `DEPLOY_YAML: Path` (L624) — the generated deploy scene.
- const `DUMP_JS: str` (L58) — run in the page: posts every mesh, material and texture of the `store` group.
- `parse_plan(page) -> dict` (L120) — `plan.json`: shelf constants, planograms, product catalogue and gripper figures from the page source.
- `convert(dump, page, out=OUT) -> dict` (L209) — textured OBJ meshes per material (static store, each product variant, a hull per variant), PNG textures, `store.json` and `plan.json`.
- `dedupe(store, out) -> int` (L356) — one file per content: points `store` at it and deletes the copies; hulls and visual parts stay apart.
- const `GRASP_GAP_M` (L389) — the free gap kept around a graspable product, m.
- const `SPAWN_XY` (L392) — the robot's start and the map frame's origin, in the page's store frame.
- const `TABLE_TOP_Z` (L395) — the packing table's top, m.
- const `TOTE_XY` (L396) — the tote on it, store frame.
- const `STANDOFF_M` (L398) — how far off a front face the robot stands to work it, m.
- `build_layout(assets, robot_yaml=ROBOT_YAML, swaps=None) -> dict` (L432) — the `layout.json` document: each page placement's aisle, side, bay, board and depth row; products the gripper cannot take (grip width vs the page's jaw, mass vs the manifest's payload) fixed; graspable ones thinned to `GRASP_GAP_M`, front row free; `swaps` (default `swaps.json`) applied.
- `layout_json(layout) -> str` (L522) — that document as the file's text.
- `zones_and_goals(layout, plan, tote) -> tuple[list[dict], list[dict]]` (L535) — a map-frame `PlaceZone` around each graspable product group and on the tote; nav goals at the dock, each bay face and the packing table.
- `deploy_yaml(layout, plan) -> str` (L641) — the deploy scene's text.
- `main(argv=None) -> int` (L664) — CLI entry.

### `tools/real_grocery_shop_swaps.py`
_Moves the Real Grocery Shop's unreachable product types (the page's top-board snacks) onto reachable boards: writes `swaps.json`, which `build_layout` applies. Reach is inverse kinematics in the composed MuJoCo scene (lift plus one arm, collision-free approach from the aisle, base at the bay's nav goal or up to 8 cm closer and 20 cm along). Swaps take groups from types reachable in more than one group, keeping the 10 cm gap, balancing products per type. It works on a copy of the store, so a stopped run changes nothing._

- const `ROOT: Path` (L49) — the repo.
- const `PITCHES_DEG` (L65) — the gripper tilts tried.
- const `SHIFTS_M` (L67) — base offsets tried toward the shelf.
- const `LATERALS_M` (L68) — base offsets tried along the shelf.
- const `APPROACH_M` (L70) — how far short of the product the arm must also be free.
- `reach(it) -> dict | None` (L179) — how one arm picks a front-row product (arm, tilt, lift, base offset), or None.
- `choose(layout, reachable, ok, products) -> dict[str, str]` (L263) — the greedy, balanced choice of group to new variant.
- `main() -> None` (L310) — CLI entry: `--workers`, `--out`.

### `tools/derive_scene_inputs.py`

Derive a deploy scene's safety inputs from the simulator instead of by hand (#349): the declared static geometry and the grasp declaration's `search_box` / `workspace_box`. Backend-neutral (Isaac sidecar or MuJoCo); explicit scene values win unless `--replace`, and both are printed for comparison.

- `to_declared(box) -> dict` (L40) — A backend `kind: box` collider as a `StaticBox` entry (`quat_xyzw`, base frame).
- `mesh_bounds(vertices) -> tuple[list[float], list[float]]` (L68) — Centre and half-extents of a vertex set's axis-aligned bound.
- `nearest_distance_m(entry) -> float` (L80) — Lower bound on an entry's distance from the base-frame origin.
- `aabb(box) -> Bbox` (L92) — Base-frame axis-aligned bound `(x0, y0, z0, x1, y1, z1)` of an oriented `{center_m, rotation, half_extents_m}` box.
- `source_fixture(obj, colliders, tol_m=0.02, gap_m=0.25) -> tuple[Bbox, str] | None` (L114) — The static collider group the object rests on (highest box under the object's centre, then every collider sharing its parent path and connected to it within `gap_m` — RoboCasa's parked unused panels 10 m up are not) and its bound: a tote's floor + walls + rims, a counter body's geoms. Members wholly below the support's top (more than `tol_m`: a table's legs) are dropped; the colliders may include dynamic fixtures (Arena's maple table), which only ground a workspace the live map still has to confirm.
- `destination_hull(placements, obj_name, anchor, cap_m) -> tuple[Bbox | None, list[str], list[str]]` (L182) — The hull of `obj_name`'s candidate destinations (one placement each: `target` + `adjacent`) that reach into the pick's `anchor` ± `cap_m` window, and the names kept / dropped; a candidate wholly outside (a mobile base drives between pick and place) is dropped. `main` grounds the workspace from the source fixture and this hull, and falls back to the pick side alone (logged) when the two together exceed the workspace caps.
- `write_static(reply, out, max_distance) -> int` (L283) — The backend's colliders as a `StaticGeometry` YAML (meshes as `.npz` beside it); a `dynamic: true` fixture is never written.
- `main(argv=None) -> int` (L344) — Boots the scene (`build_sim_env_from_yaml`), resets at its seed, exports static colliders (Isaac `static_collider_boxes`; MuJoCo `mujoco_geometry.static_collider_boxes` with the robot's bodies excluded; none for a mobile base, whose base-frame fixtures hold only at the reset pose), `set_task(prompt)` + `scene_ground_truth`, grounds `search_box` with `ground_grasp_target` (sim objects as `DetectedObject`s) and `workspace_box` with `ground_workspace` (source fixture + destination region and its graded-adjacent regions), and writes the derived scene (`--out`, static geometry beside it).

### `tools/generate_tight_geometry.py`

_Derives a robot manifest's `tight_geometry` blocks from its real collision meshes, for the safety kernel's staged 26-DOP → convex-hull narrow phase. Both stages are proven to contain the mesh by construction, and mesh placement follows the GEOM transform only. Standalone operator/CI tool needing `mujoco` + `scipy` + `robosuite`; see [`collision-hull-narrow-phase.md`](../reference/collision-hull-narrow-phase.md)._

_Two modes: `emit --robot <path>` prints the YAML fragment to paste into the manifest, annotated per link with vertex counts and margins; `check --robot <path>` re-derives from the mesh and verifies every declared block still contains it, exiting 3 on any failure._

- `REPO_ROOT: Path` (L46) — Repo root, derived from this file's location.
- `PANDA_GEOM_OF_LINK: dict[str, str]` (L86) — Panda manifest link name → MJCF collision geom name (`panda_link{i}` → `link{i}_collision`).
- `link_mesh_in_box_frame(xml_path, geom_name, origin_xyz_rpy) -> np.ndarray` (L134) — Collision-mesh vertices of `geom_name`, expressed in the manifest box's frame. Raises when the geom is missing, isn't a mesh, or when `mesh_pos != geom_pos`.
- `link_mesh_faces(xml_path, geom_name) -> Points` (L170) — Triangle face indices of `geom_name`'s collision mesh, paired with `link_mesh_in_box_frame`'s vertices for the overhang check.
- `ROBOT_MESH_SOURCES: dict[str, tuple[str, dict[str, str]]]` (L104) — Robot name → its MJCF asset path and manifest-link → MJCF-geom name map. A new robot must be registered here before either mode will run for it.
- `CHECK_MAX_SAMPLES = 48_000` (L84) — `check`'s overhang re-sample budget, 4x the generator's, so a 320-vertex hull (panda_hand) is re-measured on a finer grid than it was fitted on instead of the same 4-division grid the shared cap forces on both (CodeRabbit 4945161366).
- `PANDA_GRIPPER_SOURCES: dict[str, tuple[tuple[str, ...], str]]` (L98) — panda gripper link (`panda_hand`, `panda_finger_pair`, `panda_finger_follower`) → (its robosuite panda_gripper.xml bodies, its URDF link) (#861, #864). `emit` prints these links' whole entries (box + 26-DOP + hull via `urdf_lowering.fit_link_with_tight_geometry`); `check` holds their hulls to the union mesh.
- `gripper_mesh_in_link_frame(robot, link, manifest_dir) -> trimesh.Trimesh` (L188) — One panda gripper link in its manifest link frame: the MJCF bodies (collision and visual), placed by panda_gripper.xml's FK from its root (mounted through the gripper joint's origin, the MJCF left finger's frame), unioned with the URDF link placed by the URDF's own FK from `panda_link7` (URDF finger 6.5 mm, hand 0.5 mm further out), so the fit holds both twins' parts.
- `declared_gripper_links(robot) -> list[str]` (L269) — The `PANDA_GRIPPER_SOURCES` links the manifest declares (a joint, mimic or fixed-attachment child); `emit` fits only these, so a pre-#861 panda manifest without the follower row still emits. `gripper_mesh_in_link_frame` refuses a URDF link with no collision or visual geometry.
- `main(argv=None) -> int` (L440) — CLI entry; `emit --robot <path>` / `check --robot <path>` subcommands.
- Re-exported from `openral_safety.tight_geometry` (moved there so the collision lowering can refine links; see `06-reasoning-wam-safety-observability.md`): `derive_tight_geometry`, `hull_overhang_m`, `refine_dop_to_budget`, `_dop_axes`, and `_round_up_m` / `_HULL_OVERHANG_SAFETY_MARGIN` under their old names. The tool inserts `packages/openral_safety` on `sys.path` for a standalone run.

### `tools/schema_export.py`
_Generates JSON Schema files for every public `openral_core` model._

- `_enum_schema(cls) -> dict[str, Any]` — Minimal JSON Schema for a `str` Enum. (L257)
- `export_schemas(out_dir=_OUT_DIR) -> dict[str, Any]` — Export JSON Schema for every public model. (L269)
- `check_drift(out_dir=_OUT_DIR) -> bool` — On-disk schemas == regenerated. (L321)

### `tools/check_repo_state_map.py`
_Pre-commit drift guard checking the mechanically verifiable half of `docs/architecture/repo-state-map.html`: that every card field is a well-formed string literal, its `pkg:` pointers name something real, its asserted counts haven't rotted, and every `/openral/...` name and repo file path in its prose exists. The rest of the prose stays a human judgement call._

- `REPO_ROOT` (L45) — Repo root, derived from this file's location.
- `MAP_PATH = REPO_ROOT / "docs" / "architecture" / "repo-state-map.html"` (L46) — The map file this script checks.
- module const `COUNT_TOLERANCE: float` (L71) — Counts are held to within 10%, not to the digit — an exact check would go red on every added test file and get disabled.
- `iter_cards(html: str) -> list[tuple[str, str]]` — Pair each `pkg:` value with the `desc:` that follows it in the same card. (L105)
- `_resolves(head: str, token: str) -> bool` — Whether a `pkg:` token names a real path under any of the three spellings the map uses: repo-root-relative, relative to the card's leading package under the workspace src layout, or a bare module name. (L114)
- `check_paths(cards) -> list[str]` — Report `pkg:` tokens that name nothing on disk. (L135)
- `check_counts(cards) -> list[str]` — Report `desc` counts that have drifted past `COUNT_TOLERANCE`. (L154)
- `check_literals(html) -> list[str]` — Report data lines whose string literals are not well-formed JS strings, each line shape checked whole: card `title`/`pkg`/`status`/`desc` scalars (matched on the field name, so a field missing its opening quote is reported, not skipped), card `inputs`/`outputs`/`schemas` arrays, and the one-line SCHEMAS rows; an unescaped `"` there blanks the whole page while the path/count regexes still parse the prefix. (L173)
- `check_topics(html) -> list[str]` — Report `/openral/...` topic, service and action names that no source file names (retired names kept as history are listed in the tool). (L208)
- `check_prose_paths(html) -> list[str]` — Report repo-root file paths anywhere on the map that are not on disk. (L223)
- `main(argv: list[str] | None = None) -> int` (L233) — CLI entry; `--quiet`; runs every check, prints drift and returns 1, else 0.

### `tools/check_no_pro_imports.py`
_Lint guard for the Apache-2.0 / OpenRAL Pro boundary: fails when any tracked `.py` imports an `openral_pro*` module (`import`, `from … import`, or `import_module`/`__import__` with a literal). Names in strings and docs stay allowed; `openral_prompt_router` is not a hit. Run by `just lint`, pre-commit and `quality.yml`. Open code reaches Pro only through `openral_rskill.backend_registry`._

- `find_pro_imports(source: str, filename: str = "<string>") -> list[tuple[int, str]]` — `(line, module)` for every `openral_pro*` import in *source*, by AST. (L47)
- `main(argv: list[str] | None = None) -> int` — Scan the given files (default: every git-tracked `.py`), print each hit, return 1 on any. (L92)

### `tools/check_import_contract.py`
_Refuses a new dependency between OpenRAL packages: `ALLOWED` freezes today's `python/*` and `packages/*` -> `openral_*` edges, lazy and `TYPE_CHECKING` imports included, test code excluded. A new edge fails until the decision is recorded and the edge added; an edge that disappeared must be deleted. Run by `just lint`; `--print` lists today's edges._

- const `ALLOWED: dict[str, frozenset[str]]` — source directory -> the `openral_*` modules it may import. (L29)
- `openral_imports(source: str, filename: str = "<string>") -> list[tuple[int, str]]` — `(line, top-level module)` of every `openral_*` import in *source*, by AST. (L158)
- `find_edges(repo: Path) -> dict[str, dict[str, str]]` — source directory -> imported module -> first `file:line`. (L183)
- `problems(edges) -> list[str]` — every difference from `ALLOWED`. (L202)
- `main(argv: list[str] | None = None) -> int` — check this repository; 1 on any difference. (L219)

### `tools/check_wheel_imports.py`
_Imports every module of every installed `openral-*` wheel, run by the interpreter of a venv that holds only the wheels: `<venv>/bin/python tools/check_wheel_imports.py [package ...]`. Fails on a repository file read at import or an undeclared dependency; modules that need an absent extra, vendor SDK or ROS 2 (`_OPTIONAL`) are counted, not refused; an installed one that lost a name fails. Also imports `lerobot.policies`, which our modules load only with a policy. Standard library only._

- `installed_packages() -> list[str]` — the `openral_*` packages of the installed distributions. (L69)
- `check(package: str) -> tuple[list[str], list[str], int]` — import *package* and its submodules: failures, skipped optional modules, modules tried. (L75)
- `main(argv: list[str] | None = None) -> int` — check the named packages, or all; also refuses a package that resolves to the checkout. (L106)

### `tools/check_release_diff.py`
_Gate for the release-please test short-circuit in `.github/actions/select-tests`: a `release-please--*` branch skips tests only when every changed release file (`pyproject.toml`s, `uv.lock`, `.release-please-manifest.json`; `CHANGELOG.md` free) parses equal at both revisions once OpenRAL's own versions and the `openral-*==` pins at the file's own `project.version` are blanked, so a smuggled dependency edit or an off-release pin selects tests normally._

- `normalize(path: str, text: str) -> Any` — Parse a release file and blank the fields a release bump may rewrite. (L36)
- `violations(base: str, head: str) -> list[str]` — Every way the `base...head` diff goes beyond a release bump. (L82)
- `main(argv: list[str] | None = None) -> int` — CLI `BASE HEAD`; print each violation, return 1 on any. (L108)

### `tools/check_wheel_install.sh`
_Builds every `python/*` wheel, installs `openral-cli` from them into a fresh venv without `uv.lock`, then runs `openral --version` and `openral doctor`, and imports both OTLP exporters, `lerobot.policies` and, with `tools/check_wheel_imports.py` in the tree, every module of the wheels. Catches an unbounded dependency that broke us and a runtime import only the `dev` group provides. Run by `.github/workflows/wheel-install.yml` (packaging PRs, daily, before a release publishes). `UV_TORCH_BACKEND=` (empty) skips the CPU torch index._

### `tools/audit_sim_configs.py`
_Real GPU rollout audit for every YAML under `scenes/`. Operator-driven, one episode per config; writes `outputs/audit_sim_configs.json` and prints a Markdown table (`just sim-audit`). Two modes: a full rollout, or `--check-compatibility` for a cheap in-process gate with no subprocess or GPU._

- `REPO_ROOT: Final[Path]` (L39) — Repo root, derived from this file's location.
- `SCENES_DIR: Final[Path] = REPO_ROOT / "scenes"` (L40) — Root of the scanned scene tree.
- `OUTPUT_DIR: Final[Path] = REPO_ROOT / "outputs"` (L41) — Where `audit_sim_configs.json` is written.
- `DEFAULT_TIMEOUT_S = 600` (L42) — Default `--timeout`, 10 min/config — covers cold weights download.
- `DEFAULT_DEPLOY_ALIVE_GRACE_S = 90` (L43) — Default `--deploy-alive-grace`: how long a deploy-mode graph is left running before SIGINT.
- `DEFAULT_DEPLOY_SHUTDOWN_GRACE_S = 30` (L44) — Default `--deploy-shutdown-grace`: how long to wait after SIGINT before escalating to SIGKILL.
- `RunMode = Literal["sim", "benchmark", "deploy"]` (L46) — Tier selector on each `ConfigSpec` row; drives `_run_one` vs `_run_one_deploy` dispatch.
- `@dataclass(frozen=True) class ConfigSpec(config, rskill, uv_group, run_mode)` (L50) — One row in the audit catalogue; `rskill` is empty for deploy rows since the reasoner picks at runtime. Only holds pairs that actually exist in the tree.
- `CATALOGUE: tuple[ConfigSpec, ...]` (L78) — Explicit (YAML → rSkill → uv group → run_mode) mapping for every config currently in the tree: 13 sim + 7 benchmark + 4 deploy = 24 rows.
- `@dataclass class AuditRow(config, rskill, status, exit_code, wall_s, peak_vram_mib, tail)` (L168) — One result. `status` ∈ {`pass`, `pass-compat`, `fail-oom`, `fail-asset`, `fail-sidecar`, `fail-timeout`, `fail-other`, `fail-compat`, `skipped-opt-dep`, `skipped-host-setup`}.
- `_classify(returncode: int, tail: str) -> str` (L219) — Maps a subprocess result to a status by matching stderr against known OOM/asset/sidecar/opt-dep/host-setup patterns; a known MuJoCo/GL exit code is treated as pass when no error pattern appears.
- `class _VramSampler` (L258) — Background `nvidia-smi --query-gpu=memory.used` poller, 200 ms cadence; `peak_mib` reported on `.stop()`. No-op without `nvidia-smi` on `$PATH`.
- `_check_compat(spec: ConfigSpec) -> AuditRow` (L303) — `--check-compatibility` gate: load scene via `openral_core.load_scene_strict`, validate rSkill manifest (sim/benchmark) or assert the robot manifest resolves via `openral_sim.policies.robots.resolve_robot_manifest` and loads (deploy). No subprocess, no GPU. Returns `pass-compat` / `fail-compat`.
- `_build_run_cmd(spec: ConfigSpec) -> list[str]` (L386) — Build the `uv run … openral <sim|benchmark> …` argv for sim/benchmark rows. Refactored out of `_run_one` so the deploy path can stay focused on lifecycle teardown.
- `_run_one_deploy(spec, *, alive_grace_s, shutdown_grace_s, timeout_s) -> AuditRow` (L435) — Tier-2 deploy launch via `openral deploy sim`: runs in its own process group, waits `alive_grace_s`, sends SIGINT to the group, waits `shutdown_grace_s`, then escalates to SIGKILL. Passes when the startup banner appears and the exit reflects a clean or SIGINT/SIGTERM shutdown.
- `_classify_or_fallback(returncode, tail, spec, wall_s, peak_vram) -> AuditRow` (L606) — Deploy-mode wrapper around `_classify` that defaults to `fail-other` when no pattern matches (sim path defaults to `pass`).
- `_run_one(spec: ConfigSpec, timeout_s: int) -> AuditRow` (L645) — Tier-3 sim/benchmark rollout via `_build_run_cmd(spec)` with `MUJOCO_GL=egl` and `OPENRAL_SIM_SEQUENTIAL_INIT=1`.
- `main(argv) -> int` (L783) — CLI entry; flags `--timeout` / `--deploy-alive-grace` / `--deploy-shutdown-grace` / `--check-compatibility` / `--report`. Returns 0 on all-pass, 1 if any config failed, 2 on filter mismatch.

### `tools/validation_matrix.py`
_The four-scene collision-stack validation matrix as one versioned command, emitting both `NOTES.md` and a machine-readable `verdicts.json` per round. Backs `just validation-matrix` / `-verdicts` / `-diff`. See [`docs/contributing/validation-matrix.md`](../contributing/validation-matrix.md) and the ledger it feeds, [`docs/reference/collision-validation-evidence.md`](../reference/collision-validation-evidence.md)._

- `REPO_ROOT: Final[Path]` (L61) — `Path(__file__).resolve().parents[1]`.
- `OUTPUT_ROOT: Final[Path]` (L62) — `REPO_ROOT/"outputs"/"validation-matrix"`.
- `DEFAULT_RSKILL_ID: Final[str]` (L120) — `"OpenRAL/rskill-xr1-panda_mobile-robocasa365"`.
- `LAUNCH_FAILED_MARKER: Final[str] = "launch_failed.txt"` (L1130) — Suffix of the runner's own launch-failure marker file, the first thing `detect_launch_failure` checks for.
- `DISPATCH_READY_TIMEOUT_S: Final[float] = 180.0` (L2227) — Timeout bound for the goal re-dispatch loop when the graph answers but is not assembled yet (paired with `DISPATCH_RETRY_INTERVAL_S`).
- `@dataclass(frozen=True) class SceneSpec(key, config, prompt, deadline_s)` — One matrix row; `config` is the tracked DeployScene YAML, and the round launches a resolved copy carrying the seed and CLI-less pins. (L80)
- `MATRIX: tuple[SceneSpec, ...]` — The four scenes: `baguette`, `sink_cup`, `fridge`, `utensil`. (L97)
- `SYNC_GROUPS = ("robocasa", "sidecar-wire")` — Both, always: `--group robocasa` alone strips `pyzmq` and breaks the XR-1 adapter. (L124)
- `STACK_ARGV: tuple[str, ...]` — The flag-pinnable stack: SLAM/Nav2/octomap/kernel-check on, detector + scene VLM off, headless. (L129)
- `SCENE_RUNTIME_PIN: tuple[tuple[str, bool], ...]` — `enable_reasoner=False`: the one pinned knob with no CLI flag, spliced into the resolved scene copy since `deploy sim` defaults it to `True`. (L170)
- `LEGACY_SCENE_DIRS: tuple[tuple[str, tuple[str, ...]], ...]` — Scene key → the directory names pre-harness rounds used, so `import-round` needs no hand-mapping. (L211)
- `quantization_budget_m(grid_resolution_m: float) -> float` — Half the voxel's body diagonal; the largest kernel-vs-ground-truth discrepancy a correct grid can produce. (L222)
- `collision_scale_env() -> dict[str, float]` — The graded-velocity band the round runs with, read from the `OPENRAL_COLLISION_SCALE_*` env vars `deploy_e2e.launch.py` consumes; recorded because an argv-based override check cannot see it. (L1802)
- `parse_kernel_collision(lines) -> ValidationStopEvidence | None` — Transcribe the first `safety.collision` line verbatim. (L247)
- `parse_json_log_line(lines, event) -> dict[str, Any] | None` — Payload of the first `<event> {...}` line (`sim.task_success_final`, `sim.estop_ground_truth_snapshot`, `sim.estop_initial_configuration`). (L309)
- `read_monitor(path) -> list[dict[str, Any]]` — Load a monitor JSONL, skipping non-object lines. (L343)
- `grid_resolution_from_monitor(records) -> float | None` — Cell size from the first `world_voxels` record; the budget is read from the run, never assumed. (L367)
- `monitor_subscription_records(records) -> int` — Record count excluding the monitor's own start/stop markers, i.e. what it actually received. `0` means the monitor's DDS participant missed the run — a harness fault, not evidence the run stopped early. (L390)
- `build_witness_timeline(records, deploy_lines) -> ValidationWitnessTimeline` — Producer side from the monitor, consumer side from the kernel's own `safety.support_witness_*` / `safety.place_region_*` lines. (L412)
- `probe_is_collidability_filtered(snapshot) -> bool` — Whether every non-empty coverage block in the snapshot excludes non-collidable side geoms, i.e. the HAL filtered both sides of each probe to solid geoms. `False` for any snapshot recorded before that filter existed. (L514)
- `hal_admissible_gap_m(snapshot, stop, grid_resolution_m=None) -> float | None` — The HAL's own kernel-vs-probe budget for a stop, dispatched by stop class. `None` for a snapshot predating the budget; an over-large budget silently excuses a stop rather than failing loudly, which is the direction that hides a real defect. (L582)
- `_payload_world_gap_m(budget, grid_resolution_m) -> float | None` — The payload-vs-world-voxel half of `hal_admissible_gap_m`: model overhang plus the voxel half-diagonal, re-derived when the snapshot's voxel term is zero. Returns `None` (unadjudicated) rather than a number that convicts when it can't be computed.
- `_arm_world_gap_m(budget, grid_resolution_m) -> float | None` — The arm-link-vs-world-voxel half: corner slop of the worst link plus the voxel half-diagonal, re-derived when the snapshot's is zero so an omission can't understate the budget. Falls back to the published composition when a term is absent.
- `_link_link_gap_m(budget, stop) -> float | None` — The link-vs-link half, extracted alongside it so the dispatcher above reads as one line per stop class.
- `probe_is_distance_certified(snapshot) -> bool` (L543) — Whether every non-empty coverage block reports zero uncertified pairs, i.e. distances were measured with the kernel's own convex-distance code rather than MuJoCo's, which can be wrong by tens of millimetres on some pairs. `False` for any round predating this certification check.
- `adjudicate_ground_truth(snapshot, stop, grid_resolution_m, *, monitor_records=None) -> ValidationGroundTruthAdjudication | None` — Distance-probe adjudication ladder: a pair at ≤0 m is `real-contact` only when collidability-filtered; a gap beyond budget is `false-positive` only when the budget is trusted. Every verdict is withdrawn to `unadjudicated` unless the probe is distance-certified. (L792)
- `detect_launch_failure(run_dir, stem, deploy_lines) -> str` — Why a scene is not a run at all: a launch-failure marker, a `ros2 launch` exception, a CLI usage-error banner, no log, a Nav2 bond teardown, or a graph that never came up. Empty when the scene ran; this is what `artifacts_complete` checks. (L1277)
- `_nav2_bond_teardown(deploy_lines) -> str` — A Nav2 bond-heartbeat timeout tears the whole stack down silently, leaving the graph inert until its deadline — which the harness would otherwise score as a policy failure to grasp. Discriminated from a late teardown by how early the loss occurs.
- `_lacks_stage2_hull(link) -> bool` — Whether a link is known to carry no stage-2 hull. Only an explicit `False` counts — an older snapshot without the field must read as unknown, never as "no hull". Used by `_link_link_hull_gap_m`.
- `dispatch_not_ready_reason(goal_log) -> str` (L2231) — Why a dispatch reports the graph as not assembled yet (e.g. a disconnected TF tree or a camera that published nothing), so the goal can be retried instead of scored as a non-completion. Never matches a real E-stop, deadline or capability mismatch. `tests/unit/test_dispatch_readiness.py`.
- `DISPATCH_RETRY_INTERVAL_S: float` (L2228) — `12.0`; how often `dispatch_not_ready_reason` triggers a re-dispatch.
- `_NAV2_BOND_LOSS_EARLY_S: float` (L1170) — `120.0`; a bond-loss timestamp inside this window of the log's start is scored as `_nav2_bond_teardown`, not an ordinary non-completion.
- `_lifecycle_never_came_up(deploy_lines) -> str` — A lifecycle node never completed a transition, so the graph never came up and nothing after it is a policy outcome; bucketed alongside `_nav2_bond_teardown` since both represent absence rather than a real attempt.
- `parse_goal_log(lines) -> tuple[dict[str, Any] | None, str]` — The dispatcher's single JSON status line, or why it never wrote one (e.g. a traceback with no `status` field). (L1347)
- `classify_outcome(*, task_success_ever, stop, ground_truth, initial_configuration, grasped, artifacts_complete) -> str` — Buckets one scene's outcome; ordering is load-bearing — success wins outright, and an initial-configuration E-stop outranks the ground-truth adjudication. (L1388)
- `scene_verdict_from_artifacts(run_dir, *, scene, config_path, seed, prompt, rskill_id, stem) -> ValidationSceneVerdict` — Derive one scene's verdict from recorded artifacts only. (L1442)
- `diff_rounds(current, baseline) -> ValidationRoundDiff` — Field-by-field round comparison; carries both rounds' seed as well as SHA, since a comparison counts as reproducibility only when both match — the seed decides the scene's initial configuration. (L1613)
- `class GuardrailError(RuntimeError)` — A precondition is not met; raised, never warned. (L1672)
- `assert_worktree_clean() -> None` — Refuse a dirty worktree: its recorded SHA would be a lie. (L1685)
- `assert_sha(expected: str | None) -> str` — Return `HEAD`, refusing when it is not the requested checkout. (L1698)
- `assert_overlay_fresh(install_dir: Path) -> int` — Refuse an `install/` older than any tracked `.cpp/.hpp/.h/.msg/.idl` under `cpp/` or `packages/`. (L1719)
- `resolve_launcher() -> Path` — This checkout's `.venv/bin/openral`, by absolute path; the `~/.local/bin` wrapper execs the **parent** checkout. (L1761)
- `assert_sidecar_wire() -> None` — Refuse when `pyzmq` is absent. (L1785)
- `assert_no_safety_overrides(argv) -> None` — Refuse any argv token matching `_SAFETY_KNOB_PATTERNS` (normalised lowercase, `-`→`_`). (L1865)
- `scene_safety_surface(document) -> dict[str, object]` — The safety-relevant keys of a parsed DeployScene: `safety` / `hal` / ACM / place-declaration wholesale, `runtime.enable_octomap_kernel_check` and `runtime.grasp_allowance_enabled`, plus any leaf that reads as a margin, tolerance, limit, watchdog or E-stop. Stack composition is deliberately excluded. (L1921)
- `assert_scene_safety_unmoved(tracked, resolved) -> None` — The second control surface: refuse a materialised scene copy that adds, removes or changes any key of `scene_safety_surface` relative to the tracked scene. (L1951)
- `gpu_status() -> tuple[str | None, list[str]]` — GPU name + resident compute processes; the host is shared. (L1989)
- `pin_runtime_block(text, pins) -> str` — Splice `runtime:` pins into a scene YAML, changing nothing else (comments and safety commentary survive verbatim). (L2023)
- `materialise_scene(spec, seed, run_dir) -> tuple[str, Path]` — Write the round's resolved scene copy (seed + `SCENE_RUNTIME_PIN`), re-parse it to prove the pins landed, and check it against the tracked scene. The tracked file is never touched. (L2074)
- `wait_for_dds_transport_ready(deploy_log, proc, *, timeout_s, poll_s=0.05) -> str` — Block until the deploy log shows `dds_transport_ready:` (stale shared-memory clean done, `ros2 launch` not yet spawned), so the monitor joins the graph being launched. Returns `""` on timeout or a dead deploy. (L2159)
- `render_notes(verdicts) -> str` — The round's Markdown summary: names scenes whose monitor received nothing (a harness fault) separately from those that stopped before seeing a voxel grid (a fact about the run), plus any with an uncertified probe or a lower-bound-only budget. (L2475)
- `round_exit_code(verdicts) -> int` — `4` when any scene bucketed `harness-error`, else `0`: a round in which a scene never launched must not exit successfully. (L2604)
- `parse_launch_argv(lines) -> list[str]` — The resolved `argv: … launch …` the deploy CLI echoed: the only artifact stating the stack a run actually got; head-agnostic, so a venv-wrapped `ros2` still parses. (L2696)
- `stack_tokens(argv) -> list[str]` — The stack-defining `key:=value` tokens of that argv, per-scene tokens dropped. (L2739)
- `robot_facts_from_launch_argv(argv) -> dict[str, str]` — `repo_root` / `robot_id` / `robot_manifest_path`, from the argv's `robot_yaml:=` token. (L2758)
- `parse_log_start_time(lines) -> str | None` — UTC timestamp of the log's first ROS stamp; pre-harness rounds recorded no start time, their logs did. (L2787)
- `resolve_scene_dirs(round_dir, aliases) -> dict[str, str]` — Map each matrix scene onto the directory a round kept it in; `--scene-alias` wins over `LEGACY_SCENE_DIRS`. (L2811)
- `cmd_verdicts(round_dir, *, stem=None) -> int` (L2620) — `stem=None` reads the round's recorded `artifact_stem`.
- `cmd_diff(round_dir, baseline_dir, out_path) -> int` (L2671) — `diff` subcommand body: field-by-field round comparison via `diff_rounds`; `out_path=None` prints.
- `cmd_import(args) -> int` (L2841) — `import-round` subcommand body.
- `cmd_run(args) -> int` (L2930) — `run` subcommand body.
- `main(argv=None) -> int` — CLI entry; `run` / `verdicts` / `diff` / `import-round`. `3` on a guardrail refusal (nothing written), `4` when a scene bucketed `harness-error`. (L3010)
- `octomap_resolution_env() -> dict[str, float]` — The world-voxel resolution the round actually runs with, read from `OPENRAL_OCTOMAP_RESOLUTION_M`; a finer grid is less conservative than the shipped default. Returns `{}` (not a value) when the override is absent, so metadata never misdescribes the run. (L1833)

### `tools/_validation_matrix_monitor.py`
_Private helper of `validation_matrix.py`, spawned alongside each scene's ROS graph. Records the attachment stream, kernel failure evidence, the occupied-cell set hash, the place declaration plus producer-measured region, and periodic `.npz` snapshots. Needs ROS 2 sourced._

- `class Monitor` (L164) — Owns the ROS subscriptions + state for the attachment/failure/place/voxel recording described above; `__init__(node, sink, snap_dir)`.
- `main() -> int` (L434) — CLI: `sys.argv[1]`=output path, `[2]`=snapshot dir; creates the node, runs `Monitor`, spins until SIGINT/SIGTERM, writes `monitor_started`/`monitor_stopped` markers.

### `tools/deploy_sim_batch.py`
_Runs a batch of `deploy sim` episodes on one Isaac sidecar (`--mode persistent`: a fresh ROS graph per episode against a kept-alive sidecar the new HAL adopts and resets with the episode's seed; `--mode fresh`: the baseline, a sidecar per episode). Between episodes: domain quiet, no leftover graph process, sidecar answering; else the sidecar is ended and `batch.json` records a `restarts` entry. `compare A B` prints outcome, boot/total wall time and the max difference of the sidecar's initial ground truth per episode. `--record` bags each episode's `KERNEL_TOPICS` (plus each repeatable `--record-topic TOPIC_OR_REGEX`, e.g. cameras and tracker topics; refused without `--record` or when not a regex) into `<episode>/bag` and dumps the kernel's parameters into `<episode>/kernel_params.yaml`, the input of `kernel_replay_diff.py diff` (ADR-0121). `--end-on-grade` ends a goal through `/openral/rskill/complete` once the HAL's sim grader has held `complete` for `--grade-settle-s` (default 1.0) of sim time and records `ended_by` (`grade` / `goal`), so a run is scored at its first settled completion like `openral sim run`. Sim only; nothing here clears an e-stop._

- `KERNEL_TOPICS: tuple[str, ...]` (L83) — What `--record` bags: everything the safety kernel consumes (`/clock`, `/joint_states`, `/openral/candidate_action`, `/openral/world_voxels`, `/openral/world_state_fast`, `/openral/estop`) and its verdict topics.
- `record_command(out_dir: str, extra: Sequence[str] = ()) -> list[str]` (L96) — The `ros2 bag record --storage mcap` argv for exactly `KERNEL_TOPICS`; with `extra` (topic names or whole-name regexes) one anchored `--regex` over both, because Jazzy's rosbag2 stops discovery once as many topics are subscribed as were listed.
- `grade_events(text) -> list[tuple[str, float]]` (L118) — The `(grade, sim_time_s)` of each `sim.placement_grade {…}` line in a slice of `deploy.log` (not the `_final` line).
- `class GradeSettle(settle_s)` (L139) — When a goal may end on the sim grader: `complete` held for `settle_s` of sim time; a transient pass (r2 master_dr seed 2, 0.1 s on the rim) never counts.
- `GradeSettle.feed(grade, sim_time_s) -> None` (L162) — One grade change from `grade_events`.
- `GradeSettle.due(now_sim_s) -> bool` (L166) — Whether `complete` has held `settle_s` by sim time `now_sim_s`.
- `episode_scene(scene, *, seed, keep_alive, port) -> dict` (L61) — The scene dict one episode launches (seed, sidecar port, keep-alive).
- `sidecar_pids(port) -> list[int]` (L270) — Pids of this user's sidecars serving `port`.
- `sidecar_call(port, endpoint, timeout_ms=4000) -> dict | None` (L286) — One request to the sidecar; `None` when it does not answer.
- `graph_leaks(domain) -> list[str]` (L315) — Deploy-graph processes of this user still alive on the ROS domain.
- `domain_nodes(env) -> list[str]` (L331) — ROS node names on the domain (`ros2 node list --no-daemon`).
- `batch_env(environ) -> tuple[dict[str, str], str]` (L402) — The episodes' environment and ROS domain, the domain (default `"0"`) written into it so `graph_leaks`, which matches `ROS_DOMAIN_ID=<d>` in each child's environ, sees the children (#421 review). It also carries the deploy graph's Fast DDS profile (`apply_fastdds_large_data_profile`), so `--record`'s recorder and parameter dump see the graph as its own nodes do.
- `run_batch(args) -> int` (L424) — The episode loop; refuses (exit 2) a port a sidecar already serves before its cleanup scope, so the refusal never ends that foreign sidecar.
- `compare(a, b) -> int` (L578) — Side-by-side per-episode report of two batches; an episode with no `ground_truth.json` (it never booted) prints `n/a`.
- `main(argv=None) -> int` (L608) — `run` (default) or `compare A B`.
- `restore_sigint() -> bool` (L628) — Catches SIGINT again when the harness inherited it ignored (a background job of a non-interactive shell), so every child, the launch and `ros2 bag record`, gets its SIGINT back and `_stop_group` finalizes rather than SIGKILLs it.
- `parser() -> argparse.ArgumentParser` (L643) — The `run` command line (`--expect-preload` / `--no-expect-preload`, `--record`).
- `const READY_MARKERS = ('HAL activated at',)` (L57) — Log lines that mean the HAL is up.
- `const PRELOAD_MARKER = 'rskill_runner.preload_done'` (L58) — Added to the ready markers when the scene preloads a skill.
- `const REPO` (L56) — Repo root (the checkout the script runs from).

### `tools/_validation_matrix_dispatch.py`
_Private helper of `validation_matrix.py`. Sends one `ExecuteRskill` goal at the live graph (the matrix runs with the reasoner off) and prints one JSON line — the run's `goal.log`. Needs ROS 2 sourced._

- `main(argv=None) -> int` — `--deadline-s` / `--rskill-id` / `--prompt` / `--server-timeout-s`. (L69)
- `_overran(*, sim_elapsed_s, wall_elapsed_s, deadline_s) -> bool` (L32) — Issue #418 (r4po_on3/on4: a 0.17x sim, the helper quit on wall time with the goal still running and printed a bare `status: -1`): the wait ends past the goal's deadline on the graph clock (`/clock`) + `GRAPH_MARGIN_S` (30 s), on wall time + `WALL_MARGIN_S` (180 s) only when no `/clock` is published, and always past `WALL_CAP_S` (3600 s). On that timeout the helper cancels the goal and prints a typed `failure_reason` (`dispatch_timeout: …`).
- `_sim_elapsed(sim_now, sim0) -> float | None` (L51) — Graph-clock seconds since the first `/clock` sample seen while waiting, latched into `sim0` when it arrives (a clock that starts after the wait began no longer leaves the wall to decide; #421 review).
- `GRAPH_MARGIN_S = 30.0` (L25) — Graph-clock seconds past the deadline before the helper gives up.
- `WALL_MARGIN_S = 180.0` (L27) — Wall seconds past the deadline when no `/clock` is published.
- `WALL_CAP_S = 3600.0` (L29) — Wall seconds after which it gives up regardless.

### `tools/_ceiling_probe.py`
_One worker of the ceiling battery: one scene, one gate arm, N rounds. Bypasses `validation_matrix.py`'s refusal to disable the octomap check, while reusing its scene materialisation, readiness gate and dispatch tool. Answers: of the runs the kernel stops, how many would have succeeded anyway?_

- `DEADLINE_S: float = 420.0` (L56) — Deadline per scene run; the harness's own default, kept identical so a gate-off run is not given more time to succeed than a gate-on one.
- `_reap_domain(domain, sig) -> int` — Teardown sweep for orphan graph nodes `killpg` can't reach, since `ros2 launch` starts the octomap pair in its own session and each orphan holds a Fast-DDS shm lock that starves the next round on that domain. Scoped by `ROS_DOMAIN_ID`; SIGTERM first so segments are unlinked cleanly.
- `run_one(spec, gate, seed, run_dir, rskill) -> dict[str, object]` (L199) — Launch one scene end to end and return its record, including host load, delivered action chunks, and whether a Nav2 bond teardown occurred, so a starved run is legible from the record alone.
- `_chunks_from_goal_log(goal_log) -> int | None` — Action chunks the policy delivered inside the deadline — the single number showing whether a run got a fair trial; a starved or torn-down run delivers a small fraction of a healthy one's rate.
- `_bond_teardown(deploy_log) -> str` — Delegates to `validation_matrix._nav2_bond_teardown` so the probe and the harness agree on what a voided run looks like.
- `main(argv: list[str] | None = None) -> int` (L343) — CLI entry: `--scene/--gate/--rounds/--seed/--rskill/--out/--start-round`; drives `run_one` per round, appends to `records.json`, prints a running success tally.

### `tools/ceiling_battery.sh`
_Drives the eight `_ceiling_probe.py` workers (4 scenes × 2 gate arms), interleaved by scene so the two arms run under identical host conditions. `WORKERS` caps concurrency; needs `OPENRAL_SKIP_ORPHAN_REAP=1` so a worker's startup sweep can't kill a concurrent sibling's live graph — the domain-scoped `_reap_domain` in `_ceiling_probe.py` keeps the host clean between rounds instead._

### `tools/_nav2_mppi_loop_probe.py`
_Times the whole MPPI control loop against its 50 ms budget on a live `openral deploy sim` graph, dividing `controller_server`'s CPU time by the cycles it published, in sim time since the stack runs `use_sim_time`. Validates which footprint polygon the costmap adopted per run. Private evidence tool, not a shipped entry point; recorded in [`docs/reference/robocasa-carry-survey.md`](../reference/robocasa-carry-survey.md)._

- `BARE` (L53) — the manifest chassis footprint polygon.
- `GROWN` (L54) — the chassis footprint grown over the payload at the live 0.860 m forward reach.
- `CLK = os.sysconf("SC_CLK_TCK")` (L55) — clock ticks per second, for converting `/proc/<pid>/stat` fields to seconds.
- `controller_pid() -> int` (L58) — `pgrep` the live `nav2_controller/controller_server` PID; `SystemExit` if not running.
- `cpu_seconds(pid) -> float` (L71) — utime+stime from `/proc/<pid>/stat`, the clock-source-independent cost.
- `class Probe(Node)` (L77) — publishes the arm's polygon at 20 Hz, counts `/cmd_vel_nav`, and reads back `/local_costmap/published_footprint` for the validity check.
- `main() -> int` (L129) — `--grown`, `--seconds=N`; emits one JSON line carrying `cpu_ms_per_cycle`, `cycles`, `footprint_len_m` and `arm_valid`.

### `tools/_nav2_costmap_silhouette_probe.py`
_Sweeps a live graph's Nav2 costmaps for cells marked inside the robot's own silhouette or a carried payload's, which neither costmap should ever do now that Nav2 is base-only — the scan filter is the only thing preventing it. Private, like `_nav2_mppi_loop_probe.py`: attaches to an already-launched graph, evidence tooling rather than a shipped entry point._

- `LETHAL_OBSTACLE = 254` (L68) — `nav2_costmap_2d`'s LETHAL_OBSTACLE; deliberately not 253 (INSCRIBED_INFLATED_OBSTACLE) since the claim is that no cell inside the robot was **marked**, and 253 is what an inflation layer writes near a legitimate obstacle elsewhere.
- `payload_mask(objects, base_from, points_xy) -> tuple[Any, int, tuple[float, float] | None]` (L103) — Projects every attached object onto the costmap plane; returns `(union mask, objects fully placed, z span in base frame)`. Counts per object (not primitive) — an object counts as placed only when every one of its primitives projected.
- `class SilhouetteProbe(Node)` (L158) — Samples both costmaps and counts marked cells inside the robot silhouette.
- `main() -> int` (L351) — argparse (`--robot-yaml`, `--scene`, `--seconds`, `--settle`, `--drive`); spins the probe, optionally drives a `NavigateToPose`, emits a verdict dict with non-vacuity guards (`lethal_cells_anywhere`, `base_travel_m`, `payload_samples`, etc).

### `tools/isaac_sidecar.py`
_Isaac Sim scene sidecar, running Isaac Lab/Kit in its own py3.11 venv, auto-spawned by `openral_sim.backends.isaac_sim`. Launches Omniverse Kit headless, builds the scene named by `--layout`, and serves ZMQ REP + msgpack framing (`ping`/`reset`/`step`/`render`/`close`)._

- `class _StepTiming` (L63) — Opt-in (`OPENRAL_SIDECAR_TIMING=1`) per-step timing: mean ms by frame mode (physics, catch-up renders, observation assembly, depth frames, reply packing, send, whole handler, reply MB), printed as `[sidecar_timing]` every 100 steps of a mode. The scene supplies `last_step_timing` and `depth_frames_ms`.
- `_nbytes_tree(obj, prefix='') -> dict[str, float]` (L85) — MB of every ndarray in a reply by key path; the first fresh step logs the top ten.
- `_parse_args(argv: list[str]) -> argparse.Namespace` — Sidecar CLI, including `--environment-usd` (local path / URL / `isaac:<path>`) and `--spawn-pose X Y Z YAW`; both are rejected outside `--layout manifest`.
- `_serve(scene, *, host, port, sim_app, task, layout, environment, spawn, robot, objects) -> int` — `contacts` endpoint → `scene.contact_ground_truth()`; `set_gravity_compensation` endpoint → `scene.set_gravity_compensation(enabled)`; `set_task` endpoint → `scene.set_task(instruction)`; `set_object_position` endpoint → `scene.set_object_position(name, xyz)`. ZMQ REP loop; `ping` returns identity plus configured nominal `sim_dt_per_tick_s`; `reset` returns the callback-measured Isaac interval times configured physics substeps under the same field. `SimAttachedHAL.connect` resets first, then validates the observed cadence against the manifest control rate (issue #355).
- `--objects-json` — JSON list of scene objects (manifest layout only). `--site-dir` — an import dir prepended to `sys.path` (a binary install's wire deps). A root-owned install (`ISAAC_PATH/kit` not writable) gets `--portable-root ~/.cache/openral/isaac-sidecar/kit-data` so Kit's caches land in the user's home.
- `_zero_delay_experience(isaac_root) -> str | None` (L287) — `<ISAAC_PATH>/apps/isaacsim.exp.base.zero_delay.kit` (or beside a pip `isaacsim` package) when it exists, else `None` (Kit's default); the choice is printed at boot.
- `main(argv: list[str]) -> int` (L317) — Checks required dep versions (before the ~50 s Kit boot), launches `SimulationApp` with Isaac's zero-delay Kit experience when the install ships it (`_zero_delay_experience`; a camera frame then trails the physics by ~2 renders instead of ~4, halving a fresh-frame step: 89 -> 47 ms in the deploy PickOrange scene) (headless: Kit's unused editor viewport stops updating, ~20 % of a step), then builds the manifest scene and serves the ZMQ loop; a boot exception is printed before Kit's fast shutdown (which would otherwise swallow it).

### `tools/scene_glb.py`
_A plain GLB writer and Gprim tessellation for the console's Sim scene layer (platform#133): numpy + `struct`, POSITION and indices only, positions left in the caller's (ROS, Z-up) frame._

- `fan_triangles(counts, indices, holes=()) -> NDArray[np.uint32]` (L44) — USD `faceVertexCounts` / `faceVertexIndices` fan-triangulated into `(n, 3)`, the `holeIndices` faces left out (a fan is exact for convex faces).
- `TEXTURE_MAX_PX = 512` (L41) — The longest side an embedded texture keeps (512 px adds ~0.4 MB to the shelf aisle).
- `gprim_mesh(kind, *, size=2.0, radius=1.0, height=2.0, axis="Z", width=2.0, length=2.0, radius_top=None, radius_bottom=None) -> tuple[NDArray, NDArray] | None` (L94) — local-frame triangles of a `Cube`, `Sphere`, `Cylinder` / `Cylinder_1`, `Cone`, `Capsule` / `Capsule_1` or `Plane` (USD defaults; the `_1` end radii default to `radius`; a capsule is its tube plus a sphere at each end); `None` for any other type.
- `write_glb(primitives) -> bytes` (L166) — one GLB, one mesh, a primitive per `(rgba, positions, triangles)` with a double-sided PBR material (`baseColorFactor` = rgba, metallic 0, roughness 1); empty primitives dropped.
- `diffuse_attrs(material, *, create=False) -> list[Usd.Attribute]` (L279) — The writable inputs holding a Material's constant diffuse colour: each shader's `diffuseColor` / `diffuse_color_constant` first, a connected one resolved to its source (`GetValueProducingAttributes`; a computed output such as a texture's `rgb` is dropped), then the Material's `diffuseColor` interface input; `create` adds `diffuseColor` to a UsdPreviewSurface without one. Shared by `diffuse_color` (read) and `isaac_manifest_scene.recolor_robot_materials` (write).
- `GREY: tuple[float, float, float]` (L314) — `(0.7, 0.7, 0.7)`: the colour of a prim with none, and of one whose colour comes from an NVIDIA material.
- `diffuse_source(prim) -> tuple[tuple[float, float, float], Usd.Attribute | None]` (L317) — The base colour and the material attribute it came from: flattened `displayColor` (indexed primvars resolved) with `None`, else the first value among the bound material's `diffuse_attrs` with that attribute, else `GREY`. `static_scene_glb` checks that attribute's property stack and draws a colour authored under the NVIDIA root grey.
- `diffuse_color(prim) -> tuple[float, float, float]` (L338) — `diffuse_source` without the attribute.
- `static_scene_glb(stage, frame_from_world, skip, nvidia_root="", limit_bytes=None) -> dict[str, Any]` (L548) — The static part of `/World` as one GLB: drops `skip` subtrees, anything under an enabled non-kinematic rigid body, invisible subtrees and guide/proxy prims (a child may author its own purpose); meshes fan-triangulated, Gprims (incl. `Plane`, `Cylinder_1`, `Capsule_1`) tessellated, unsupported types counted in `log`. Refuses (`note`) when an exported prim takes an opinion from a layer at or under `nvidia_root` (path boundary), when the geometry passes `limit_bytes` (stopping early), and when nothing static is left. `{"glb", "triangles", "log"}` or `{"note", "log"}`.
- `mujoco_static_scene_glb(model, data, frame_from_world, limit_bytes=None) -> dict[str, Any]` (L799) — The static part of a live MuJoCo scene (geoms on bodies welded to the world, at `data`'s pose) as one GLB in `frame_from_world`'s frame; leaves out the robot (top-level bodies with an actuated joint in their subtree), mocap subtrees, transparent geoms, height fields and SDFs. Colour is the material (else geom) `rgba` times its texture's mean colour, quantised to 1/16. Returns `{"glb", "triangles", "log"}` or `{"note", "log"}`; `limit_bytes` as in `static_scene_glb`.

### `tools/_isaac_scene_base.py`
_Shared base for the Isaac Sim sidecar scenes (py3.11 venv only), owning the obs/step lifecycle, RGBA→HWC frame grabbing, the warmup + physics-substep loop, and eval-layer observation assembly, so a new layout only overrides a few template methods._

- `physics_dt_for(control_freq_hz: float) -> float` (L126) — The physics dt the manifest scene builds its World at: the smallest integer multiple of the control rate at or above 60 Hz (`_MIN_PHYSICS_HZ`, Isaac's default and the rate the finger contacts were validated at) — 30 Hz keeps 60 Hz, 50 Hz runs at 100 Hz, 25 Hz at 75 Hz — so every rate gets a whole number of physics steps per tick instead of a boot refusal.
- `OVERVIEW_ENV: str` (L75) — `OPENRAL_ISAAC_OVERVIEW`: an overview camera over the whole world frame, off when unset; not a robot sensor, nothing in the graph sees it.
- `add_overview_camera() -> None` (L80) — Stand up the `$OPENRAL_ISAAC_OVERVIEW` camera (before the world resets), if set.
- `finish_overview_camera() -> None` (L94) — Once the world has reset, point the overview camera straight down.
- `IsaacSceneBase.robot(name: str) -> IsaacSceneBase` (L221) — The robot `name` of this scene's world; `KeyError` naming the robots it has.
- `IsaacSceneBase.step_many(...)` (L270) — One control period of the shared world for `{robot: (action, frames)}`: every robot's action applied, one physics step, each robot's observation.
- module const `FRAME_MODES` (L64) — `IsaacSceneBase.step(frames=...)` modes: `"render"` (default, the last substep rendered), `"fresh"` (then `_catch_up_frames`: up to `_MAX_CATCHUP_RENDERS` `world.render()` calls until every timed camera's frame shows the current sim time, within half a physics step; warns once when exhausted; also run at the end of `reset`) and `"none"` (physics only; `_observe(with_frames=False)` leaves out `FRAME_KEYS`). The step reply carries `renders` (renders spent).
- module const `FRAME_KEYS` (L66) — The observation keys read from rendered frames (`images`, `image_time_ns`, `depth_frames`; the HAL derives point clouds from the depth frames, none cross the wire), omitted on a `frames="none"` step; the client reuses its last ones.
- `IsaacSceneBase.refresh_frames() -> dict[str, Any]` (L469) — Render once more and `_catch_up_frames` at the current sim time (no physics step), returning the full observation; served by the sidecar's `refresh_frames` endpoint.
- `derive_physics_substeps(physics_dt_s: float, control_freq_hz: float) -> int` (L143) — Physics steps per control tick so one scene `step` is one control period of the robot (`1 / action_spec.control_freq_hz`): `round(1 / (physics_dt × control_freq))`, refusing (`ValueError`, both rates in the message) a ratio that is not an integer within 1 % (`_SUBSTEP_RATIO_TOL`) instead of rounding silently — 60 Hz physics under a 30 Hz robot gives 2, under a 25 Hz robot has no faithful count (issue #355).
- `class IsaacSceneBase` (L173) — Lifecycle + obs skeleton common to the Isaac Sim sidecar scenes; class attrs `warmup_steps` / `physics_substeps`. (`int | None`: `None` = derived by `resolve_time_base` at build, an int is a scene-class override that wins and is logged). Template methods `build`/`_on_reset`/`_after_world_reset`/`_after_warmup`/`_apply_action`/`_images`/`_state`/`_reward_terminated` are overridden per scene (`_after_warmup` runs after the warmup steps, for settling that needs live physics).
  - `IsaacSceneBase.build() -> None` (L511) — Template method (raises `NotImplementedError`): construct the stage (robot, props, cameras, controllers).
  - `IsaacSceneBase.hold_present_pose() -> None` (L554) — Hold the robot where it is: the sidecar `hold_present_pose` endpoint and a robot `_serve` drops from the lockstep (its last drive targets, a wheel-driven base's speeds above all, must not run on in the shared world). Default: nothing; `IsaacManifestScene` overrides it.
  - `IsaacSceneBase._after_world_reset() -> None` — Hook run right after `world.reset()`, before the warmup steps, for state the reset overwrites (e.g. a robot root placed away from its import pose).
  - `IsaacSceneBase.resolve_time_base(physics_dt_s: float, control_freq_hz: float) -> int` (L355) — Called by `build` once the world exists: records nominal physics dt, sets `physics_substeps` via `derive_physics_substeps` (or the class pin), registers the World post-physics callback that measures the interval advancing `current_time`, and prints one `time base:` line (physics Hz, control Hz, substeps, derived/override, `sim_dt_per_tick_s`). Configured cadence still determines substeps; reset reports the measured interval times those substeps. Returns the substep count.
  - `IsaacSceneBase._substeps() -> int` — The resolved substep count; `RuntimeError` if the scene is stepped before `resolve_time_base`.
  - **(property)** `IsaacSceneBase.sim_dt_per_tick_s -> float | None` (L435) — Sim seconds one `step` advances (`physics_dt × substeps`), `None` before `build`; reported in the sidecar `ping` so the deploy-sim HAL can refuse a tick that is not one control period.
  - `IsaacSceneBase.reset(seed: int | None = None) -> dict[str, Any]` (L238) — Per-episode reset: randomize, reset physics, warm up, observe.
  - `IsaacSceneBase._image_times() -> dict[str, int]` — Template method: `{obs key: sim time ns}` each camera's frame shows; default `{}`. `_observe` ships a non-empty result as `obs["image_time_ns"]` (issue #361).
  - `IsaacSceneBase._frame_time_ns(cam, name) -> int | None` — The sim time the camera's current frame shows: Isaac's `Camera.get_current_frame()["rendering_time"]` (the delivered frame's fabric reference time as simulation time, the frame `get_rgba()` reads) in ns; `None` before the first frame, and a camera without it is reported once. Isaac's RTX pipeline delivers frames 2–4 steps after the physics they show, not at a constant lag.
  - `IsaacSceneBase.render() -> NDArray[np.uint8] | None` (L466) — Last grabbed RGB frame, or `None`.
  - `IsaacSceneBase.sim_time_ns() -> int | None` (L445) — Elapsed sim time in ns for `/clock`; prefers Isaac's `SimulationContext.current_time`, else integrates step count × physics dt.
  - `IsaacSceneBase.step(action: NDArray[np.float32]) -> dict[str, Any]` (L263) — Apply one action, advance physics by `_substeps()` steps (renders only the final one, so camera observations stay at the control rate), return a StepResult dict (`observation`/`reward`/`terminated`/`truncated`/`info`/`sim_time_ns`).

### `tools/isaac_manifest_scene.py`
_Robot-agnostic, URDF-driven Isaac Sim scene (the sidecar's only scene): imports the manifest robot's URDF and wires joints/sensors/control from a JSON robot spec marshaled across the venv boundary; absolute joint targets in manifest order (NaN = hold), base twist last._

- `drive_gain_overrides(joint_drive_gains: dict[str, list[float]] | None) -> tuple[dict[str, float], dict[str, float]]` (L99) — The URDF importer's per-joint `(stiffness, damping)` regex-pattern dicts from the spec's `joint_drive_gains`: catch-all `_DRIVE_STIFFNESS` / `_DRIVE_DAMPING` first, the spec's patterns after it (later matches win).
- `overlapping_footprints(footprints: Mapping[str, NDArray[np.float64]]) -> list[list[str]]` (L751) — The pairs of robots whose world-frame base footprints (`(n, 2)` polygons) overlap.
- `IsaacManifestScene.build_all(scenes: Sequence[IsaacManifestScene]) -> None` (L2677) — Stand up one world holding the robot of every scene in `scenes` (openral-pro#99).
- `IsaacManifestScene.footprint_overlaps() -> list[list[str]]` (L5015) — Pairs of robots of this world whose base footprints overlap now (sim ground truth).
- `_SCAN_MAX_SELF_SKIPS = 8` (L215) — Self-occlusion handling for the lidar fan (mirrors `openral_sim.backends.robocasa._LASER_MAX_SELF_SKIPS`): caps how many self-layers one beam steps through before giving up and reading `range_max_m`.
- `_SCAN_SELF_SKIP_EPS_M = 1e-3` (L218) — Nudge (m) added past a self-hit before re-casting.
- `map_dof_to_manifest(values, *, dof_index, manifest_joints, grippers, base_values=None, base_joints=None, rates=False) -> NDArray[np.float32]` (L221) — Maps an Isaac articulation DOF vector to the full manifest joint order; a base joint reads `base_values`, an arm joint its `urdf_name` DOF, a gripper its leader finger mapped linearly from URDF closed/open onto the manifest's own range (so `/joint_states` stays inside the manifest limits); unresolved → `0.0`. `rates=True` maps velocities.
- `_rpy_quat(roll, pitch, yaw) -> NDArray[np.float64]` (L289) — `(w, x, y, z)` of the URDF `rpy` rotation `Rz·Ry·Rx`; orients each scene object from `IsaacSceneObject.roll`/`pitch`/`yaw`. Pure.
- `_quat_mul(a, b) -> NDArray[np.float64]` (L314) — Hamilton product of `(w, x, y, z)` quaternions; composes a `pose_noise` yaw onto an object's registered orientation. Pure.
- `_footprint(prim, obj) -> tuple[float, float, float, float]` (L697) — `(cx, cy, hx, hy)` of a scene object's untransformed USD bounds after its roll/pitch, in its yawed frame; the rectangle `sample_object_poses` keeps apart and inside `keep_inside_xy`.
- `_rect_corners(x, y, yaw, rect) -> NDArray[np.float64]` (L722) — World `(4, 2)` corners of a footprint at a planar pose. Pure.
- `_rects_overlap(a, b, margin) -> bool` (L734) — Separating-axis overlap test of two convex quads, `margin` counted as contact. Pure.
- `sample_object_poses(objects, footprints, rng, *, margin_m=0.002) -> list[tuple[float, float, float, str]]` (L770) — Per-reset `(x, y, yaw, status)` of each scene object: `pose_noise` objects draw truncated-normal offsets until their footprint clears every earlier object and stays inside `keep_inside_xy`; `status` is `declared` / `sampled` / `declared_fallback`. Deterministic per rng state; called from `IsaacManifestScene._on_reset`. Pure.
- `pose_matrix(position, quat_wxyz) -> NDArray[np.float64]` (L893) — 4x4 rigid transform from a position and a normalised `(w, x, y, z)` quaternion. Pure.
- `manifest_to_urdf_gripper(gripper, value) -> float` (L1056) — A gripper slot's jaw position (manifest `position_limits` units; a command was converted before the slot, #864) → its URDF leader joint target, linear between the slot (`command_closed`/`command_open`, the manifest ends) and URDF closed/open ends, clamped.
- `_FINGER_FRICTION = 1.0` (L203) — Coulomb friction of the robot's finger colliders (the URDF importer authors no physics material; Isaac i58/i59: a lifted prop slid out of a stalled, effort-capped jaw at PhysX's ~0.5 default).
- `@dataclass(frozen=True) class FingerFrictionResult` (L1096) — What `apply_finger_friction` did: `bound` prim paths, `missing_joints` (named finger joints with no USD joint/`body1`, so that finger keeps PhysX's default — an asymmetric grip), `displaced` descendant colliders whose own physics material the pad replaced, and `combine_max` (`False` when `PhysxSchema` is unavailable and PhysX averages). `build()` prints a WARNING for each non-clean field.
- `apply_finger_friction(stage, robot_prim, finger_joints, friction=_FINGER_FRICTION) -> FingerFrictionResult` (L1240) — Binds one high-friction physics material (static = dynamic = `friction`, no restitution, `max` friction combine when `PhysxSchema` exists) to the finger links the named gripper joints drive (the `grippers[].leader` + `followers[].dof` URDF joint names, via each USD joint's `body1`) and to every instanced root under them — found through the joints, not by name (the OpenArm's finger colliders are `ee_link1/2`; its `finger_*` prims are visuals), and an instance proxy cannot take a binding. Bound `strongerThanDescendants`, so the pad wins over any physics material already authored on a finger collider (the logged friction is the one PhysX uses). Returns a frozen `FingerFrictionResult(bound, missing_joints, displaced, combine_max)`: `missing_joints` are requested joints that resolved to no USD joint (partial match = asymmetric grip), `displaced` are descendants whose own physics binding the pad replaced, `combine_max` is `False` when `PhysxSchema` is unavailable (average combine). `build()` prints the combine mode and a WARNING line for no finger link, missing joints, average combine, or displaced materials. `ValueError` on a non-positive or non-finite coefficient. Called by `build()` right after the robot is referenced.
- `apply_color_lut(image, lut_rgb) -> NDArray[np.uint8]` (L2066) — Map an RGB frame through a per-channel 8-bit tone curve (`IsaacCameraImagePost.color_lut_rgb`, 3 × 256) with `cv2.LUT`; applied last in the sidecar's RGB post chain.
- `_curve_by_urdf(curve) -> tuple[list[float], list[float]]` (L1084) — A gripper calibration curve as `(manifest values, URDF values)` sorted by URDF value, for mapping finger positions back to manifest units (`np.interp`); `manifest_to_urdf_gripper` uses the curve, when the spec carries one, for the opposite direction.
- `couple_finger_targets(target, q, grippers, dof_index, margin, qd=None, stall_speed=0.2) -> NDArray[np.float32]` (L1163) — Limits each finger's closing target to `margin` past its partner's mirrored position (leader units; followers mirrored through `multiplier`/`offset`); with joint velocities `qd`, a partner still closing faster than `stall_speed` (rad/s) holds nothing back, so free fingers close at drive speed and only a stalled partner holds the other; opening is never limited; returns a copy. Applied per step in `_apply_action` when the spec sets `gripper_finger_coupling_rad` — emulates a jaw whose fingers share one motor (PhysX's native mimic joint fought the joint limits on OpenArm's mirrored jaw).
- `mimic_follower_targets(target, q, grippers, dof_index) -> NDArray[np.float32]` (L1334) — Each gripper follower's target re-aimed at its URDF `<mimic>` of the *measured* leader (`multiplier · q_leader + offset`), applied before every substep when the spec sets `gripper_followers_track: measured`; the stripped mimics otherwise left the Robotiq followers chasing the commanded leader (up to 36° off, 35.6 mm at a fingertip). Pure.
- `follower_velocity_caps(grippers, caps) -> dict[str, float]` (L1365) — Per-follower joint velocity cap raised to `|multiplier|` × its leader's (raise-only), so a follower can keep up with its leader; the URDF's 0.5 rad/s follower limit was the main free-air lag. Pure.
- `matrix_quat_wxyz(m) -> NDArray` (L912) — The `(w, x, y, z)` unit quaternion of a 4x4 pose's rotation (Shepperd's method); poses a carried object on its attachment.
- `attachment_local_pose(parent_from_world, world_from_link, link_from_prim) -> NDArray` (L961) — The local transform that holds a link attachment at its offset from its link.
- `attachment_pose_offset_m(link_from_prim, local_bounds, collision_center) -> float | None` (L989) — Distance in the link frame between the centre of a link attachment's own-frame bounds (moved by `link_from_prim`) and `collision_center`, its declared all-box `collision`'s AABB centre (`openral_core.collision_boxes_aabb`, sent by `_environment_spec`); `None` without a centre or with empty bounds (USD's empty `GfRange3d` is inverted, ±FLT_MAX). Pure.
- `attachment_pose_refused(offset_m) -> bool` (L1022) — Whether `_add_link_attachments` refuses that offset: over `_ATTACHMENT_POSE_TOLERANCE_M`, or NaN (#834: a spawn moved 0.423 m without its tote, and PhysX threw the robot out of the scene). Pure.
- `class LinkAttachment` (L1035) — One `link_attachments` prim and what keeps it on its link: prim, link, xform op, `parent_from_world`, `link_from_prim`, `root_from_link`, the last pose set.
- `prim_own_bounds(prim) -> tuple[NDArray, NDArray]` (isaac_manifest_scene.py L938) — `(min, max)` of a prim's geometry in its own frame (`ComputeUntransformedBound`), the frame `_capture_carried` tests a carried object in; `ComputeLocalBound` is in the parent's frame and left every carton outside its tote.
- `gravity_feed_forward_dofs(scales, dof_names) -> list[tuple[int, float]]` (isaac_manifest_scene.py L122) — `(DOF index, k)` for each DOF a `gravity_compensation` pattern fullmatches, later patterns winning (as `joint_drive_gains`); a pattern matching no DOF raises `RuntimeError` naming the URDF joints.
- `check_reset_hold(robot, correction, dof_names, not_held=()) -> None` (isaac_manifest_scene.py L165) — Raises `RuntimeError` naming the robot, the worst joint, its correction and the bound when a held DOF's hold correction (`|hold target - reset pose|` after `_after_warmup`) exceeds `_MAX_HOLD_CORRECTION_RAD` (0.5, rad or m for a prismatic joint; healthy scenes measured ≤ 0.0825): a robot jammed at spawn, e.g. an attached tote overlapping it (issue #833), or a reset pose outside a joint limit. `not_held` (velocity-driven wheels, measured-tracked mimic followers) is skipped. Called by `_after_warmup` on every reset.
- `IsaacManifestScene._compensate_gravity() -> None` — from `_before_substep` (every physics step: `step`'s substeps and `reset`'s warmup) and the hold-settle loop: sets `k` × the PhysX gravity-compensation force (`get_gravity_compensation_forces`, column-offset by 6 on a floating base) of each DOF `_resolve_dof_mapping` resolved through `gravity_feed_forward_dofs`, clipped to the drive's max effort, as the joint effort; summed with the position drive like a real MIT/PD controller's gravity feed-forward. No-op when the physics view is invalid.
- `IsaacManifestScene._add_link_attachments() -> None` — `build`: each `link_attachments` prim becomes a kinematic rigid body (`LinkAttachment`); its offset from the link is taken from the link's and the prim's world poses at spawn (Isaac >= 6 places the links at the spawn while the root Xform stays at the import origin); an instance proxy, a link not in the robot, or a prim whose bounds centre is over `_ATTACHMENT_POSE_TOLERANCE_M` from its `collision_center` (`attachment_pose_offset_m`, `attachment_pose_refused`) is refused. `_place_robot` poses them for each new root; `_follow_links()` re-poses them on the link where PhysX holds it (`_physx_link_worlds`, one tensor fetch) before every physics substep and reset warmup step, skipped once right after a base move; `_set_attachment` skips an unchanged pose. A carried object is also written to its stage (USD) transform each substep through a `SingleXFormPrim` handle cached in `_carried_xforms` (built in `__init__`, filled on first carry by `_carried_xform`): RTX renders the stage, which a kinematic body never writes back. `carries`: `_capture_carried()` (at reset and whenever `_apply_action` sees a base twist) makes each named object inside the attachment's local bounds kinematic at its offset, posed with the attachment by `_set_attachment`; `_release_carried()` (the first action naming arm slots, and at reset) makes them dynamic again at rest.
- `IsaacManifestScene.link_poses(links) -> dict[str, Any]` (L5181) — Isaac's own truth for the named links: `sim_time_ns`, every DOF's `position`/`target`, and each link's PhysX world pose (`xyz`, `quat_xyzw`, `source`); the sidecar's `link_poses` endpoint, for FK-vs-sim checks (`gt.jsonl` hands are manifest FK, not truth).
- `grade_scores(grades) -> dict[str, float]` (L467) — Grade name → score for a rubric (`IsaacPlacementSuccess.grades`), plus `fail` 0.
- `object_up_axis(roll, pitch) -> NDArray[np.float64]` (L346) — The object-frame axis pointing up at a declared roll/pitch (an asset stood up by a quarter roll is upright standing). Pure.
- `region_frame_quat(q_now, q_nominal, declared_yaw) -> NDArray` (L372) — The `(w, x, y, z)` frame a `relative_to` region turns with: `q_now ⊗ q_nominal⁻¹ ⊗ yaw(declared_yaw)`, so at the declared pose the region sits at the declared yaw (asset-internal rotations and a declared roll/pitch cancelled) and then follows every turn and tilt of the object (#561). Pure.
- `placement_boxes_at(placement, positions, orientations=None) -> dict[str, Any]` (L400) — A spec placement with every `relative_to` box (`IsaacPlacementRegion.relative_to`) posed at its reference object: with `orientations` (required for every reference when given: each region's `region_frame_quat`) the box keeps its local `min`/`max` and gains `world_from_box` (4x4 rows), so a turned holder turns its box (#561); without one it is translated along the world axes. World boxes pass through. Pure.
- `placement_grade(position, quat_wxyz, up_axis, placement, upright_tol_deg, grades) -> str` (L477) — The first rubric level (`IsaacPlacementSuccess.grades`: `region` = `target` / `adjacent`, `requires_upright`) a resting object satisfies against a spec placement's `target` / `adjacent` boxes and its tilt, else `fail`. Pure.
- `episode_grade(grades, scores, some_placed) -> str` (L538) — The episode's grade: `worst_grade`, or `some_placed`'s name (`IsaacPlacementSuccess.some_placed`) once at least one but not every placement rests at the success grade and the worst would score lower (PickOrange: one or two oranges on the plate → `partial`).
- `worst_grade(grades, scores) -> str` (L629) — The lowest-scoring grade under `scores` (`grade_scores`), `fail` for none: the episode's grade over its placements.
- `settled(window, settle_s, rest_speed_m_s, rest_turn_rad_s=inf) -> bool` (L640) — Whether an object's poses `(t, position, quat_wxyz)` over the last `settle_s` rest: the window spans `settle_s` and every pose stays within `rest_speed_m_s * settle_s` of its first one and `rest_turn_rad_s * settle_s` of its orientation — the speed bound averaged over the window, so contact jitter (Spark 2026-11-02: 0.5 mm per 30 Hz tick, within 0.7 mm per second) never restarts it while a steady drift or spin is judged as a per-step bound would.
- `placement_reward(grade, last_step, scores, success_grade) -> tuple[float, bool]` (L673) — `(reward, terminated)`: the `success_grade` (the rubric's first level) ends the episode with its score; on the last step any other grade scores its credit under `scores`; every other step scores 0.
- `urdf_diff_drive(urdf_text) -> dict[str, Any] | None` (L1451) — The URDF's own Gazebo `DiffDrive` plugin (`<gazebo><plugin name="…DiffDrive">`): `{"left", "right", "separation", "radius", "accel": (m/s², rad/s²)}`, or `None`. A `base_kinematics: differential` base whose URDF declares one rolls on those wheels (`IsaacManifestScene._drive_wheels`); every other base stays kinematic. `ValueError` for a plugin missing a value. Pure.
- `urdf_caster_links(urdf_text, wheels) -> list[str]` (L1494) — Links that carry a sphere collider on a fixed joint (the casters), excluding the drive wheels' joints; `build()` binds them frictionless. Pure.
- `wheel_odometry_step(pose, d_left, d_right, radius, separation) -> list[float]` (L1534) — Advances a planar `(x, y, yaw)` by two wheel-angle increments (midpoint-heading arc, as `diff_drive_controller`). Pure.
- `wheel_body_twist(left, right, radius, separation) -> tuple[float, float]` (L1554) — The body `(vx, wz)` two drive-wheel speeds make (the inverse of the drive's wheel speeds): a wheel-driven base's observation reports it as `base_twist` (zero while parked), the `/odom` twist the wheels measure. Pure.
- `IsaacManifestScene._measured_base_twist() -> NDArray[np.float32]` (L4420) — `_observe`'s `obs["base_twist"]` for a wheel-driven base: `(vx, 0, 0, 0, 0, wz)` from the wheel joints' velocities (`wheel_body_twist`, the encoders' view), so a base coasting after a zero command reads as moving on `/odom`; zero while parked (`_wheel_hold`), as the odometry is.
- `wheel_hold_speeds(angles, hold, gain) -> list[float]` (L1617) — Wheel speed targets that pull each stopped wheel back to its held angle (wrapped). Pure.
- `brake_velocity(now, servo, max_change) -> list[float]` (L1633) — The velocity a friction-limited brake leaves: `now` moved toward `servo` by at most `max_change` in norm (`mu * g * dt`). `_drive_wheels` parks a base at a zero twist once it is at rest (wheels held, odometry frozen) and `_hold_wheels` brakes its root back to the parked pose each substep, so the arms cannot move it while a push past its grip still can. Pure.
- `bind_frictionless(stage, robot_prim, link_names) -> list[str]` (L1655) — Binds a zero-friction physics material (`min` combine, `strongerThanDescendants`, `physics` purpose, de-instanced first) to the named links; returns the bound prim paths.
- `urdf_unset_velocity_joints(urdf_text) -> set[str]` (L1406) — Movable top-level URDF joints (not `<transmission>` references) whose velocity limit is unset (no `<limit>`, no `velocity`, or 0): the only joints `IsaacManifestScene._uncap_zero_velocity_limits` lifts from the converter's 0 cap to `_UNSET_VELOCITY_CAP`; a 0 cap on any other joint is a `RuntimeError` (it would freeze the joint). Pure.
- `strip_urdf_mimics(urdf_text, source_dir) -> str` (L1719) — A URDF without `<mimic>` tags, relative mesh paths made absolute, for the Isaac >= 6 converter (its mimic constraint destabilises PhysX articulations). A massless root link that branches (the Metal station's `station_base`) gets a 1 g inertial, since the converter drops a root without one.
- `kinematic_base_step(pose, vx, vy, wz, dt) -> list[float]` (L1570) — One Euler step of the kinematic base's planar odom pose `(x, y, yaw)` by a body twist (`_integrate_base`). Pure.
- `planar_body_twist(before, after, dt) -> tuple[float, float, float]` (L1587) — The body `(vx, vy, wz)` that moved a planar pose `before` → `after` in `dt` (the inverse of `kinematic_base_step`, yaw wrapped). `_integrate_base` keeps its last step's and `_observe` reports it as a kinematic base's `obs["base_twist"]` (a wheel-driven base reports `_measured_base_twist`), so `/odom` carries the motion, not the HAL's latched command (#849). Pure.
- `compose_planar(spawn, odom) -> tuple[float, float, float, float]` (L1782) — World `(x, y, z, yaw)` of the base: the spawn pose composed with the planar odometry pose (odometry starts at the spawn). Pure.
- `look_at_matrix(eye, target) -> NDArray[np.float64]` (L1856) — Rotation whose columns are a camera's x (forward) / y (left) / z (up) axes aimed at `target` (Isaac's `world` camera axes); used for `IsaacCameraMount.look_at`. Pure.
- `camera_resolution(meta, obs_width, obs_height) -> tuple[int, int]` (L1873) — A planned camera's render size: its manifest intrinsics' raster (a depth camera too: never capped by the policy's `obs_width`), else the scene's observation size. Pure.
- `camera_hfov_deg(meta) -> float | None` (L1902) — A planned camera's horizontal FOV: its mount's `hfov_deg`, else from the manifest intrinsics (`2·atan(width / 2fx)`), else `None` (Isaac's default lens). Pure.
- `recolor_robot_materials(stage, robot_prim, colors) -> dict[str, list[float]]` (L1115) — Sets the diffuse colour (`UsdPreviewSurface.diffuseColor` / OmniPBR `diffuse_color_constant`) of robot visual materials whose prim name matches an `fnmatch` pattern, only for materials bound under `robot_prim`; called after the URDF import when the spec's `robot_material_colors` is set (upstream meshes carry their own colours). Writes every attribute `scene_glb.diffuse_attrs(create=True)` returns, a connected input through its source. Needs `pxr`.
- `radial_fold_radius(coeffs) -> float` (L1924) — The largest distorted normalised radius a Brown / rational radial model reaches before it turns over (or hits a pole); tangential terms ignored. Pure.
- `check_radial_reaches_corners(name, k, coeffs) -> None` (L1950) — Raises `ValueError` when an RGB lens model folds inside the image (its fold radius is below the corners' normalised radius): Isaac inverts the model per output pixel and renders swirls past the fold. Called by `_configure_rgb_projection`. Pure.
- `blur_rgb(image, sigma_px) -> NDArray[np.uint8]` (L1979) — Separable Gaussian blur of an HWC uint8 frame (`sigma_px <= 0` returns it unchanged); applied to every RGB frame when the spec's `image_blur_sigma_px` is set (or a camera's `camera_image_post.blur_sigma_px`). Pure.
- `relight_rgb(image, gain_rgb) -> NDArray[np.uint8]` (L2037) — Re-exposes an RTX op-6 (ACES + sRGB) frame by scene-linear per-channel gains through the inverse tonemap (256-entry LUT); `camera_image_post` auto exposure / white balance. Pure.
- `auto_exposure_gain(image, target, wb_rgb) -> float` (L2083) — Scene-linear gain (bisection, metered 1:8) that puts the frame's mean BT.601 luma at `target`. Pure.
- `resolve_beam_range(raycast_closest, *, robot_prim, origin_xy, angle_rad, z, range_min_m, range_max_m) -> float` (L2206) — One lidar beam's range, with the robot's own body (prims under `robot_prim`) skipped by rigid-body-path identity rather than assumed clear; re-casts past a self-hit up to a bounded number of times. Pure, so unit-testable without a Kit app.
- `CONTACTS_CAVEAT: str` (L2303) — What a PhysX contact list does and does not say (last physics step only; contactOffset band; no nearest-distance query; filtered colliders invisible); sent with every `contacts` reply.
- `aggregate_robot_contacts(points, robot_prim) -> tuple[list[dict[str, Any]], int]` (L2318) — Folds per-point PhysX contacts into one record per (robot collider, other collider): `link`, `robot_collider`, `other_prim`, `other_body`, `min_separation_m`, `contact_points`, `impulse_ns`, `deepest_point_xyz`; robot side first, deepest first; self contacts counted, world-world dropped. Pure.
- `class IsaacManifestScene(IsaacSceneBase)` (L2405) — URDF-driven, robot-agnostic Isaac scene built from the marshaled robot spec. Reads `action.control_freq_hz` from the spec (refuses a spec without it); `build` creates the World with `physics_dt = rendering_dt = physics_dt_for(control_freq_hz)` (equal, because a rendered `world.step()` runs `app.update()`, which advances `rendering_dt`) and ends with `_fix_time_base`, so one `step` is one control period (`physics_substeps` is never pinned here).
  - `IsaacManifestScene.set_object_position(name, xyz) -> dict[str, Any]` — The `set_object_position` endpoint: teleports a scene object (`objects` / `stage_objects`) to world `xyz`, orientation kept, velocities zeroed (rigid bodies); `KeyError` for an unknown name. For scripted scenarios. (L4761)
  - `IsaacManifestScene.set_task(instruction) -> dict[str, Any]` — Deploy sim (`placement_success_by_prompt` in the spec): activates that prompt's rubric (none without an entry) from a fresh grade via `_activate_placement_success`; a `sim run` scene keeps its build-time rubric. Reply `graded`, `grade_scores` (`{}` ungraded), `prompts`, `require_released` (whether a grade already means the robot let go). A placement with `any_of` grades `placement_candidates`: the pool less a peer robot's carried copies and the objects already scoring at goal start (`scoring_objects`); the same prompt dispatched again is a retry and keeps that snapshot. A placement left with no candidate makes the prompt ungraded: `graded` false and `ungraded` (why), logged by the sidecar; a retry of it keeps the snapshot and stays ungraded. A `sim run` rubric (no `set_task`) takes its snapshot at its first grading tick. Under deploy sim `_reward_terminated` never terminates; `info["placement_grade"]` still reports. (L4614)
  - `IsaacManifestScene._body_speed(collider) -> float | None` (L4880) — World linear speed of the robot rigid body owning `collider` (deepest captured body path prefixing it; `SingleRigidPrim` made on first use); `None` when no robot body owns it. Feeds `robot_contacts[].link_speed_mps`.
  - `IsaacManifestScene._contact_points() -> list[dict[str, Any]]` (L5138) — Every PhysX contact point of the last physics step as plain dicts (the shape `aggregate_robot_contacts` folds); shared by `contact_ground_truth` and the step info's `robot_contacts`.
  - `IsaacManifestScene.contact_ground_truth() -> dict[str, Any]` (L5230) — The sidecar `contacts` reply: `aggregate_robot_contacts` over `get_physx_simulation_interface().get_contact_report()` (last physics step), each pair with both colliders' authored `contact_offset_m` / `rest_offset_m` (`None` = PhysX-derived), `sim_time_ns`, `self_contact_points`, `nearest_robot_world_pairs: None` + reason, `CONTACTS_CAVEAT`. `_enable_contact_reports` (in `build`) applies `PhysxContactReportAPI` (threshold 0) to every robot rigid body.
  - `IsaacManifestScene.static_collider_boxes() -> dict[str, Any]` (L4901) — The sidecar `static_colliders` reply: every fixture collider (CollisionAPI, not under the robot, not a moving declared task object) in `base_frame`, flagged `dynamic` when an enabled non-kinematic rigid body sits on itself or an ancestor (Arena's maple table), via `_world_from_base`: triangle-mesh colliders (approximation `none`) as `kind: mesh` vertices + fan-triangulated triangles, others as `kind: box` USD bounds (`oriented_box`); each with `path`, `type`, `approximation`, `collision_enabled`, `dynamic`.
  - `IsaacManifestScene.hold_present_pose() -> None` (L4217) — The sidecar `hold_present_pose` endpoint (an e-stop latch or clear, via `SimAttachedHAL.stop_stale_motion`): every non-gripper slot DOF's target (lift included: `IsaacActionLayout` gives it the `arm` role) becomes its present position (gripper targets kept, a held object stays held) and a wheel-driven base's wheels stop at once.
  - `IsaacManifestScene.set_gravity_compensation(enabled) -> dict[str, Any]` (L4062) — The sidecar `set_gravity_compensation` endpoint: switches `_compensate_gravity` on or off while the scene runs (the rSkill runner, off for a skill trained without feed-forward); off zeroes the feed-forward efforts at once. Returns `{"enabled", "joints"}`.
  - `IsaacManifestScene.scene_mesh(limit_bytes) -> dict[str, Any]` (L5025) — The sidecar `scene_mesh` reply (platform#133): `scene_glb.static_scene_glb` over the stage in the odometry frame (the spawned `base_frame` composed with `_base_pose`), skipping the robot, `/World/objects/**`, every declared object and every `link_attachments` prim, with NVIDIA's asset root from `_nvidia_asset_root` (`get_assets_root_path(skip_check=True)`: no reachability probe, so the licence guard cannot turn off when a probe fails). `{"glb": bytes, "triangles"}`, or `{"note"}` for NVIDIA assets, nothing static, or a GLB over `limit_bytes`.
  - `IsaacManifestScene.scene_ground_truth() -> dict[str, Any]` (L5078) — The sidecar `scene_ground_truth` reply: each declared object's USD bound posed by PhysX (`get_world_pose`, scale from USD) and the active rubric's placements (`object`: this robot's first candidate, so a fleet robot names its own copy; `candidates`: every object it is graded on (`placement_candidates`); `target` region box, `adjacent` region boxes), all in `base_frame`. Feeds `tools/derive_scene_inputs.py`.
- `oriented_box(frame_from_local, local_min, local_max) -> dict` (L845) — The oriented box a local axis-aligned range spans in another frame (scale folded into the half-extents): `center_m`, `rotation` (3x3 rows), `half_extents_m`.
  - `IsaacManifestScene._fix_time_base() -> None` — Run at the end of `build`, once the stage (environment USD included) is complete: reads the World's actual physics and rendering dts, refuses (`ValueError`) a rendering dt that differs from the physics dt, calls `resolve_time_base`, and sets the kinematic base's integration interval to the resolved `sim_dt_per_tick_s` (one source for both).
  - `IsaacManifestScene._depth_frames() -> dict[str, dict[str, Any]]` (L4532) — Registered colour + metric depth per depth camera, from ONE render of the same Isaac camera: `distance_to_image_plane` (`0.0` = no return / past `range_max_m`), its RGB, `k = [fx, fy, cx, cy]` from Isaac's intrinsics matrix, and the camera's REP-103 optical pose (`camera_axes="ros"`) in `base_frame` as a 4x4 — the four streams a real RGB-D driver gives the vision attachment leg. Shipped in every step reply, so the published colour/depth pair is never more than one HAL step apart from what the segmenter and the HAL bridge each last received (the bridge's `mask_depth_max_skew_s` is 0.1 s).
  - `IsaacManifestScene._image_times() -> dict[str, int]` — `_frame_time_ns` for every camera, by obs key (a depth camera's key is its sensor name), so it stamps the RGB images, and `depth_frames` alike. `_after_world_reset` calls each camera's `post_reset()` (the cameras are not in `world.scene`, so `world.reset()` does not): without it the camera's frame-rate gate sees sim time jump back and stops refreshing the frame time for the old episode's length. `build` warns when a camera's gate rate (`get_frequency()`, Kit's run-loop rate) is at or below the control rate, where frame times would go stale.
  - `IsaacManifestScene._world_from_base() -> NDArray[np.float64]` (L4520) — World pose of the manifest `base_frame` from the articulation root's MEASURED PhysX pose ∘ root→base (not the commanded spawn ∘ odometry: a spawn PhysX does not honour, e.g. below the ground plane, left every cloud offset from the robot's own links); shared by `_depth_clouds` and `_depth_frames`.
  - `IsaacManifestScene._root_rigid_body_prim() -> str` (L3492) — The first rigid body under the robot root. A camera mounted on a `base_frame` that is no URDF link is parented here, not to the robot root: on Isaac >= 6 the pinned root Xform stays at the import origin while PhysX moves the links, so a root-parented camera rendered (and reported its pose) from the origin.
  - `IsaacManifestScene._relative_to_root(prim_path) -> NDArray[np.float64]` (L3503) — 4x4 pose of a prim in the robot root frame, as USD holds it (import pose).
  - `IsaacManifestScene.build() -> None` (L2672) — Import the manifest robot's URDF (Isaac >= 6: `URDFImporter` before `World()` + reference with the `physx` variant; < 6: the command importer), resolve the time base from the World's physics dt (`resolve_time_base`), wire joints/sensors/control, place cameras per `_plan_cameras`; references the `environment_usd` stage (else the default ground plane; with `strip_xform_colliders` it removes `UsdPhysics.CollisionAPI` from the stage's `Xform` prims and logs the count), adds the spec's `dome_light` (`_add_dome_light`), registers `stage_objects` (`_add_stage_objects`: the environment's own rigid bodies, a `RuntimeError` for a missing prim or one without a rigid body), grades `relative_to` regions at their reference object's pose each step (`_placement_now` → `placement_boxes_at`, also for `scene_ground_truth`), adds `objects` (rigid bodies + convex-hull colliders when missing, reset with the World), and places the robot at `spawn_pose` by moving the base anchor joint with the root. Each slot is an absolute target (NaN keeps the commanded target); each gripper maps its end effector's `command_convention` onto its leader and drives the mimic followers. Step `info` carries `robot_position` (PhysX root), `object_positions` and `object_orientations_wxyz`, plus `placement_grade` when the spec carries `placement_success`: each step then advances every placed object's rest window (`settled`; an object the robot touches under `require_released` restarts it), grades it (`placement_grade`, `worst_grade`) and returns `placement_reward`; without the block the scene has no task reward or termination. Each reset redraws `pose_noise` objects' default poses (`sample_object_poses`) before `world.reset()` and logs them. A pinned robot (`fix_base`) becomes a genuinely fixed-base articulation: `_reference_robot` moves the articulation root from the base body to the world anchor joint and carries the importer's self-collision choice (`newton:selfCollisionEnabled`, off by default) over as `PhysxArticulationAPI.enabledSelfCollisions`, since PhysX's default (on) lets the robot's own links hold its joints off target. It then caps each joint matching the spec's `joint_effort_limits` (`_cap_joint_efforts`: `UsdPhysics.DriveAPI` `maxForce`, logged per joint). and sets each matching link's collider approximation (`_set_collision_approximation`: de-instance, then `UsdPhysics.MeshCollisionAPI` approximation, logged per link). Right after `World()`, `_apply_physx_scene` authors the spec's `physx_scene` on the `UsdPhysics.Scene` prim (`PhysxSceneAPI` friction correlation distance / bounce threshold; a `RuntimeError` when no scene prim exists).
- `mount_matrix(xyz_rpy) -> NDArray[np.float64]` (L1803) — 4x4 pose of a manifest `static_transform_xyz_rpy` (ROS fixed-axis rpy); identity for `None`.
- `lidar_world_pose(base, root_to_lidar) -> tuple[float, float, float, float]` (L1830) — World `(x, y, z, yaw)` of the planar lidar fan: the root's world pose composed with the lidar frame in the root frame (its link's import pose times the manifest mount). `_scan_ranges` casts from it, so the fan matches the frame `/scan` is stamped in (OpenAMRobot: 0.33 m ahead, yaw π; cast from the base, its scan came out mirrored front to back).
- `placement_candidates(placement, peer_carried, scoring_at_start) -> list[str]` (L567) — The objects a placement grades the best of, for one robot: without `any_of` its `object`, exactly as ever; with `any_of` the pool (`object`, `any_of`) less the objects a peer robot's link attachments carry (that robot's own copies) and those already scoring when the goal started. Empty: nothing left to place. Pure.
- `scoring_objects(placement, poses, up_axes, upright_tol_deg, grades) -> set[str]` (L592) — The objects (name → `(position, quat_wxyz)`) that `placement_grade` scores other than `fail` against a placement now (target or adjacent): the goal-start snapshot of an `any_of` pool. Pure.
  - `IsaacManifestScene.set_task(instruction) -> dict[str, Any]` — Deploy sim (`placement_success_by_prompt` in the spec): activates that prompt's rubric (none without an entry) from a fresh grade via `_activate_placement_success`; a `sim run` scene keeps its build-time rubric. Reply `graded`, `grade_scores` (`{}` ungraded), `prompts`. A placement with `any_of` grades `placement_candidates`: the pool less a peer robot's carried copies and the objects already scoring at goal start (`scoring_objects`); the same prompt dispatched again is a retry and keeps that snapshot. A placement left with no candidate makes the prompt ungraded: `graded` false and `ungraded` (why), logged by the sidecar; a retry of it keeps the snapshot and stays ungraded. A `sim run` rubric (no `set_task`) takes its snapshot at its first grading tick. Under deploy sim `_reward_terminated` never terminates; `info["placement_grade"]` still reports. (L4614)
  - `IsaacManifestScene.scene_ground_truth() -> dict[str, Any]` (L5078) — The sidecar `scene_ground_truth` reply: each declared object's USD bound posed by PhysX (`get_world_pose`, scale from USD) and the active rubric's placements (`object`: this robot's first candidate, so a fleet robot names its own copy; `candidates`: every object it is graded on (`placement_candidates`); `target` region box, `adjacent` region boxes), all in `base_frame`. Feeds `tools/derive_scene_inputs.py`.

### `tools/robocasa_carry_survey.py`
_Answers whether any RoboCasa task makes the base drive while holding something, by building the env and measuring the distance from the base's start pose to every manipulated object — not by reading the source. See [`docs/reference/robocasa-carry-survey.md`](../reference/robocasa-carry-survey.md)._

- `REQUIRED_BASE_TRANSLATION_M = 1.0` — Criterion 1 of the scene that closes #108 (`openral_nav2_bringup` README); below it the arm bridges the gap and `NavigateToPose` never runs. (L37)
- `DISTRACTOR_PREFIXES = ("distr", "dstr")` — RoboCasa's two clutter-object spellings; both are needed, or some tasks report a distractor as their furthest object. (L44)
- `class SurveyError(RuntimeError)` — RoboCasa unavailable, or its task registry unreadable. (L47)
- `@dataclass(frozen=True) class CarryMeasurement(task, seed, layout, style, furthest_object_m, furthest_object, nearest_object_m, nearest_object, lang)` — One `(task, seed)` reset, measured; `.requires_base_translation` applies the threshold. (L52)
  - `CarryMeasurement.requires_base_translation` (L70) — `@property`; `furthest_object_m > REQUIRED_BASE_TRANSLATION_M`.
- `robocasa_root(explicit=None) -> Path` — `--robocasa-root`, else an importable `robocasa`, else the HAL's provisioning cache. (L74)
- `read_target50(root) -> list[str]` — The 50 task names XR-1's model card pins as its reference configuration, parsed from `dataset_registry.py`. (L95)
- `measure(task, seed) -> CarryMeasurement` — Build, reset, measure each object's distance from `mobilebase0_base`. Needs a provisioned RoboCasa. (L120)
- `main(argv=None) -> int` — CLI; `--tasks` (default: target50), `--seeds`, `--robocasa-root`, `--json`. Per-`(task, seed)` build failures are reported, not fatal. (L175)

### `tools/select_tests.py`
_Selective test execution — maps a git diff to the minimal pytest targets that can observe it. Backs `just test-changed` / the `test-selective` workflow. See [`docs/contributing/selective-testing.md`](../contributing/selective-testing.md)._

- `REPO_ROOT` (L41) — Repo root, derived from this file's location.
- `class CapabilityGap(BaseModel)` (L60) — A capability the CI runner provably cannot provide: `summary`, `satisfied_by`, `skip_patterns` (fnmatch globs matched against a skip's reason).
- `class SelectionConfig(BaseModel)` (L74) — Typed view of `tools/test_selection.toml`: `full_run_globs`, `ignore_globs`, `isolate_globs`, `extra_triggers`, `guards`, `requirement_globs`, `capability_gaps`, `ros_live_gaps`.
- `class SelectionResult(BaseModel)` (L87) — `full_run` / `full_run_reason` / `affected_packages` / `targets` / `isolated_targets` (own-process, issue #24) / `requirement_targets` (per opt-in lane) / `reasons` (per-target rationale).
- `load_config(path) -> SelectionConfig` (L110) — Load + validate the TOML config.
- `package_dir_import_names(repo_root) -> dict[str, str]` (L122) — `python/<dir>` → its `src/openral_*` import name.
- `build_dependency_graph(repo_root) -> dict[str, set[str]]` (L141) — Import-name → direct `openral` deps, derived from each `pyproject.toml` (never hand-written).
- `ros_dir_import_names(repo_root) -> dict[str, set[str]]` (L165) — `packages/<dir>` → the import names it provides (`openral_msgs` for `packages/msgs`).
- `add_ros_packages(repo_root, graph) -> dict[str, set[str]]` (L194) — The graph plus the ROS packages, edges read from real imports.
- `transitive_dependents(graph, changed) -> set[str]` (L214) — Closure of packages that depend on any changed package (includes `changed`).
- `find_test_roots(repo_root) -> list[str]` (L241) — Every test directory: `tests`, `python/*/tests`, `packages/*/test`; a full run's targets.
- `read_tests(repo_root) -> dict[str, str]` (L251) — Every test file's source text.
- `map_test_path_parts(repo_root) -> dict[str, set[str]]` (L274) — Each test file → the path parts its string literals name.
- `find_tests_naming_path(rel, path_parts) -> set[str]` (L279) — Tests that read a changed path which no import reveals.
- `map_test_imports(repo_root) -> dict[str, set[str]]` (L260) — Each test file → the `openral_*` packages it imports.
- `select(repo_root, changed_files, config) -> SelectionResult` (L454) — Resolve changed paths to pytest targets (blast-radius or unobserved path → full run; else per-package dirs + importing tests + tests naming the path), peeling `isolate_globs` matches into `isolated_targets`.
- `changed_files_from_git(base, head, repo_root) -> list[str]` (L578) — Merge-base `git diff --name-only base...head`.
- `main(argv=None) -> int` (L618) — CLI; `--files` / `--base/--head`, `--github-output` for CI step outputs.

### `tools/lane_report.py`
_Opt-in lane accounting — decides, records and attests what each dependency lane actually ran. Makes a vacuous green impossible (issue #163). See [`docs/contributing/selective-testing.md`](../contributing/selective-testing.md)._

- `REPO_ROOT: Path` (L43) — Repo root, derived from `__file__`.
- `DEFAULT_CONFIG: Path` (L53) — `REPO_ROOT / "tools" / "test_selection.toml"`.
- `DEFAULT_LEDGER: Path` (L54) — `REPO_ROOT / ".lane-ledger.jsonl"`.
- `STATUS_RAN: str` (L58) — Status vocabulary. Deliberately not "skipped": a lane is either coverage got, coverage declared unreachable here, or a failure.
- `STATUS_DECLARED_NOT_RUN: str` (L59) — A lane whose every test is gap-explained.
- `STATUS_FAILED: str` (L60) — Any lane with an undeclared skip, or that collected no tests at all.
- `ROS_LIVE_LANE: str` (L64) — `"ros-live"`, the docker-build suite's lane name.
- `gaps_for_lane(lane, config) -> dict[str, CapabilityGap]` (L67) — The gaps that may excuse a skip in `lane`: `capability_gaps`, and for `ros-live` those minus `ros` plus `ros_live_gaps`.
- `class LaneRecord(BaseModel)` (L84) — One lane's accounted outcome: `lane` / `status` (`ran` / `declared-not-run` / `failed`) / `passed` / `failed` / `declared_skips` (gap → count) / `undeclared_skips` / `note`.
  - `declared_total` (L96) — How many tests were not run because of a declared capability gap; sum of `declared_skips.values()`.
- `read_junit(paths) -> tuple[int, int, list[str]]` (L127) — Aggregate junit XML reports into `(passed, failed, skip_reasons)`; a lane may emit a batched report plus one per isolated file.
- `build_record(lane, *, passed, failed, skip_reasons, config, exit_code=None, from_exit_code=False) -> LaneRecord` (L156) — Apply the lane policy: declared capability gaps are allowed and attributed, every other skip fails, an all-gated lane is `declared-not-run` and an empty one fails.
- `main(argv=None) -> int` (L372) — CLI; `lane` (account one lane's reports) / `attest` (cross-check the ledger against the selection, write the job summary).

### `tools/audit_tests.py`
_Test-suite auditor — flags dead / shadowed / duplicate / no-assertion tests; writes `docs/contributing/test-audit.md`. Read-only; never deletes. Backs `just test-audit`._

- `REPO_ROOT` (L39) — Repo root, derived from this file's location.
- `REPORT_PATH = REPO_ROOT / "docs" / "contributing" / "test-audit.md"` (L40) — Committed report path written by `--write-report`.
- `class TestFuncInfo(BaseModel)` (L67) — One `test_*` function: `path`, `qualname` (class-scoped), `markers`, `has_assertion`, `is_trivial`, `body_hash`, …
- `class DuplicateGroup(BaseModel)` (L82) — A `body_hash` shared by ≥2 functions and their `members`.
- `class AuditReport(BaseModel)` (L87) — Inventory (`by_tier`/`by_marker`/`by_directory`) plus `trivial` / `shadowed` / `no_assertion` / `duplicate_groups`.
- `collect(repo_root) -> list[TestFuncInfo]` (L206) — Scope-aware AST walk over every test root (same name in two classes is not conflated).
- `build_report(records) -> AuditReport` (L239) — Group into the inventory + finding buckets; `shadowed` = same `(path, qualname)` redefined (earlier def is dead).
- `render_markdown(report) -> str` (L291) — Render the committed report.
- `main(argv=None) -> int` (L378) — CLI; `--json` / `--write-report`.

### `python/observability/src/openral_observability/replay/`
_Query-time joiner for rosbag2 (mcap) ↔ OTel spans. Backs `openral replay` + `openral record`._

- `@dataclass(frozen=True) class BagMessage(topic, log_time_ns, publish_time_ns, trace_id, traceparent, schema_name, payload_summary)` (bag_reader.py L84) — One mcap record surfaced to the correlator.
- `read_bag(bag_path: str | Path) -> Iterator[BagMessage]` (bag_reader.py L144) — Iterate an `.mcap` file or rosbag2 directory; extracts `trace_id` from `jsonschema`-encoded payloads (a packed W3C `traceparent`, or a raw trace/span id pair for the `Tick` schema) or `ros2msg` CDR payloads via regex match. No `rosbag2_py` dep.
- `class TraceQueryError(RuntimeError)` (trace_query.py L28) — Raised on a non-JSON or unreachable dashboard response.
- `@dataclass(frozen=True) class DashboardTraceClient(base_url="http://127.0.0.1:8000", timeout_s=5.0)` (trace_query.py L33) — `list_traces() -> list[dict]` over `/api/traces`; `get_spans(trace_id) -> list[dict]` over `/api/spans/<id>`.
- `@dataclass(frozen=True) class TimelineEntry(kind, ts_ns, trace_id, topic, span_name, attrs, duration_ms)` (correlator.py L27) — One row of the joined timeline; `.to_json()` returns a plain dict.
- `list_bag_trace_ids(bag_messages) -> list[dict]` (correlator.py L68) — Distinct trace_ids in the bag with counts, busiest first.
- `build_timeline(bag_messages, spans, *, trace_id=None) -> list[TimelineEntry]` (correlator.py L95) — Pure join. Filters both inputs to `trace_id`, merges, sorts ascending by `ts_ns`.
- `RECORD_PROFILES: dict[str, dict[str, list[str]]]` (cli.py L52) — Slim and full topic + regex + topic-type presets (`full` records `LaserScan` / `PointCloud2` / `Imu` by type).
- `build_record_command(*, profile, output_dir, storage="mcap", extra_topics=(), extra_regex=()) -> list[str]` (cli.py L102) — Compose `ros2 bag record` argv.
- `@dataclass(frozen=True) class ReplayResult(trace_id, bag_trace_ids, timeline, bag_path)` (cli.py L156) — `.to_json()` returns a plain dict.
- `run_replay(*, bag_path, trace_id, dashboard_url) -> ReplayResult` (cli.py L185) — Read a bag, fetch matching spans from the dashboard, return the joined timeline.
- `run_record(*, profile, output_dir, storage="mcap", extra_topics=(), extra_regex=(), dry_run=False) -> tuple[list[str], CompletedProcess | None]` (cli.py L233) — Spawn `ros2 bag record` in a new process group; forwards SIGINT/SIGTERM received by the parent as **SIGINT** to the child group so rosbag2 flushes `metadata.yaml` cleanly. Waits up to 5 s after the child exits for that file to appear.
- `write_timeline(result: ReplayResult, out_path: Path) -> None` (cli.py L306) — Persist the timeline JSON.

### `tools/rskill_publisher.py`
_Package and publish a local rSkill directory to the HF Hub._

- `_REPO_ROOT: Path` (L70) — Repo root, derived from `__file__`.
- `_REQUIRED_FILES: list[str]` (L94) — `["rskill.yaml"]`, the minimum a directory must contain to be a candidate rSkill.
- `_resolve_token(token_arg) -> str` — Prefer CLI arg, fall back to env. (L117)
- `_validate_manifest(skill_dir) -> RSkillManifest` (L136)
- `_validate_docs(skill_dir, manifest) -> DocValidationReport` — Print + return the README / manifest documentation report via `_rskill_doc_validator.validate_rskill_docs`. Runs in both dry-run and `--publish` paths; the caller decides whether to exit on errors.
- `_rewrite_manifest_name(manifest_path, old_name, new_name) -> None` — Rewrite the top-level `name:` value of `rskill.yaml` in place (column-0 line only, so nested `name:` keys are untouched; preserves quotes + trailing comment). Exits 1 if the line isn't found exactly once. Backs `--fix-name`.
- `_enforce_repo_name(skill_dir, manifest, *, fix_name) -> RSkillManifest` — Enforces the ratified rSkill naming grammar; no kind is exempt. `fix_name=True` rewrites to the expected name and reloads, `fix_name=False` hard-fails printing the suggested name. A canonical id that still ends in a dtype segment passes with a `rskill_publisher.name_has_dtype` warning (ADR-0139). `main` then refuses a skill folder holding a TensorRT engine (`refuse_device_bound_artifacts`).
- `_bump_revision(manifest_path, weights_uri_base, token) -> str` — Resolve latest weights commit, patch `rskill.yaml`. (L338)
- `_ensure_private(api, repo_id) -> None` — Abort if the repo is public. (L389)
- `_ensure_public(api, repo_id) -> None` — The `--public` counterpart: abort if the (reused) repo is private, so a `--public` publish never lands in a private repo.
- `_ensure_gated(api, repo_id) -> None` — The `--gated` gate: sets `gated="manual"` via `update_repo_settings` before any upload and re-verifies via `model_info` (manual + not private); refuses a reused repo that is private or ungated with files in it.
- `_publish(skill_dir, manifest, token, *, public=False, gated=False) -> str` — Create the HF repo (private unless `public`/`gated`) and upload; runs the matching visibility gate (`_ensure_gated` / `_ensure_public` / `_ensure_private`) after `create_repo`.
- `main() -> None` (L579) — Entry point: validate manifest → enforce repo name → validate task space → validate docs → license-visibility gates → optional `--bump-revision` → `--publish` (private unless `--public` or `--gated`, mutually exclusive).

### `tools/cloud_transport_probe.py`

- `run_pub(args) -> dict[str, Any]` (L74) — publisher role: `--count` xyz-float32 `PointCloud2` of `--points` at `--hz` under the sim bridge's depth-cloud QoS (BEST_EFFORT, KEEP_LAST 5; `--reliable` flips it), optionally streaming `--joint` joint states for a chain node such as `robot_self_filter`; reports `publish()` call cost, the RMW and the Fast DDS profile.
- `run_sub(args) -> dict[str, Any]` (L128) — subscriber role: counts distinct clouds by capture stamp (`--depth` KEEP_LAST), reports delivery ratio and publish→receive latency.
- `main() -> None` (L165) — CLI: `python tools/cloud_transport_probe.py pub|sub [...]`, one JSON line each; run the roles as separate processes. Needs a sourced ROS 2 overlay.

Measures whether megabyte best-effort clouds arrive; the evidence behind the deploy's Fast DDS large-data profile ([`docs/reference/dds-large-messages.md`](../reference/dds-large-messages.md)). `tests/integration/test_large_cloud_transport_live.py` drives it through the real self-filter.

### `tools/voxel_transport_probe.py`

- `RADIUS_M: float` (L58) — a ~1 m arm's coverage radius (1.05 m; `deploy_e2e.launch.py::_coverage_ball` measures it per robot), so grid sizes are deployed-sized.
- `TARGET_HZ: float` (L59) — the publish rate the sweep drives each role at.
- `WARMUP: int` (L60) — messages discarded before timing starts, so cold-start latency does not skew the measured rate.
- `qos() -> QoSProfile` (L63) — the kernel's own `/openral/world_voxels` profile: `RELIABLE`, `KEEP_LAST(1)`, `VOLATILE`.
- `per_axis(res: float) -> int` (L71) — cells per axis at that resolution.
- `make_msg(res: float) -> tuple[Any, int]` (L76) — a full-size `OccupancyVoxels` at that resolution.
- `run_pub(res, count)` (L85) — publisher role, emitting JSON; run as a separate **process** so intra-process short-circuiting cannot hide the transport.
- `run_sub(res, count)` (L110) — subscriber role, emitting JSON; likewise a separate process.
- `run_sweep(resolutions, count) -> int` (L144) — drives both roles per resolution and prints the table, reporting the RMW measured.
- CLI: `uv run python tools/voxel_transport_probe.py sweep [--resolutions ...] [--count N]`. Needs a sourced ROS 2 overlay.

Measures the wire cost of the dense `uint8[]` payload as publish→receive latency, i.e. map staleness. Result is transport- and host-specific.

### `tools/openarm_world_voxel_run.sh`

_The only sanctioned launcher for `scenes/deploy/openarm_real_world_voxels.yaml` and, with `--autonomous`, `scenes/deploy/openarm_real_autonomous.yaml` (reasoner + open-vocab detector + spatial memory on; also refuses without `OPENRAL_REASONER_MODEL`); a `--scene` copy under `scenes/deploy/local/` must equal the selected committed scene bar `grasp_declaration`. Refuses unless `OPENRAL_OPENARM_ALLOW_MOTION=1` and `OPENRAL_OPENARM_ATTENDED=1`, `OPENRAL_ROBOT_UNIT` naming the cell, sourced ROS 2, `openral` on PATH, `openral deploy run` resolving this checkout's `robots/openarm/robot.yaml`, that unit's overlay declaring head_zed's mount (`openral_core.depth_extrinsic.depth_extrinsic_problems`, the same gate `deploy run` applies, refused here before the operator confirms), an interactive terminal and the typed confirmation `ESTOP IN HAND`; only observability flags pass through to `openral deploy run`._
### `tools/stop_ee_speed.py`

- `REPO_ROOT: Path` (L49) — Repo root, derived from `__file__`.
- `EE_BODY: str` (L52) — `link7`, the body the payload attaches to, so its linear velocity is the carried object's.
- `QUANTISATION_GAIN_M: float` (L56) — what 25 → 15 mm recovers (the two cells' half-diagonal difference), the figure staleness cost is weighed against.
- `class StopSpeed(NamedTuple)` (L63) — `round_id`, `stop_class`, `ee_speed_mps`, `base_speed_mps`.
  - `StopSpeed.world_speed_mps` (L72) — adds the base contribution worst-case-aligned.
  - `StopSpeed.is_carry` (L77) — selects `attached_payload` stops.
- `collect(round_dirs) -> list[StopSpeed]` (L100) — End-effector speed at each stop, from the round's recorded joint state via `mj_jacBody` on the real Panda model. Raises on an arm-joint name mismatch, since a silent mismatch would read as a stationary arm.
- `summarise(stops) -> dict[str, Any]` (L176) — per-class medians and maxima, and the net millimetres at the two staleness figures the wire probe measured.
- `render(stops, summary) -> str` (L195) — Render the summary as the human-readable table.
- `main(argv=None) -> int` (L226) — CLI entry. `uv run python tools/stop_ee_speed.py <round dirs...> [--json]`. Needs MuJoCo and the robosuite Panda assets; reads recorded artifacts only.

Settles the 25 → 15 mm trade by measuring real stop speeds rather than assuming worst case.

### `tools/resolution_ab.sh`

_The 25 mm vs 15 mm world-voxel A/B. Both arms are gate-ON; the only difference is `OPENRAL_OCTOMAP_RESOLUTION_M`, recorded so a round can never be mistaken for the other. The primary endpoint is the paired per-stop over-approximation, not completion rate, which is under-powered at battery scale (`tools/round_power.py`)._

_Runs one graph at a time, alternating arms round by round, since scene-interleaved concurrent lanes broke pairing and exhausted host memory. `ROUNDS` and `SIDECAR_BOOT_S` are the knobs; `RUN_ROUND_CMD` is a test seam. `tests/unit/test_resolution_ab_pairing.py`._

### `tools/resolution_ab_report.py`

- `HALF_DIAGONAL_MM: dict[str, float]` (L38) — resolution string → cell half-diagonal in mm (`0.025` → 21.65, `0.015` → 12.99); the PRIMARY section's per-stop budget.
- `_stops(arm_dir) -> list[dict[str, Any]]` — every stop under one arm, with its certified truth when the run recorded one, plus the run's `started_at` / `wall_s` window.
- `main(argv=None) -> int` (L99) — CLI over the A/B's output root; writes `report.json` beside it.

_Pure and offline, so a battery run on one commit can be re-reported by another. Four sections: PRIMARY (paired per-stop over-approximation), INTEGRITY (flags an arm that silently ran at the wrong resolution), PAIRING (flags rounds that ran too far apart to pair), and SECONDARY (completion counts, explicitly under-powered). `tests/unit/test_resolution_ab_report_pairing.py`._

### `tools/stop_excess.py`

- `PAYLOAD_PREFIX: str` (L41) — `"attached:"`, the party-name prefix identifying a payload side in a stop record.
- `class Excess(NamedTuple)` (L44) — one stop's decomposition (`round_id`, `scene`, `party`, `is_payload`, `reported_depth_m`, `certified_gap_m`, `voxel_half_diagonal_m`, `verdict`).
  - `Excess.excess_m` (L57) — `certified_gap − reported_depth`.
  - `Excess.beyond_voxel_m` (L62) — subtracts the half-diagonal.
- `half_diagonal(resolution_m: float) -> float` (L67) — half a cubic cell's body diagonal, the grid's worst-case error.
- `collect(round_dirs: list[Path]) -> tuple[list[Excess], list[str]]` (L72) — Certified stops plus the reasons for every skip. Reads each round's own grid resolution; a stop without one is skipped, never defaulted, since the half-diagonal is the quantity being subtracted.
- `summarise(stops, skipped) -> dict[str, Any]` (L119) — per-class `n`, median excess, median beyond-voxel, and `has_geometry_headroom` (strict `> 0`: a class exactly at the voxel term has none).
- `render(stops, summary) -> str` (L141) — the per-stop table plus the per-class verdict.
- `main(argv=None) -> int` (L174) — CLI. `uv run python tools/stop_excess.py <round dirs...> [--json]`.

Produces the decomposition table for the programme note §5 in `docs/reference/collision-validation-evidence.md`. Pure, offline, stdlib-only; tested in `tests/unit/test_stop_excess.py`.

### `tools/adr0101_recovery.py`

- `PAYLOAD_PREFIX: Final[str] = "attached:"` (L50) — `party_a` prefix identifying an attached-payload stop.
- `CELL_PREFIX: Final[str] = "voxel_"` (L51) — `party_b` prefix identifying a world-voxel-cell stop.
- `CLEAR_THRESHOLD_M: float` (L48) — The clearance/contact boundary, `0.0`; zero belongs to contact, not clearance, so a real contact is never counted as a recovery.
- `class Stop(NamedTuple)` (L54) — one payload-vs-cell stop with the certified truth behind it (`round_id`, `scene`, `payload`, `cell`, `reported_depth_m`, `certified_gap_m`, `nearest_body`).
  - `Stop.recovered` (L66) — `certified_gap_m > CLEAR_THRESHOLD_M`.
- `class Excluded(NamedTuple)` (L71) — A payload-vs-cell stop that could not be adjudicated, and why; reported, never silently dropped, since shrinking the denominator would inflate the recovery rate.
- `UNATTRIBUTED: str` (L84) — `"<unattributed>"`, the by-fixture label when the body cannot be established.
- `fixture_at_stop(scene_dir: Path, certified_gap_m: float) -> str` (L87) — The world body the payload was nearest, read from the raw ground-truth snapshot and cross-checked against the adjudicated distance; the recovery count never depends on this, only the breakdown does.
- `collect(round_dirs: list[Path]) -> tuple[list[Stop], list[Excluded]]` (L138) — read each round's `verdicts.json` into adjudicable stops plus exclusions. Selects only world stops whose `party_a` is `attached:<id>` and `party_b` is `voxel_<n>`, and only when the probe certified its distances.
- `summarise(stops, excluded) -> dict[str, Any]` (L194) — ADR-0101's Consequences table as data: counts, recovery rate, clearance stats, and the by-fixture breakdown. Returns `recovery_rate=None` over an empty set rather than a number.
- `render(summary) -> str` (L216) — the human-readable report; refuses to print a percentage over an empty denominator.
- `main(argv=None) -> int` (L254) — CLI. `uv run python tools/adr0101_recovery.py <round dirs...> [--json]`.

Produces the recovery-rate figure ADR-0101 rests on. Pure, offline, stdlib-only; reads recorded artifacts, needs no GPU or simulator. Tested in `tests/unit/test_adr0101_recovery.py`.

### `tools/round_power.py`
_Answers how many validation-matrix runs a comparison needs, before a battery is run. Exact (every outcome enumerated, not sampled) and stdlib-only, validated against `scipy.stats.fisher_exact`. Feeds [`docs/reference/collision-validation-evidence.md`](../reference/collision-validation-evidence.md)._

- `RUNS_PER_ROUND = 4` — Scene runs in one matrix round, so `required()` can report rounds as well as runs. (L38)
- `fisher_exact_two_sided(a, n1, b, n2) -> float` — Two-sided Fisher p-value for `a`/`n1` against `b`/`n2`; the "no more probable" tail convention `scipy.stats.fisher_exact` uses. (L45)
- `power(baseline, alternative, n, *, alpha=0.05) -> float` — Exact power at `n` per arm: enumerates every `(a, b)` under the two binomials and sums the probability of the pairs Fisher rejects. `O(n²)` Fisher evaluations, so sub-second to n=100 and a few seconds by n=300. (L83)
- `required(baseline, alternative, *, alpha=0.05, target=0.80) -> tuple[int | None, float]` — Smallest ladder `n` per arm reaching `target` power, or `(None, best)` when the ladder tops out at 800 — a comparison needing more than that is not one this programme can afford, and saying so is the useful answer. (L118)
- `_LADDER: tuple[int, ...]` (L42) — The candidate per-arm sample sizes `required` searches, `20` to `800`.
- `main(argv=None) -> int` (L145) — CLI entry; `--baseline`/`--alternative` rates, `--alpha`, `--target`; prints the required `n` (and rounds) or that the ladder tops out.

### `tools/rskill_scaffolder.py`
_Standalone argparse wrapper around `openral_cli._rskill_scaffolder.scaffold_rskill`._
Mirrors `openral rskill new`; exists so power users can scaffold without installing the CLI distribution.

- `_REPO_ROOT: Path` (L26) — Repo root, derived from `__file__`; used to add `python/<pkg>/src` onto `sys.path` before importing the CLI package.
- `_parse_args(argv) -> argparse.Namespace` — argparse setup. (L35)
- `main(argv=None) -> int` — Entry point; returns a process exit code. (L78)

### `tools/generate_rskill_skillmd.py`
_Generate the standard agent-skill `SKILL.md` discovery view for every in-tree rSkill from its `rskill.yaml`._
The single canonical producer of the `SKILL.md` mirror: `rskill.yaml` is authoritative and the generated file is discovery-only, never hand-edited. `--check` fails on any stale or missing `SKILL.md`, across every skill kind including `playbook`.

- `render_skill_md(manifest_path: Path) -> str` (L174) — Render the `SKILL.md` text (YAML frontmatter + capability/verb summary + license/provenance) from one manifest; `_KIND_NOUN` maps each `kind` to its discovery noun. The weights' permissive / NOT-permissive wording comes from `RSkillLicensePosture.allows_commercial_use` (`_weights_permissive`), the loader's own gate, so it cannot drift from it.
- `main(argv=None) -> int` (L278) — Entry point. No args = regenerate every `rskills/<id>/SKILL.md`; positional ids regenerate a subset; `--check` reports stale/missing without writing (exit 1 on drift).

### `tools/rldx_sidecar.py`
_Boot helper for the RLDX-1 inference sidecar, companion to `openral_sim.policies.rldx`._
Materialises a Python 3.10 venv, clones upstream RLDX-1, installs its dependencies (an override path on aarch64), patches in NF4/int8 quantization for the Qwen3-VL backbone (the `BitsAndBytesConfig` kwargs come from OpenRAL Pro via `sidecar_quantization_args`, baked into the boot wrapper), and execs into the inference server. Needed because upstream pins Python ~3.10 and ships a custom model class Transformers doesn't recognise.

- `_LABEL: str` (L44) — `"rldx-sidecar"`, the sentinel/log label for this sidecar's provisioning.
- `_REPO_URL: str` (L46) — Upstream `RLWRLD/RLDX-1` git URL cloned into the venv's source tree.
- `_DEFAULT_HOME: Path` (L48) — `~/.cache/openral/rldx-sidecar`, overridable via `--home`.
- `_AARCH64_OVERRIDE: Path` (L58) — `sidecar_requirements/rldx-aarch64-override.txt`, the torch/torchvision pin override `_install_deps_aarch64` installs under.
- `_NVRTC_OVERRIDE: Path` (L66) — Shared `aarch64-nvrtc-override.txt`, raising nvrtc past the sm_121 cliff.

- `_install_deps(*, source, uv, quantization) -> Path` — `uv sync` in the cloned source tree, then installs `bitsandbytes` when quantizing to NF4/int8. Delegates to `_install_deps_aarch64` on aarch64, where the plain sync can't succeed. (L135)
- `_install_deps_aarch64(*, source, quantization) -> Path` — aarch64 replacement for `uv sync`: provisions the venv with pinned torch/cuda overrides plus the quantization extras, keyed so a corrected pin repairs an existing venv. (L71)
- `_aarch64_extras(quantization) -> list[str]` — the packages installed on top of upstream's own dependency set on aarch64; shared between the install pass and the sentinel spec so they cannot drift. (L119)
- `_make_wrapper(*, work, source, args) -> Path` — Generates the server-launching wrapper script: monkey-patches model loading for NF4/int8/no-op quantization, falls back to `sdpa` attention when flash-attn isn't importable, and hands off to the upstream server entry point. (L171)
- `main() -> int` — argparse entry point (`--model`, `--port`, `--quantization`, `--home`); stamps the sidecar identity record and execs into the sidecar venv so SIGINT reaches the server. (L336)

### `tools/xr1_sidecar.py` + `tools/_xr1_server.py`
_Boot helper + inference server for Xiaomi Robotics XR-1. The launcher provisions its pinned dependency stack and execs the server, which loads the pinned MiBoT checkpoint (NF4 or BF16), recreates the benchmark-specific chat template, and serves `ping/reset/get_action/close` over the shared ZMQ/msgpack wire._
- `main() -> int` (xr1_sidecar.py L123) — parse model/profile/quantization/host/port/home; `--export-dir` persists an NF4 checkpoint and exits, otherwise stamp sidecar identity and `os.execvpe` into `_xr1_server.py`. An `nf4` load first asks OpenRAL Pro for `--quantization-config` (`sidecar_quantization_args`), before the venv build.
- `_NDARRAY_SENTINEL = "__ndarray__"` (_xr1_server.py L17) — Marker key for the msgpack ndarray codec (mirrors `openral_sim.sidecar.encode_ndarray`'s `_NDARRAY_SENTINEL`, re-implemented here because the sidecar venv cannot import `openral_sim`).
- `_STATE_DIM = 60` (_xr1_server.py L18) — XR-1's internal padded state width; `_pad_state` pads any frame/history up to this.
- `_ACTION_DIMS = {"robocasa_mg": 7, "robocasa365": 12, "vlabench_choice": 7}` (_xr1_server.py L19) — Per-benchmark-profile action width the checkpoint processor decodes.
- `main() -> int` (_xr1_server.py L431) — ZMQ REP server loop entry point; loads the pinned checkpoint then answers `ping/reset/get_action/close`.
- `_messages(profile, images, instruction) -> list[dict[str, Any]]` — exact RoboCasa, RoboCasa365-video, or VLABench message layout from upstream revision `7c20088`.
- `_pad_state(state) -> NDArray[np.float32]` — pad one frame or a four-frame history to XR-1's 60-D internal state.
- `_local_snapshot(model) -> str` — resolve a local path or `hf://repo@sha` ref to a local snapshot dir (`snapshot_download`, works offline). transformers 4.57.1's `AutoProcessor` drops `revision` from its config probes, so a repo id + `revision=` reads `main` (offline without a cached `refs/main`: falls back to the bare Qwen2 tokenizer).
- `_require_mibot_processor(processor, model) -> Any` — raise `TypeError` at load when `AutoProcessor` returned anything without `decode_action` (i.e. not the checkpoint's MiBotProcessor), instead of failing the first forward on missing `state`/`action_mask`.
- `class _XR1Policy` — Pinned `AutoModel`/`AutoProcessor` custom-code loader; `none` loads bf16; NF4 builds `BitsAndBytesConfig` from the launcher's `--quantization-config` (OpenRAL Pro, ADR-0123) and exits without it, and `prequantized_nf4` reloads a saved packed checkpoint (the rSkill's int4 variant `weights_uri`) without re-quantizing. `export_pretrained` writes sharded packed safetensors plus quantization metadata.

### `tools/qwen_vlm_sidecar.py` + `tools/_qwen_vlm_server.py`
_Boot helper + server for the Qwen3.5-4B scene-VLM sidecar, companion to `QwenSceneVlm`. Provisions an isolated venv and execs into a ZMQ REQ/REP + msgpack server answering scene questions, run out-of-process for dependency/VRAM isolation. Apache-2.0 model._

- `_DEFAULT_HOME: Path` (L35) — `~/.cache/openral/qwen-vlm-sidecar`, overridable via `--home` / `$OPENRAL_QWEN_VLM_SIDECAR_HOME`.
- `_VENV_ENV: str` (L36) — Env var name for the `--venv` override.
- `_HOME_ENV: str` (L37) — Env var name for the `--home` override.
- `_LOCK: Path` (L54) — Hash-locked pinned deps file the venv is provisioned from.
- `_NVRTC_OVERRIDE: Path` (L63) — aarch64 nvrtc override passed at install time alongside `_LOCK`.
- `ensure_venv(home, *, override=None) -> Path` (L68) — return the sidecar venv python, provisioning + installing pinned deps if absent (sentinel-guarded); honours `$OPENRAL_QWEN_VLM_SIDECAR_VENV`.
- `main() -> int` (L112) — argparse (`--model`, `--host`, `--port`, `--max-side`, `--home`, `--venv`, `--quantization none|nf4`, default `none` = bf16; `nf4` asks OpenRAL Pro for its `--quantization-config`); strips `PYTHONPATH`/`PYTHONHOME` and `os.execvpe`s into `_qwen_vlm_server.py`.
- `_load(model_id) -> (processor, model)` (_qwen_vlm_server.py L77) — splits an `org/repo@rev` pin (not for a local dir) and passes `revision=` to config, processor and model loads; without `--quantization-config` loads an unquantized checkpoint at bf16 (a pre-quantized one exits, needing Pro); with it, dual-path NF4 load: auto-detects a pre-quantized checkpoint (the int4 variant's pack) via its embedded config and loads 4-bit directly, else quantizes at load with serial materialization for 8 GB.
- `_query(processor, model, *, image, question, max_side, max_new_tokens) -> str` (_qwen_vlm_server.py L136) — one scene-question→answer generate via the canonical Qwen-VL recipe (strips the `<think>` trace).
- `main() -> int` (_qwen_vlm_server.py L205) — ZMQ REP loop (`ping`/`query`/`shutdown`) that replies with an error object rather than dying on exception. Validated live against real hardware.

### `tools/ovb_sidecar.py` + `tools/_ovb_server.py`
_Boot helper + server for the Open Vision Banana sidecar, companion to `OpenVisionBananaDetector`. Upstream pins `diffusers==0.39.0` + `transformers==4.57.6`, which the workspace's `transformers>=5` cannot host, so it runs out-of-process over ZMQ. bf16 only (open path, ADR-0123); no checkpoint code executes._

- `_LOCK: Path` (L35) — hash-locked deps (`ovb.lock`, or `ovb-aarch64.lock` on cu130); regenerated from `tools/sidecar_requirements/ovb.in`.
- `ensure_venv(home, *, override=None) -> Path` (L39) — provisions or reuses the sidecar venv from `_LOCK`; honours `$OPENRAL_OVB_SIDECAR_VENV`.
- `main() -> int` (L71) — argparse (`--model`, `--subfolder`, `--base` required; `--host`, `--port`, `--offload none|model|sequential`, `--home`, `--venv`); scrubs the environment, strips `PYTHONPATH`/`PYTHONHOME` and execs `_ovb_server.py`.
- `_split_ref(ref) -> tuple[str, str]` (_ovb_server.py L43) — splits `repo@<sha>`; refuses anything but a full 40-hex commit sha.
- `_load(model, subfolder, base, offload) -> Flux2KleinPipeline` (_ovb_server.py L57) — resolves both pinned snapshots with `snapshot_download` (only the OVB transformer subfolder and the base `_BASE_PATTERNS` components; served from cache under `HF_HUB_OFFLINE=1`), then loads the OVB `Flux2Transformer2DModel` into the base `Flux2KleinPipeline` from disk in bf16 and applies the chosen CPU offload.
- `_generate(pipe, req) -> bytes` (_ovb_server.py L96) — one image-to-image run at the input's own size; returns the painted PNG.
- `main() -> int` (_ovb_server.py L112) — ZMQ REP loop (`ping`/`generate`/`shutdown`); `{"ok": False, "error": ...}` on exception rather than dying.

### `tools/locateanything_sidecar.py` + `tools/_locateanything_server.py`
_Boot helper + server for the `nvidia/LocateAnything-3B` open-vocabulary detector sidecar, companion to `LocateAnythingDetector`. Runs out-of-process over the same ZMQ pattern as `rldx_sidecar` because its pinned transformers version conflicts with the workspace's. No upstream repo to clone — the model is custom-code on the Hub._

- `_DEFAULT_HOME: Path` (L34) — `~/.cache/openral/locateanything-sidecar`.
- `_VENV_ENV: str` (L35) — Env var name for the `--venv` override.
- `_HOME_ENV: str` (L36) — Env var name for the `--home` override.
- `_LOCK: Path` (L51) — Hash-locked pinned deps (`transformers==4.57.1` load-bearing); regenerated via `uv pip compile tools/sidecar_requirements/locateanything.in`.
- `_NVRTC_OVERRIDE: Path` (L60) — aarch64 nvrtc override passed at install time alongside `_LOCK`.
- `ensure_venv(home, *, override=None) -> Path` (L65) — return the sidecar venv python, provisioning + installing pinned deps if absent (sentinel-guarded, keyed on `_LOCK` + `_NVRTC_OVERRIDE`); honours `$OPENRAL_LOCATEANYTHING_SIDECAR_VENV`.
- `main() -> int` (L110) — argparse (`--model` required, `--host`, `--port`, `--max-side`, `--home`, `--venv`, `--quantization none|nf4`, default `none` = bf16); sets `OPENRAL_ALLOW_REMOTE_CODE=1` (the operator opted in by launching this sidecar) and execs into `_locateanything_server.py`.
- `_split_model_ref(model_ref) -> tuple[str, str]` (_locateanything_server.py L47) — Split a `repo@revision` reference into `(repo, revision)`; the revision must be a full 40-hex commit sha (same rule as `openral_sim.policies._policy_loading.is_commit_sha`, which the sidecar venv cannot import).
- `_load(model_ref) -> (processor, model)` (_locateanything_server.py L76) — load of the pinned custom-code checkpoint: bf16 without `--quantization-config` (a pre-quantized checkpoint exits, needing Pro); with it (OpenRAL Pro, ADR-0123) NF4 bitsandbytes, a non-prequantized source taking its `BitsAndBytesConfig` from that config.
- `_detect(processor, model, image, query, *, max_side, mode, max_new_tokens) -> str` (_locateanything_server.py L122) — One detection request → the model's raw generated text; `<ref>`/`<box>` parsing stays in the main-env backend.
- `main() -> int` (_locateanything_server.py L169) — ZMQ REP loop (`ping`/`detect`/`shutdown`); `{"ok": False, "error": ...}` on exception rather than dying.

### `tools/da3_depth_sidecar.py` + `tools/_da3_depth_server.py`
_Boot helper + server for the Depth Anything 3 monocular metric-depth sidecar, companion to `openral_perception_ros`'s depth-provider node. Runs in its own Python 3.12 venv behind a ZMQ REQ/REP + msgpack wire, since the model ships outside transformers; the provider republishes the reply as a depth image for nvblox. Loaded by file path so the deploy launch can autostart it under a plain interpreter._

- `_DEFAULT_HOME: Path` (L55) — default cache dir.
- `_VENV_ENV = "OPENRAL_DA3_DEPTH_SIDECAR_VENV"` (L56) — `--venv` override env var name.
- `_HOME_ENV = "OPENRAL_DA3_DEPTH_SIDECAR_HOME"` (L57) — `--home` override env var name.
- `_REQUIREMENTS = ("depth-anything-3", "pyzmq", "msgpack")` (L63) — x86_64 install set.
- `_NVRTC_OVERRIDE: Path` (L77) — aarch64 nvrtc override file passed at install time.
- `_AARCH64_REQUIREMENTS: tuple[str, ...]` (L80) — upstream's dependency list minus `open3d` / `pycolmap` / `xformers` / `pre-commit`, plus the undeclared `addict` and the repo's `torch==2.9.1` aarch64 pins.
- `_AARCH64_DA3 = "depth-anything-3==0.1.1"` (L107) — installed `--no-deps` after `_AARCH64_REQUIREMENTS` on aarch64.
- `_PYCOLMAP_EAGER_IMPORT = "\nimport pycolmap\n"` (L113) — the anchor statement `_defer_pycolmap_import` rewrites.
- `_PYCOLMAP_LAZY_IMPORT: str` (L114) — the lazy `__getattr__` proxy it rewrites that statement into.
- `ensure_venv(home, *, override=None) -> Path` (L168) — Returns the sidecar venv python, provisioning it if absent. x86_64 installs the plain requirement set; aarch64 substitutes packages with no aarch64 wheel and applies an nvrtc override, load-bearing because the model's JIT-fused op otherwise fails on later requests.
- `_site_packages(py) -> Path` (L133) — the `site-packages` of the venv owning `py`; `SystemExit` if absent.
- `_defer_pycolmap_import(py) -> None` (L141) — aarch64 only: rewrites the installed package's eager `import pycolmap` into a lazy proxy, since that dependency has no aarch64 wheel but is only needed by a code path this sidecar never calls. A deferred import, not a stub — the real error still raises if that path is used.
- `main() -> int` (L222) — argparse (`--model` default `depth-anything/DA3-SMALL`, `--revision` (pinned Hub commit), `--host`, `--port` default 5771, `--process-res` default 504, `--home`, `--venv`); execs into `_da3_depth_server.py`. No JIT/fuser env knobs needed, since the nvrtc override fixes the issue at install time.
- `_load(model_id, revision=None) -> (torch, model)` / `_infer(torch, model, image, process_res) -> (depth, K, latency_ms)` — load DA3 to CUDA in eval mode; one image → metric depth `(H, W)` float32 + 3×3 intrinsics.
- `main() -> int` (_da3_depth_server.py L70) — ZMQ REP loop (`ping`/`depth`/`shutdown`) that replies with an error object rather than dying on a bad frame. Validated live on both an 8 GB Ada GPU and a GB10 aarch64 host.

### `tools/depth_estimator_sidecar.py`
_Manifest-driven entry point for `kind: depth_estimator` rSkills; the deploy launch starts every depth sidecar through it._

- `BACKEND_GROUP = "openral.depth_estimator_backends"` (L29) — entry-point group out-of-tree depth backends register under, keyed by `runtime` value (OpenRAL Pro ships `tensorrt`). The entry point is `(manifest_path, host, port) -> int` and serves the same wire protocol.
- `family_command(manifest_path, host, port) -> list[str]` (L35) — argv for the in-tree `runtime: pytorch` sidecar of the contract's `family` (`da3_depth_sidecar.py` / `depth_pro2_sidecar.py`), with repo + revision from `weights_uri` and, for `da3` only, `process_res` (the Depth Pro 2 launcher takes none).
- `main() -> int` (L67) — `--manifest`, `--host`, `--port`; loads the skill through `rSkill.from_yaml` (license gate: a non-commercial skill needs `OPENRAL_ALLOW_NONCOMMERCIAL=1`), then execs the family sidecar or calls the entry-point backend.

### `tools/depth_pro2_sidecar.py` + `tools/_depth_pro2_server.py`
_Boot helper + server for Apple Depth Pro 2 (`apple/DepthPro2-*`), the same ZMQ REQ/REP + msgpack wire as the DA3 sidecar. Installs `depth_pro_2` from GitHub at a pinned commit into an isolated py3.12 venv; research-only weights, so start it through `depth_estimator_sidecar.py`._

- `DEPTH_PRO2_SHA: str` (L47) — `ml-depth-pro-2` commit the package is installed from.
- `ensure_venv(home, *, override=None) -> Path` (L55) — Returns the sidecar venv python, provisioning it under a file lock if absent (`$OPENRAL_DEPTH_PRO2_SIDECAR_VENV` reuses one).
- `main() -> int` (L90) — Refuses (`SystemExit`) unless `OPENRAL_ALLOW_NONCOMMERCIAL=1` (every Depth Pro 2 checkpoint is research-only, so a directly started launcher hits the same gate as an `apple-amlr` manifest); argparse (`--model` required, `--revision`, `--host`, `--port` default 5772, `--home`, `--venv`); execs into `_depth_pro2_server.py`.
- `main() -> int` (_depth_pro2_server.py L56) — ZMQ REP loop (`ping`/`depth`/`shutdown`); each `depth` request must carry `f_px` (the checkpoint has no field-of-view head) and is inferred on its own (`DepthPro2.infer`, bf16 autocast); replies metres at the input's size with a NaN K, or an error object.

### `tools/internvla_n1_sidecar.py` + `tools/_internvla_n1_server.py`
_Boot helper + server for InternVLA-N1/DualVLN, companion to `openral_sim.policies.internvla_n1`. Runs out-of-process over ZMQ because upstream's pinned transformers version conflicts with the workspace's; provisions a py3.12 venv from an inference-only pin set (a cached venv on another Python is rebuilt) and serves the Qwen2.5-VL-7B S2 planner + NavDP DiT S1 policy, mapping discrete VLN-CE actions to a `BODY_TWIST`._

- `_LABEL = "internvla-n1-sidecar"` (L41) — sidecar identity.
- `_REPO_URL = "https://github.com/InternRobotics/InternNav.git"` (L42) — upstream clone URL.
- `_DEFAULT_HOME: Path` (L46) — cache dir.
- `_PYTHON = "3.12"` (L50) — venv Python version (both arches; validated on x86_64 and Jetson Thor).
- `_venv_python(venv) -> str | None` (L101) — `major.minor` of the interpreter a cached venv was created with, read from its `pyvenv.cfg`; `_install_deps` rebuilds the venv when it differs from `_PYTHON`.
- `_PINNED_DEPS: list[str]` (L61) — Inference-only pin set mirroring upstream, minus flash-attn (sdpa instead); torch 2.9.1 on the `torch_backend()` index (cu130 on aarch64) for aarch64 support, and `diffusers==0.32.2` specifically since a later release changed the architecture the checkpoint was trained against.
- `_DIFFUSION_POLICY_PIN: str` (L87) — Pins `diffusion_policy` to one commit installed with `--no-deps`, since System-1's NavDP imports only `SinusoidalPosEmb` from it.
- `_NVRTC_OVERRIDE: Path` (L96) — aarch64 nvrtc override; without it transformers 4.51's Qwen2.5-VL vision stack's `.prod()` dies past the sm_121 ceiling on every System-2 replan.
- `main() -> int` (L199) — argparse via the shared `build_parser` plus `--revision` (forwarded to the server); the wrapper binds the server to `127.0.0.1`; calls `run_sidecar` with `family="internvla_n1"`, `install_deps=_install_deps`, `make_wrapper=_make_wrapper`.
- `_NDARRAY_SENTINEL = "__ndarray__"` (_internvla_n1_server.py L56) — Marker key for the msgpack ndarray codec (mirrors `openral_sim.sidecar.encode_ndarray`, re-implemented here because the sidecar venv cannot import `openral_sim`).
- `_ACTION_STOP = 0` (_internvla_n1_server.py L61) — Discrete VLN-CE action ids emitted by System-2 (upstream `InternVLAN1AsyncAgent.actions2idx`): STOP.
- `_ACTION_FORWARD = 1` (_internvla_n1_server.py L62) — forward 0.25 m.
- `_ACTION_LEFT = 2` (_internvla_n1_server.py L63) — turn left 15°.
- `_ACTION_RIGHT = 3` (_internvla_n1_server.py L64) — turn right 15°.
- `_ACTION_LOOK_DOWN = 5` (_internvla_n1_server.py L65) — look down (no base motion).
- `_DEFAULT_FORWARD_MPS = 0.25` (_internvla_n1_server.py L70) — forward speed magnitude for `_ACTION_FORWARD`, held for ~1 s of wall time between S2 replans.
- `_DEFAULT_TURN_RADPS = float(np.deg2rad(15.0))` (_internvla_n1_server.py L71) — turn speed magnitude for `_ACTION_LEFT`/`_ACTION_RIGHT`.
- `discrete_action_to_twist(actions, *, forward_mps, turn_radps) -> tuple[float, float, bool]` (_internvla_n1_server.py L74) — Maps a VLN-CE discrete action sequence to `(v_forward, w_yaw, stop)`; only the first action drives motion this step, STOP anywhere latches `stop=True`. Pure/side-effect-free (`tests/unit/test_internvla_n1_action_mapping.py`).
- `main() -> int` (_internvla_n1_server.py L335) — argparse (`--model`, `--revision` (commit sha passed to the model and processor loaders), `--host` (default `127.0.0.1`), `--port`, `--device`, `--quantization`, `--quantization-config` (Pro's `BitsAndBytesConfig` kwargs from the launcher, required for `nf4` / `int8`), `--resize`, `--num-history`, `--plan-step-gap`, `--forward-mps`, `--turn-radps`, `--work-dir`); boots the ZMQ server.

### `tools/lingbot_vla2_sidecar.py` + `tools/_lingbot_vla2_server.py`
_Boot helper + server for LingBot-VLA (v1 and v2), companion to `openral_sim.policies.lingbot_vla2`. v2 (6B Qwen3-VL MoE) is the default; `--variant v1` selects the 4B Qwen2.5-VL dense RoboTwin post-train, which is x86_64-only. Runs out-of-process because upstream pins a torch/kernel stack incompatible with the workspace._

- `_LABEL = "lingbot-sidecar"` (L55) — sidecar identity.
- `_REPO_URL: str` (L56) — upstream `robbyant/lingbot-vla-v2` clone URL.
- `_PINNED_SHA: str` (L59) — pinned v2 commit.
- `_DEFAULT_HOME: Path` (L60) — v2 cache dir.
- `_HOME_ENV: str` (L61) — `--home` override env var name (v2, `OPENRAL_LINGBOT_VLA2_SIDECAR_HOME`).
- `_VENV_ENV: str` (L62) — `--venv` override env var name (v2).
- `_REPO_ENV: str` (L63) — repo-dir override env var name (v2).
- `_REPO_URL_V1: str` (L69) — the v1 (`robbyant/lingbot-vla`) clone URL, driven by `--variant v1`.
- `_PINNED_SHA_V1: str` (L70) — pinned v1 commit.
- `_DEFAULT_HOME_V1: Path` (L71) — v1 cache dir.
- `_HOME_ENV_V1: str` (L72) — `--home` override env var name (v1, `OPENRAL_LINGBOT_VLA_SIDECAR_HOME`); never the v2 one, so the two variants never share a `source/` or `.venv`.
- `_VENV_ENV_V1: str` (L73) — `--venv` override env var name (v1).
- `_REPO_ENV_V1: str` (L74) — repo-dir override env var name (v1).
- `_SERVER: Path` (L76) — path to `_lingbot_vla2_server.py`, the `os.execvpe` target for both variants.
- `_AARCH64_PTXAS: str` (L81) — `nvidia-cuda-nvcc==13.0.88`, installed on aarch64 only so the MoE Triton kernels get a `ptxas` that targets both Thor (`sm_110`) and GB10 (`sm_121`); also part of the aarch64 venv spec, so a CUDA-12.9-ptxas venv is repaired.
- `_TORCH_PIN` (L96) — v2's torch 2.9.1 pin, overridden from upstream's 2.8.0 so the sidecar provisions on aarch64.
- `_TORCHVISION_PIN` (L97) — matching v2 torch-stack pin.
- `_TORCHAUDIO_PIN` (L98) — matching v2 torch-stack pin.
- `_TORCHCODEC_PIN` (L103) — matching v2 torch-stack pin (excluded on aarch64).
- `_TRITON_PIN` (L104) — matching v2 torch-stack pin.
- `_V2_OVERRIDES: tuple[str, ...]` (L105) — the override requirement files applied on top of upstream's v2 lock.
- `_Variant(NamedTuple)` (L323) — one `--variant`'s provisioning record: `url`, `sha`, `home_env`, `default_home`, `repo_env`, `venv_env`, `install` (`None` = `_ensure_venv`'s v2 installer), `qwen_envs`.
- `_VARIANTS: Mapping[str, _Variant]` (L338) — read-only (`MappingProxyType`) `v2` / `v1` records; `main()` reads only the selected one, so neither variant can pick up the other's repo, pin, home or env names.
- `_VARIANT_MARKER = ".lingbot-variant"` (L363) — file in a sidecar home naming the variant that holds it; created with an atomic, exclusive `os.link`.
- `_default_home(variant: str) -> Path` (L366) — the variant's home when `--home` is not given: its own `*_SIDECAR_HOME` override (empty = unset, `~` expanded), else its cache dir. v1 prints a note when only the v2 override is set (it used to read it).
- `_claim_home(home: Path, variant: str, *, mark: bool) -> None` (L384) — refuses (`SystemExit`) a home another variant holds, `--home` included; `main()` checks with `mark=False` before the fetch and claims with `mark=True` once the checkout is verified, so a refused run never claims a home. A no-op when both the repo and venv overrides are set (the home is unused).
- `main() -> int` (L416) — `scrub_environ()` first (no operator API key reaches the fetch, install or server), then argparse (`--model`, `--host`, `--port`, `--home`, `--variant {v1,v2}`, quantization); provisions the matching variant's venv and `os.execvpe`s into the server.
- `_NDARRAY_SENTINEL = "__ndarray__"` (_lingbot_vla2_server.py L49) — Marker key for the msgpack ndarray codec.
- `main(argv: list[str]) -> int` (_lingbot_vla2_server.py L1012) — Resolves the torch-version-dependent CUDA allocator env var from installed-package metadata before CUDA initializes, then serves either the v2 or v1 (`--variant v1`) policy. `--quantization nf4` on CUDA needs a valid `--quantization-config` (Pro's kwargs with `load_in_4bit`), which `lingbot_vla2_sidecar.py` takes from OpenRAL Pro (`sidecar_quantization_args`); a missing, malformed or mismatched config, or no `--pro-quant-module` (the path of Pro's sidecar rewrites file, `sidecar_quantization_args(..., rewrites=True)`), makes the server exit (ADR-0123). `--device cpu` falls back to bf16 and needs neither Pro nor a config.

### `tools/cosmos3_reasoner_sidecar.py`
_Boot helper for the curated NVIDIA Cosmos 3 Edge reasoner model (`OPENRAL_REASONER_MODEL=cosmos3-edge`), companion to `Cosmos3ToolUseClient`. Provisions an isolated venv plus a SHA-pinned transformers overlay, builds a flattened reasoner view for vLLM's loader, and execs into `vllm serve` — its OpenAI-compatible HTTP API is the wire contract the reasoner already speaks. Cosmos 3 weights are commercial-OK, so there is no license guard; forward-pass inference is currently blocked by an upstream bug (see [`docs/reference/cosmos3-edge-reasoner.md`](../reference/cosmos3-edge-reasoner.md))._

- `ensure_venv(home, *, override=None) -> Path` (L109) — Returns the sidecar venv python, provisioning the pinned lock and the SHA-pinned transformers overlay if absent.
- `is_diffusers_reasoner_layout(model_dir) -> bool` (L164) — True when the top-level `model.safetensors.index.json` maps tensors into subfolders (the Edge layout needing a view); Nano/Super (bare top-level shards) return False.
- `materialize_reasoner_view(model_dir, dest) -> Path` (L182) — build a vLLM-loadable flat view: bare-named shard symlinks + a rewritten weight index + tokenizer/config symlinks. Idempotent.
- `resolve_served_model(model, home, *, native_edge=False) -> tuple[str, str | None]` (L265) — Resolves a repo id or local dir to a `vllm serve` target. For the Edge diffusers layout the target depends on the serving vLLM: a native-Edge-aware vLLM serves the snapshot as-is, otherwise the flattened view is required.
- `vllm_has_native_edge_model(py) -> bool` (L230) — Asks the serving venv's own model registry whether it knows the native Edge model class, since the answer differs by platform. Fails closed to the flattened-view path on any error.
- `build_serve_argv(*, vllm_bin, model, host, port, tool_call_parser, max_model_len, gpu_memory_utilization, enforce_eager, served_model_name=None, kv_cache_dtype="auto", max_num_seqs=4, limit_mm_per_prompt=..., kv_cache_memory_bytes=None, extra_args=()) -> list[str]` (L372) — Builds the `vllm serve` argv; `--max-model-len`, `--enforce-eager`, `--gpu-memory-utilization` and fp8 KV cache are the knobs that make an 8 GB card fit, `--kv-cache-memory-bytes` is the one a Jetson needs, and `extra_args` are appended last.
- `serve_defaults(*, tegra) -> dict[str, object]` (L300) — Platform defaults for the four sizing flags: the 8 GB-card values off a Jetson; on one, KV in bytes, utilization 0.15, a 32K window and CUDA graphs. Weights stay BF16.
- `pro_serve_args(*, tegra) -> list[str]` (L336) — Extra `vllm serve` flags from an OpenRAL Pro `cosmos3_serving` module (`openral.pro_modules`), via `load_pro_module`; `[]` when not installed or not importable (logged), `ROSConfigError` when the module has no callable `serve_args`.
- `main() -> int` (L454) — argparse entry point; sets the CUDA allocator config, resolves the served view, and execs into `vllm serve`.

### `tools/behavior_groot_sidecar.py`
_Python 3.10 sidecar for the official 2026 BEHAVIOR-1K GR00T N1.7 checkpoint. Imports the pinned behavior runtime, wraps `Gr00tPolicy` for the R1Pro modality slices, and serves ZMQ `ping/reset/get_action/close`. Supports whole-model NF4 quantization (default) plus dropping the unused Qwen3-VL `lm_head` to fit an 8 GB host._

- `main(argv) -> int` (L395) — Parses checkpoint/task/instruction/control-mode/device/endpoint plus a quantization mode (`nf4` / `int8` also need the adapter's `--quantization-config` from OpenRAL Pro, ADR-0123; refused without it), loads the real checkpoint (CPU-first under NF4/int8), and serves the 23-D action API.
- `_drop_backbone_lm_head(model) -> None` — Replace the Qwen3-VL `lm_head` with `Identity`; the B1K wrapper consumes only `hidden_states[-1]`, so the full-vocab logits projection is dead weight and was the largest single inference allocation.
- `_load_pro_quant(path, *, launcher) -> Any` — Loads OpenRAL Pro's sidecar rewrites file from `--pro-quant-module` with `spec_from_file_location` (this Python 3.10 venv cannot install Pro); exits when it is missing.
- `_quantize(rewrite, model, *, device, config, min_params) -> None` — Whole-model rewrite of large linear layers through Pro (`nf4_linears_in_place`, behaviourally lossless for this checkpoint against a bf16 reference, or `int8_linears_in_place`, higher fidelity but too large to co-reside with OmniGibson on 8 GB), keeping small layers floating, then moves to `device`.

### `tools/behavior_scene_sidecar.py`
_Official OmniGibson evaluator environment sidecar for `scene.id=behavior`. Resolves the configured task instance, exposes the challenge wrapper observation, applies external 23-D actions, and returns success/metrics/sim time over ZMQ._

- `main(argv) -> int` (L222) — Parse task/instance/mode/wrapper/max-steps/endpoint, load the real BEHAVIOR environment, and serve `ping/reset/step/close`.

### `tools/_robometer_quant.py`
_Determinism and meta-load helpers for the Robometer reward scorer. The NF4 shells and the `from_prequantized` install are OpenRAL Pro's (ADR-0123), reached through `openral_rskill.quantization_gate.pro_quantization`. Determinism is forced so a meta pre-quantized load matches a bf16-then-quantize reference bit-for-bit._

- `set_cublas_workspace_env() -> None` (L21) — Pins the cuBLAS workspace BEFORE CUDA initialises (required for determinism).
- `apply_determinism() -> None` (L26) — Forces byte-stable numerics: disables cudnn TF32, forces math SDP (flash/mem-efficient SDP are process-state dependent, math SDP is not).
- `assign_meta_buffers(model, state, device) -> int` (L38) — Assigns any still-meta buffer by hand, since `load_state_dict` skips non-persistent buffers; raises `ROSConfigError` if a meta buffer is missing from the checkpoint.
- `is_prequantized_checkpoint(path) -> bool` (L73) — True if `path` holds a `model.safetensors` with bnb NF4 packed keys.

### `tools/_robometer_scorer.py`
_In-process stateless scorer for the Robometer-4B reward monitor, companion to `RobometerInProcessReward`. Loaded directly by `reward_monitor_node` — no separate process or dedicated venv. Meta-builds lerobot's native reward-model skeleton and drops in either the upstream bf16 shards (open default; processor from the pinned Qwen3-VL-4B-Instruct base) or OpenRAL's NF4 pre-quantized pack (the int4 variant, OpenRAL Pro) with no bf16 spike._

- `_NATIVE_CONFIG_REPO: str` (L59) — `"lerobot/Robometer-4B"`, the HF repo `_native_config` downloads `config.json` from to meta-build the native module skeleton.
- `class Scorer` (L127) — `Scorer(weights, device="cuda", *, quantization="nf4", meta_buffers=True)`: meta-builds the native `RobometerRewardModel` and remaps + loads the NF4 prequant pack (`nf4`) or the upstream bf16 checkpoint (`none`, `_load_full_precision`); a checkpoint of the other kind raises `ROSConfigError`.
  - `__init__(weights, device="cuda", *, quantization="nf4", meta_buffers=True)` (L130) — `meta_buffers=False` builds buffers for real from the modules' own `__init__`: the reference `tests/sim/test_reward_nf4_buffer_equivalence.py` compares the meta load against (issue #304). A meta `original_inv_freq` is seeded with a clone of the pack's `inv_freq`; the reference build raises `ROSConfigError` if a module's own `original_inv_freq` differs from its `inv_freq`.
  - `score(frames_rgb, task, num_bins) -> tuple[list[float], list[float]]` (L322) — Computes per-frame progress/success via the module's logit-decoding path (not the scalar-only `compute_reward`). `num_bins` is accepted for interface parity but unused.

### `tools/build_qwen_vlm_nf4_checkpoint.py`
_Reproducible recipe for the published `OpenRAL/rskill-qwen35_4b-any-general` pre-quantized NF4 checkpoint. Runs in the sidecar venv. Distinct from `quantize_rskill.py`, which writes an `install_prequantized_linears`-loaded pack for the in-process lerobot runtime; this writes a transformers-native `save_pretrained` checkpoint for the isolated VLM sidecar._

- `main() -> int` (L56) — argparse (`--source`, `--out`, required `--quantization-config`: OpenRAL Pro's `BitsAndBytesConfig` kwargs from `sidecar_quantization_args`, ADR-0123); loads the upstream model once, quantizes to NF4, saves the weights + processor, then verifies the checkpoint reloads directly as 4-bit and answers a smoke query.

### `tools/build_gr00t_wbc_leapp.py`
_Builds the GR00T Decoupled WBC (Unitree G1) S0 policy as a LEAPP bundle NVIDIA's isaac_ros_deploy `InferenceController` loads unchanged: one ONNX graph wrapping the two pinned GR00T networks (Walk/Balance, SHA-256-checked, NVIDIA Open Model License — fetched, never vendored) with GR00T's runner logic (86-D obs, 6-frame history and last action as feedback tensors, walk iff ‖cmd‖ > 0.05, `q* = 0.25·a + default`, per-joint kp/kd outputs). Parity: `tests/unit/test_gr00t_wbc_leapp_bundle.py`._

- module const `GR00T_WBC_COMMIT` (L57) — NVlabs/GR00T-WholeBodyControl pin.
- module const `WALK_ONNX` (L60) — `(file, sha256)` of the Walk network.
- module const `BALANCE_ONNX` (L64) — `(file, sha256)` of the Balance network.
- module const `DEFAULT_BUNDLE_DIR` (L70) — `~/.cache/openral/unitree/g1/gr00t_decoupled_wbc`, the policy file's `bundle_dir`.
- module const `MODEL_NAME` (L71) — `gr00t_wbc_g1` (bundle file stem and LEAPP model key).
- module const `JOINTS29` (L74) — the policy's 29-joint observation order (menagerie).
- module const `S0_JOINTS` (L106) — the 15 joints the action commands (legs + waist).
- module const `DEFAULT_ANGLES` (L109) — `g1_gear_wbc.yaml` `default_angles`.
- module const `KPS` (L110) — `g1_gear_wbc.yaml` `kps`.
- module const `KDS` (L111) — `g1_gear_wbc.yaml` `kds`.
- module const `CMD_SCALE` (L112) — `(2, 2, 0.5)`.
- module const `HEIGHT_CMD` (L113) — `0.74`.
- module const `RPY_CMD` (L114) — `(0, 0, 0)`.
- module const `ANG_VEL_SCALE` (L115) — `0.5`.
- module const `DOF_VEL_SCALE` (L116) — `0.05`.
- module const `ACTION_SCALE` (L117) — `0.25`.
- module const `OBS_DIM` (L118) — `86`.
- module const `HISTORY` (L119) — `6` frames.
- module const `WALK_THRESHOLD` (L120) — `0.05`.
- module const `CONTROL_HZ` (L121) — `50.0`.
- `sha256(path) -> str` (L125)
- `verified(path, expected) -> Path` — `ValueError` on a SHA-256 mismatch. (L134)
- `fetch(name_sha, dest_dir) -> Path` — Download one pinned network from the GR00T-WholeBodyControl LFS store and verify it. (L146)
- `build_model(walk, balance) -> onnx.ModelProto` — The wrapper graph (opset 11), `onnx.checker` full-checked. (L187)
- `leapp_config(onnx_name, onnx_sha256) -> dict` — The LEAPP YAML (`models` / `pipeline` with `feedback_flow`, zero-initialised). (L296)
- `build_bundle(walk, balance, out_dir) -> Path` — Verify, write `gr00t_wbc_g1.{onnx,yaml}`, return the YAML path. (L382)
- `main(argv=None) -> int` — CLI: `--walk`, `--balance`, `--out`. (L397)

### `tools/fix_libero_config.py`
_Auto-fix for the stale `~/.libero/config.yaml` pitfall._

Detects and repairs `$LIBERO_CONFIG_PATH/config.yaml` when its absolute paths no longer match the active `libero` package, since the file is written once at first import and never refreshed. Wired into the Justfile ahead of the LIBERO sim recipes; idempotent.

- `_expected_config(libero_pkg_dir) -> dict[str, str]` — Compute the canonical `assets/bddl_files/benchmark_root/datasets/init_states` payload that LIBERO writes on first import. (L31)
- `_parse_yaml_map(text) -> dict[str, str]` — Parse the flat `key: value` map LIBERO writes — no PyYAML dependency. (L47)
- `_render_yaml(payload) -> str` — Render the same flat layout. (L61)
- `_locate_active_libero() -> Path` — `import libero` and return its package directory; raises `RuntimeError` with a clear message when LIBERO is absent (caller treats as no-op). (L66)
- `main() -> int` — argparse entry point; flags `--dry-run`, `--verbose`. Returns 0 when the config matches or after rewriting. (L91)

### `tools/refresh_methods_linenos.py`
_Refreshes the `(LNN)` line citations in the `docs/methods/` inventory; `--check` reports drift or unresolved entries and exits 1; `--coverage` lists undocumented public symbols (wired into `just lint`)._

- `REPO_ROOT` (L40)
- `METHODS_DIR: Path` (L41) — `REPO_ROOT / "docs" / "methods"`.
- `refresh_file(md_path: Path, *, check: bool) -> tuple[int, list[str], dict[Path, set[str]]]` — Rewrite one inventory file's markers; returns the changed-marker count, the unresolved-entry descriptions, and the symbols each source file has an entry for. (L197)
- `coverage_report(documented: dict[Path, set[str]]) -> list[str]` — Public symbols under `python/`, `packages/`, `tools/` (tests, `setup.py`, `conftest.py` excluded) with no inventory entry, one line per file. (L370)
- `main(argv: list[str] | None = None) -> int` (L383) — CLI entry; `--check` / `--coverage` flags.

### `tools/build_robometer_nf4_checkpoint.py`
_Builds the publishable pre-quantized Robometer-4B NF4 checkpoint: loads the upstream bf16 model, quantizes in place, and saves a self-contained directory the scorer can meta-load directly as 4-bit. Uploads to `OpenRAL/rskill-robometer_4b-any-general`._

- `main() -> int` — CLI entry; `--out <dir>` writes the quantized checkpoint directory. (L46)

### `tools/export_act_onnx.py`
_Exports a LeRobot ACT policy to a single whole-model ONNX graph (`ACTPolicy.model`, called as `predict_action_chunk` does). Normalization stays external (checkpoint's `policy_preprocessor.json`/`policy_postprocessor.json` MEAN_STD sidecars); inputs ordered by `config.image_features` plus the checkpoint's declared state dim. Parity checked in `tests/integration/test_act_onnx.py`._

- `export(out_path, repo_id, *, device="cpu", preprocess="host") -> str` — CLI entry (`--repo-id`, `--out`). (L147)

### `tools/export_rtdetr_onnx.py`
_Exports `PekingU/rtdetr_r18vd_coco_o365` to ONNX matching `ObjectsDetector`'s contract: single image input, /255 preprocessing, two 3-D outputs (pre-sigmoid logits + cxcywh-normalised boxes). Run in an isolated `uv run --isolated --no-project` overlay — the project venv's torchvision would shadow it and break the `RTDetrForObjectDetection` import; do not `uv sync` the onnx-export group._

- `export(out_path, model_id="PekingU/rtdetr_r18vd_coco_o365") -> None` — CLI entry (`--out`). (L63)

### `tools/gen_nav2_visual.py`
_Generates `packages/openral_nav2_bringup/config/nav2_visual.yaml` (the Nav2 costmap profile for the visual-SLAM backend — cuVSLAM + nvblox, `static_layer` off the backend-agnostic `/map` OccupancyGrid instead of ray-casting `/scan`) from the base lidar profile `nav2_panda_mobile.yaml`, so the two stay in sync. One-shot; re-run after editing the base config._

- `render(base_text: str) -> str` — The derived visual-SLAM profile text for a base-profile text; pure, so the sync test can diff it against the checked-in file. (L51)
- `main(argv=None) -> int` — Writes the derived profile; `--check` exits 1 when the checked-in copy is stale (run by `just lint`). (L80)

### `tools/gen_ros_topic_graph.py`
_Generates `docs/topics/README.md`, the ROS 2 topic / service / action graph, by statically joining every publisher, subscriber, server and client in `python/`, `packages/`, `tools/` and `cpp/` (tests excluded) on its resolved name, plus launch-file remappings. Pre-commit rewrites the page; `just lint` and the quality workflow run `--check`._

- `prop REPO_ROOT, OUT_PATH, SCAN_ROOTS` (L47–61) — Repo root, the generated page (`docs/topics/README.md`), and the scanned top-level trees (`python`, `packages`, `cpp`, `tools`). The script puts `REPO_ROOT/python/core/src` and `REPO_ROOT/python/observability/src` first on `sys.path` before importing `openral_core` and `openral_observability.failure_bus`, so from a git worktree it reads that worktree's camera-topic kinds and failure-bus sources, not the main checkout's the shared venv resolves.
- `class Endpoint` — One side of a connection: `kind` (topic/service/action), `role`, resolved `name` (or the source expression), `resolved`, canonical `pkg/Type`, and `where` (`path (Class.method)` plus a `[param `x`]` note). (L104)
- `extract_python(files) -> list[Endpoint]` — Endpoints from Python sources; names resolve through literals, f-strings, enclosing-scope and module constants (across `from x import`), class and `self._x` attributes, parameter defaults (a parameter without one stays unresolved), `declare_parameter` defaults, argparse `add_argument(default=...)`, `openral_core.camera_topic(name, kind)` (a non-literal name becomes `{sensor}`) and `openral_observability.failure_bus.topic_for(source)` through the real function (`FailureSource.X` or a member's literal value; anything else becomes `/openral/failure/{source}`); name and type are read positionally or by rclpy's keywords (`topic`/`msg_type`, `srv_name`/`srv_type`, `action_name`/`action_type`). (L454)
- `extract_cpp(files) -> list[Endpoint]` — Endpoints from C++ sources; arguments are split with balanced brackets, both `rclcpp_action::create_server`/`create_client` overloads (node, or the four node interfaces) are handled, and a name resolves from a string literal or a `declare_parameter<T>("x", "default")` variable. (L497)
- `extract_remappings(files) -> list[tuple[str, str, str]]` — `(from, to, launch file)` for every `remappings=` pair. (L563)
- `render(endpoints, remaps) -> str` — The Markdown page: concrete and per-instance (`{placeholder}`) topics, services and actions, unresolved endpoints, remappings. (L595)
- `build() -> str` — Scans the tree and renders the page. (L666)
- `main(argv=None) -> int` — Writes the page; `--check` exits 1 when the checked-in copy is stale. (L674)

### `tools/quantize_lingbot_vla2.py`
_Pre-quantizes LingBot-VLA 2.0's Qwen3-VL backbone to an NF4 pack ahead of time (the sidecar normally does this at load) so deploys download ~7 GB instead of 25.5 GB and skip the per-boot conversion. Runs in the sidecar venv (torch 2.9 / transformers 4.57.3 / bitsandbytes) importing `tools/_lingbot_vla2_server.py`'s helpers (which rewrite through OpenRAL Pro's sidecar file) so the pack matches the runtime shells byte-for-byte. Frugal streaming keeps GPU peak at a few hundred MB and host peak at ~30 GB._

- `main(argv) -> int` — CLI entry (`--ckpt`, `--out`, `--qwen`, required `--quantization-config` and `--pro-quant-module` from OpenRAL Pro, ADR-0123). (L327)

### `tools/quantize_rskill.py`
_Quantize a lerobot policy and upload the result to the HuggingFace Hub. Policy-agnostic counterpart to the in-process fast-path in `openral_sim._quantization`. Loads any lerobot policy via `from_pretrained`, quantizes in place, saves `model.safetensors` + `quantization_metadata.json`, and uploads to a target rSkill repo — the adapter's `load_prequantized_state_for_rskill` detects the metadata sentinel and skips the on-line nf4 conversion on every subsequent launch. Not part of CI — a one-shot Hub-mutating tool gated on `HF_TOKEN`._

- `main() -> int` (L559) — CLI entry; `--repo-id`/`--out-repo-id`/`--quantization`/`--trust-remote-code`; loads, quantizes in place, uploads. The source-config copy refuses a file it would copy that symlinks outside the checkpoint snapshot (or its HF-cache `blobs` dir), so a planted link cannot ride into the upload; skipped weight shards may link to other storage.

### `tools/verify_test_envs.py`
_Verifies selected optional test environments locally: syncs the matching dependency group declared in `tools/test_selection.toml`, runs its selected targets, and fails if any test skips. Hardware and externally-provisioned sidecars are opt-in since this script cannot create physical devices or proprietary simulator installs._

- `REPO_ROOT: Path` (L22) — Repo root, derived from this file's location.
- `CONFIG: Path` (L23) — `tools/test_selection.toml`, the lane config this script drives.
- `PROVISIONED_GROUPS: dict[str, str]` (L25) — Lane name → the sidecar/fork env var (or manual-install note) that provisions it.
- `LANE_EXTRA_GROUPS: dict[str, list[str]]` (L35) — Extra `uv sync --group` names to pull in alongside a lane's own group (`sim` also needs `dataset`).
- `LANE_DEPENDENCY_GROUP: dict[str, str]` (L39) — Lane name → the actual `uv` dependency group when it differs from the lane name (`robocasa-gr1` syncs `robocasa`).
- `MANUAL_INSTALL_GROUPS: frozenset[str] = {"robocasa-gr1", "simpler-env"}` (L43) — Lanes this script cannot provision itself; skipped with a note instead of failing.
- `ONNX_EXPORT: Path` (L44) — Expected `rtdetr-coco-r18/model.onnx` export artifact path, checked before the export-dependent lane runs.
- `SIMPLER_ENV_SPEC: str` (L47) — pip spec for the `simpler-env` git package at a pinned commit (maniskill3 branch); equals `openral_sim._deps._SIMPLER_ENV_GIT_URL`.
- `ROBOCASA_GR1_SHA: str` (L51) — Pinned commit of `ROBOCASA_GR1_REPO`; equals `openral_sim._deps._ROBOCASA_GR1_SHA`.
- `PYREP_SHA: str` (L52) — Pinned commit of `PYREP_REPO`.
- `RLBENCH_SHA: str` (L53) — Pinned commit of `RLBENCH_REPO` (branch `peract`).
- `THREEDDA_SHA: str` (L54) — Pinned commit of `THREEDDA_REPO`.
- `CLIP_SHA: str` (L55) — Pinned commit of `openai/CLIP`.
- `ROBOCASA_GR1_REPO: str` (L56) — Upstream RoboCasa-GR1 tabletop-tasks fork clone URL.
- `ROBOCASA_GR1_DIR: Path = Path.home() / ".cache/openral/test-envs/robocasa-gr1"` (L58) — Fixed checkout directory for the RoboCasa-GR1 clone.
- `LOCATEANYTHING_VENV: Path` (L59) — Expected LocateAnything sidecar venv under `~/.cache/openral`.
- `QWEN_VLM_VENV: Path` (L60) — Expected Qwen-VLM sidecar venv under `~/.cache/openral`.
- `RLBENCH_HOME: Path` (L61) — RLBench sidecar cache root.
- `RLBENCH_VENV: Path` (L62) — RLBench sidecar venv, under `RLBENCH_HOME`.
- `RLBENCH_PYTHON: Path` (L63) — That venv's interpreter.
- `COPPELIASIM_ROOT: Path` (L64) — Expected CoppeliaSim 4.1.0 EDU install directory.
- `COPPELIASIM_ARCHIVE: Path` (L65) — Cached CoppeliaSim download archive.
- `COPPELIASIM_URL: str` (L68) — Upstream CoppeliaSim download URL.
- `POLICY_SRC: Path` (L71) — Shared clone root for policy-adjacent source checkouts (PyRep/RLBench/3D-Diffuser-Actor).
- `PYREP_DIR: Path` (L72) — PyRep checkout dir under `POLICY_SRC`.
- `RLBENCH_DIR: Path` (L73) — RLBench checkout dir under `POLICY_SRC` (distinct from `RLBENCH_HOME`, the sidecar's own cache).
- `THREEDDA_DIR: Path` (L74) — 3D-Diffuser-Actor checkout dir under `POLICY_SRC`.
- `PYREP_REPO: str` (L75) — PyRep upstream repo URL.
- `RLBENCH_REPO: str` (L76) — RLBench upstream repo URL.
- `THREEDDA_REPO: str` (L77) — 3D-Diffuser-Actor upstream repo URL.
- `THREEDDA_INSTRUCTIONS: Path` (L78) — Expected path to the PerAct instructions pickle 3D-Diffuser-Actor needs.
- `main(argv=None) -> int` — CLI entry; drives group sync, provisioning, and `_strict_pytest` per lane. `--junit-xml PATH` (one group) writes pytest's junit report and drops the script's own no-skips rule, leaving the accounting to `tools/lane_report.py` — how the heavy-lanes workflow runs `simpler-env` / `robocasa-gr1`. (L506)

### `tools/wait_for_action_and_signal_palette.py`
_Polls for a ROS 2 action server to appear, then publishes on `/openral/skill_registry_changed` so the reasoner re-seeds its rSkill palette. Needed because a wrapped-ROS rSkill can drop from the palette if its action isn't advertised yet at launch (e.g. Nav2 takes 15-30 s). Exits 0 once published, 1 on timeout._

- `main() -> int` — CLI entry (`--action`, `--timeout-s`). (L101)

### `tools/galaxea_a1_ros1_sidecar.py`
_Galaxea A1 ROS 1 sidecar for `openral_hal.galaxea_a1.GalaxeaA1HAL`; owns roscore, the official serial driver, and the official joint tracker, stopping all three on every exit path. No vendor code is bundled in OpenRAL._

- `JOINT_NAMES = tuple(f"arm_joint{i}" for i in range(1, 7))` (L28) — The six A1 arm joint names, in driver order.
- `JOINT_LIMITS` (L29) — Per-joint `(lower, upper)` radian limits, same order as `JOINT_NAMES`.
- `PROTOCOL_VERSION = 1` (L37) — Wire protocol version for the staged/host command relay.
- `GRIPPER_STATUS_INDEX = len(JOINT_NAMES)` (L38) — Index of the gripper's status code within a 7-element status tuple.
- `MAX_STATUS_MASK = 0xFFFFFFFF` (L39) — Valid uint32 range for a motor status/error code.
- `TRACKER_NODE = "openral_a1_joint_tracker"` (L40) — Name of the official joint tracker process this sidecar starts.
- `STAGED_COMMAND_TOPIC = "/openral/arm_joint_command_staged"` (L41) — Topic the HAL publishes staged joint targets on.
- `HOST_COMMAND_TOPIC = "/arm_joint_command_host"` (L42) — Topic the sidecar forwards accepted commands to on the host driver side.
- `TRACKER_ALLOWED_MODES = (0,)` (L43) — Tracker control-mode values the relay accepts as safe to arm on.
- `HELLO_CEILINGS: dict[str, float]` (L47) — The sidecar's own limits (`max_step` 0.08 rad, `alignment`, `lease`, `state_timeout`, `status_timeout`, `feedback_limit_tolerance`); any local process can reach the loopback port, so `_hello_config` lets a hello tighten them but refuses one that widens any.
- `GRIPPER_STROKE_MM = (0.0, 104.0)` (L55) — Gripper stroke a hello's `gripper_min`/`gripper_max` must stay within.
- `MAX_RECORD_BYTES = 64 * 1024` (L57) — Ceiling on one JSON record, complete or unterminated; a longer one is refused.
- `_take_records(buffer) -> tuple[list[bytes], bytes]` (L653) — Split the newline-framed records off `_serve`'s receive buffer; refuses (`ValueError`) any complete record or unfinished remainder over `MAX_RECORD_BYTES` before anything is parsed.
- `class Stack` (L106) — Owns and tears down the ROS 1 process group in reverse start order.
  - `Stack.start(argv)` (L114) — Launch a child in its own session, tracked for teardown.
  - `Stack.stop()` (L119) — SIGINT every child (reverse order), wait, escalate to SIGKILL on timeout.
- `class Bridge` (L139) — ROS 1 topic relay: buffers joint/gripper/status feedback, gates a staged command through the tracker's activation handshake, and republishes to the host driver.
  - `Bridge.configure(config)` (L184) — Install the validated client contract while keeping motion locked.
  - `Bridge.ready() -> bool` (L387) — Whether joint, gripper and status feedback have all arrived at least once.
  - `Bridge.command_paths_ready() -> bool` (L395) — Whether staged and host command topic consumers/publishers are all connected.
  - `Bridge.relay_state() -> str` (L404) — Current relay state (`LOCKED`/`ARMING`/…).
  - `Bridge.state(config)` (L408) — Assemble the current feedback+relay JSON state, raising `RuntimeError` on stale feedback, a latched fault, or an out-of-limits reading.
  - `Bridge.apply(packet, config, first_joint_command)` (L471) — Validate and forward one command packet (`joint_targets` / gripper) to the host driver after re-checking state and motor status.
- `main() -> int` (L740) — argparse (`--bind`, `--port`, `--serial`, `--startup-timeout-s`); starts roscore + the vendor serial driver + tracker via `Stack`, wires `Bridge`, serves the sidecar's TCP/JSON protocol.

### `tools/joint_state_staleness_probe.py`

- `pct(xs, p) -> float` (L68) — nearest-rank percentile; NaN when empty.
- `build_probe_hal(robot_yaml) -> RosControlHAL` (L76) — builds the robot's real HAL from its manifest via `build_hal(mode="real")` (so it reads at the manifest's `safety.joint_state_staleness_limit_s` on the manifest's joint-state topic); refuses a non-`RosControlHAL` robot (SO-100, ALOHA, Galaxea) with `SystemExit`.
- `run(robot_yaml, duration_s, rate_hz, read_hz, load) -> int` (L103) — publishes synthetic `JointState` at `rate_hz` over real DDS into `RosControlTransport` (production QoS + callback) on one executor, and prints callback inter-arrival gaps, stamp→callback latency, the read-side age `now - last_arrival()` at `read_hz` (default: the manifest's control rate), and how often `hal.read_state()` raised `ROSPerceptionStale` at the manifest's limit. `load=True` adds a GIL-contending thread in the same process.
- `main(argv=None) -> int` (L257) — CLI: `uv run python tools/joint_state_staleness_probe.py --robot robots/<id>/robot.yaml --rate <joint_states Hz> [--duration 60] [--read-hz N] [--load]`. Needs a sourced ROS 2 overlay; uses `ROS_DOMAIN_ID` 77 unless set, so it never touches a live graph.

Backs `safety.joint_state_staleness_limit_s` in a real manifest — the age past which `read_state` (and the runner's waits) refuse to answer. The number must come from a measurement on the deploy host, not a schema default. Thor 2026-09-23 (Fast-DDS): idle gap p99.9 2.6 ms / max 4.6 ms, read-side age max 32 ms; under GIL starvation latency max 43 ms, no gap above 33 ms → `robots/openarm/robot.yaml` declares 0.1 s (three control periods). The other real manifests are unmeasured and marked provisional (Franka / Sawyer 0.2 s, the real HALs' former constructor default).

### `tools/lower_force_observer.py`
_Prints a robot's `force_observer:` manifest block lowered from its MJCF (`openral_safety.dynamics_lowering`), for the kernel's external-torque observer (#373). `uv run python tools/lower_force_observer.py robots/openarm/robot.yaml`; `tests/sim/safety/test_force_observer_lowering.py` fails on drift._

- `main(argv=None) -> int` (L39) — CLI: lower one manifest and print the block (numeric lists inline).

### `tools/force_layer_feasibility.py`
_Force/contact layer (#373) feasibility tools on the MuJoCo OpenArm v2 right arm, fed only what `/joint_states.effort` carries (`joint_actuator_effort`). Analysis only — not on any control path. `uv run python tools/force_layer_feasibility.py probe --force-n 10` / `load-cell --xy 0.40 -0.20`._

- `rated_nm() -> NDArray` (L48) — Right-arm joint 1-7 ratings from `robots/openarm/robot.yaml` `effort_limit`.
- `class RightArm` (L59) — The right arm's DOFs, qpos addresses, actuators, hand body and joint limits in one model.
  - `resolve(m) -> RightArm` (L70) — Resolves them by name; raises if any is missing.
- `heavy_model(path) -> MjModel` (L93) — The estimator's model: +10 % mass and inertia.
- `hw_effort(tau, rated, rng, qd=None) -> NDArray` (L101) — Current-sensed drive corruption: Coulomb (+ viscous when moving; drawn in its band at rest), white noise, 12-bit quantisation.
- `run(force_n, *, hw, seed=0) -> NDArray` (L127) — Momentum-observer episode over free sinusoidal motion with a known push at the hand's CoM over `[3.0, 3.5)` s; `(t, |F_est|)` rows.
- `probe(force_n) -> int` (L182) — Free-motion floor, 1.2x threshold and detection latency, ideal vs hw-like. Measured 2026-10-15: ideal floor 1.7 N; hw-like 8.5 N (10 N detected in 42 ms, 5 N missed).
- `class _Cell` (L204) — The cell scene (`cell.xml`) with IK, arm-on-table contact force, hold/average, static TCP estimate and `cond(J)` helpers.
- `sweep(x, y) -> int` (L300) — The simulated load-cell sweep at table site `(x, y)`; returns 1 if no contact is found or the arm is already in contact before descending. Measured 2026-10-15: at well-conditioned sites (cond(J) 4-6) the hw-like estimate tracks the load cell within ~1-3 N from 2 N to 45 N (resting floor ~3 N); with the elbow on its limit near a singularity (cond(J) 31-112) it reads 27-40 N with no contact.
- `main(argv=None) -> int` (L341) — CLI: `probe [--force-n N]` or `load-cell [--xy X Y]`.

### `tools/export_reasoner_models.py`
_Exports `openral_core.reasoner_model_options()` (the curated `REASONER_MODELS` with the keys each runs on) for openral.com's Account → Settings model drop-down. `.github/workflows/reasoner-models.yml` writes it to the website's `server/reasoner-models.json`. `python tools/export_reasoner_models.py > reasoner-models.json`._

- `export() -> list[dict[str, Any]]` (L22) — `[{id, label, needs, keys}]` in registry order; `keys` are the API-key variables the website asks for, any one enough (`[]` for an on-robot model), `needs` the first; providers the website has no key for are left out.

### `tools/pin_robot_ui.py`
_Pins the dashboard's robot console to one prebuilt build by sha256 (ADR-0129, ADR-0131); the console's release workflow (its source is not in this repo) runs it and opens the pin bump here as a PR. CLI: `python3 tools/pin_robot_ui.py <tag> <url> <sha256> <size>`._

- `UI_ASSETS: Path` (L17) — Default `ui_assets.py` it rewrites.
- `pin(text, version, url, sha256, size) -> str` (L25) — `ui_assets.py` source with `ROBOT_UI` set to the given build.
- `main(argv) -> int` (L53) — CLI: rewrites `ui_assets.py` in place.

### `tools/make_metal_isaac_usd.py`
_Writes the USD assets of the two MakerMods Metal Isaac example scenes (`scenes/sim/isaac_makermods_metal_{pen_holder,pick_place}.yaml`) from the MuJoCo twins' `MetalPenHolderOptions` / `MetalPickPlaceOptions` defaults: every size, pose, mass, friction and colour, the cup's `holder_visual_mesh` / `holder_collider_boxes`, the twins' clutter props. Bakes tiled textures to one image (Isaac 6.1 RTX ignores `wrap: repeat`). `python tools/make_metal_isaac_usd.py`._

- `PEN_DIR: Path` (L62) — `scenes/sim/assets/makermods_metal_pen_holder`.
- `CUBE_DIR: Path` (L63) — `scenes/sim/assets/makermods_metal_pick_place`.
- `linear(c) -> float` (L69) — One sRGB channel as the linear value `UsdPreviewSurface` expects.
- `bake_tiled(src, size_m, tile_m) -> Image` (L89) — `src` tiled over a surface of `size_m` (x, y) at `tile_m` per tile, in one image (columns along +y).
- `pen_holder_usda(o) -> str` (L301) — The cup: hidden box colliders and its holed visual mesh (64-cell wall grid, under the 2 MB file limit).
- `pen_usda(o) -> str` (L340) — The marker: hidden square-section collider, glossy barrel, printed sleeve.
- `pen_table_usda(o) -> str` (L357) — Desk (baked wood), riser shelf (the real board), wall, floor, clutter: the scene's environment.
- `cube_usda(o) -> str` (L401) — The 25 mm orange cube.
- `marker_usda(o) -> str` (L409) — The target sticker, visual only.
- `cube_table_usda(o) -> str` (L428) — Desk, wall, floor, the wall pipes: the scene's environment.
- `main() -> None` (L455) — Writes both asset folders (USDA + baked textures).

### `tools/render_rizon_dual_urdf.py`
_Renders `robots/rizon_dual/rizon_dual.urdf` from `packages/openral_hal_rizon/urdf/rizon_dual.urdf.xacro` (`ros2_control:=false`, the committed mounting) — the only way to regenerate it. Needs `xacro` and the pinned `flexiv_description` on the ament path; standard library only._

- `HERE` (L33) — This package's directory.
- `REPO` (L32) — The repo root.
- `XACRO` (L34) — `urdf/rizon_dual.urdf.xacro`.
- `MOUNTING` (L35) — `config/rizon_dual_mounting.yaml`, the committed mounting.
- `OUT` (L36) — `robots/rizon_dual/rizon_dual.urdf`.
- `HEADER` (L38) — The provenance comment the committed URDF opens with.
- `portable(xacro_xml) -> str` (L49) — Over plain xacro output: `package://flexiv_description/` mesh refs → `rd:rizon4_description:`, each link's bare `origin`/`mass`/`inertia` wrapped in `<inertial>` (upstream `get_inertias` emits them unwrapped), the header prepended.
- `render() -> str` (L62) — Runs `xacro` and `portable` on its output.
- `main() -> int` (L73) — Writes the committed URDF, or `--check` exits 1 when it would change (reproduced byte-for-byte on q5090, 2026-11-19).

### `tools/migrate_rskill_variants.py`
_One-off ADR-0139 migration to dtype-free rSkill ids, in three stages: `plan` (read the in-tree manifests, write the rename/restructure/retire plan), `rewrite-tree` (apply it to the tree, idempotent), `hub` (rename the Hub repos with `HfApi.move_repo`, dry run unless `--apply`)._

- `REPO_ROOT` (L45) — The repository root, from the script's own path.
- `PLAN_PATH` (L46) — `tools/rskill_id_migration.json`, the plan the later stages read.
- `RETIRE` (L50) — Retired rSkill id → its successor (the LingBot-VLA 2 sidecar duplicate, decided 2026-12-01).
- `cmd_plan() -> None` (L80) — Writes `PLAN_PATH` from the current (legacy) tree.
- `cmd_rewrite_tree() -> None` (L241) — Removes retired rSkills, renames ids and id-named folders across the tree, restructures load-time quantized manifests and pre-quantized packs into a default plus a variant.
- `cmd_hub(apply: bool) -> None` (L287) — Renames each Hub repo (history kept, the old id redirects); prints what it would do unless `apply`.
- `main() -> None` (L329) — CLI entry: `plan` / `rewrite-tree` / `hub [--apply]`.
