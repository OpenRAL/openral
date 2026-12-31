#!/usr/bin/env bash
# The live-ROS test suite (`OPENRAL_TEST_ROS_LIVE=1`) — one list, two callers.
#
# `just test-ros-live` and the `docker-build` workflow's "Live ROS tests" step
# both exec this file, so the list can't drift between dev and CI. Add a
# live-ROS test here and nowhere else.
#
# Needs a real `rclpy`, a real DDS graph, and the colcon-built `openral_msgs` /
# `openral_reasoner_ros` / `openral_prompt_router` overlay. No GPU — free-VRAM
# reads are pinned at the `nvidia-smi` process boundary.
#
#   dev host:  source /opt/ros/jazzy/setup.bash && just ros2-build \
#              && source install/setup.bash && just test-ros-live
#   CI:        inside `openral:x86`, which bakes all of the above.
#
# NOT in TARGETS: tests/unit/test_gstreamer_perception_tee.py — needs
# PyGObject, which the open deploy image doesn't ship since GStreamer is
# OpenRAL Pro; `just test` picks it up on a dev host with the `gstreamer`
# extra.
#
# `python` resolves to the workspace venv: `just` runs this under `uv run`,
# and the image puts /workspace/.venv/bin first on PATH.

set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

TARGETS=(
    tests/integration/test_reasoner_node_end_to_end.py
    tests/integration/test_reasoner_dispatch_robustness.py
    tests/integration/test_reasoner_async_llm.py
    # #620: a safety latch, a skill result and an abort each reach the LLM as one tick.
    tests/integration/test_reasoner_event_ticks_live.py
    tests/integration/test_reasoner_operator_hold_live.py
    # A real robot never acts on its start prompt without a fresh word: every kind and order.
    tests/integration/test_startup_prompt_live.py
    # A real robot's runner refuses every goal until a live, unstopped kernel is heard.
    tests/integration/test_runner_needs_kernel_live.py
    # A launch that hangs with every pipe full: a press and a violation still stop the robot.
    tests/integration/test_full_pipe_live.py
    # `kill -9` of the launch: the kernel stops the robot; a normal end leaves no stop behind.
    tests/integration/test_orphaned_kernel_live.py
    tests/integration/test_parameters_fixed_after_configure_live.py
    # The multi-threaded nodes do not busy-loop under Fast DDS either.
    tests/integration/test_multi_threaded_executor_live.py
    tests/integration/test_reasoner_vram_pair_refusal.py
    tests/integration/test_reasoner_vram_eviction.py
    tests/integration/test_reasoner_palette_primes_vram_gate.py
    tests/integration/test_reasoner_emits_robot_manifest.py
    tests/integration/test_reasoner_palette_preserves_detector_coverage.py
    # Configured lifecycle peers reach the palette without a skill seed.
    tests/integration/test_reasoner_lifecycle_peers_without_seed.py
    # #824: the reasoner leaving the graph reaches the dashboard as a stop.
    tests/integration/test_reasoner_stop_reaches_dashboard.py
    # A repeated id-only deactivate is refused; the lifecycle node keeps serving.
    tests/integration/test_lifecycle_unavailable_transition_live.py
    # The E-stop sources and the supervisor refuse it too and keep braking.
    tests/integration/test_safety_lifecycle_unavailable_transition_live.py
    # A blank query_task_progress task is the active mission task; stale replies drop.
    tests/integration/test_reasoner_task_progress_live.py
    # A completes_task_on_success action settles its task; a stale result does not.
    tests/integration/test_reasoner_action_completes_task_live.py
    # #494: OPENRAL_REASONER_MAX_SKILL_TOOLS reaches ReasonerCore through on_configure;
    # a real tick offers the fake LLM only the top-k skills of the seeded franka palette.
    tests/integration/test_reasoner_skill_cap_live.py
    tests/integration/test_critic_producer_node.py
    # The scene-VLM node ends the sidecar its warm-up spawned (fake sidecar, no GPU).
    tests/integration/test_scene_vlm_node_teardown_live.py
    # A completion check that raises does not end the check worker thread.
    tests/integration/test_completion_check_worker_live.py
    # Declaration-scoped place-approach allowance against the real
    # safety_kernel_node; needs the colcon kernel binary + openral_msgs
    # overlay, which only this image has.
    tests/integration/test_safety_kernel_place_allowance_band.py
    # The real robot_state_publisher fed the HAL's URDF-unit joint states (`urdf_joint_map`).
    tests/integration/test_rsp_urdf_units_live.py
    # ADR-0098: same rig with the declared target's geometry shipped, run at
    # the DEPLOYED margin -- the collision gtests run at margin 0, where
    # gating at `margin` vs at the surface is algebraically identical.
    tests/integration/test_safety_kernel_place_target_geometry.py
    # Grasp-target exemption on the REAL OpenArm collision model at the real
    # cell's 20 mm margin -- every fail-closed row, plus the default-off kernel.
    tests/integration/test_safety_kernel_grasp_target_band.py
    # ADR-0102 slot rows on the real OpenArm model: a row's uncommanded joints
    # are checked at their measured pose, never the zero padding.
    tests/integration/test_safety_kernel_slot_row_measured_fill.py
    # A one-arm dual-Rizon slot row passes the position check only with in-limit padding.
    tests/integration/test_safety_kernel_rizon_slot_padding.py
    # Issue #356: the torso is in the OpenArm model; a hand folded into the
    # shoulder block is refused as a self hit naming openarm_body_link0, and
    # the rest pose (pedestals inside the torso, SRDF-exempt) is accepted.
    tests/integration/test_safety_kernel_openarm_torso.py
    tests/integration/test_safety_kernel_openamrobot_v2_body.py
    # A 16-D OpenArm slot tick on OpenAMRobot reaches the reasoner palette's state subset.
    tests/integration/test_reasoner_palette_slot_state_subset.py
    # No navigation tool on a real base whose twist skips the kernel.
    tests/integration/test_reasoner_palette_base_motion.py
    # #499 / hazard-log Entry 077: the Metal manifests' folded poses stop the real kernel.
    tests/integration/test_safety_kernel_makermods_metal.py
    # Issue #373: the real kernel's external-torque observer on the MuJoCo OpenArm
    # (lowered force_observer model): no stop in free motion, a stop on a push
    # and on a deliberate arm/box collision. Needs mujoco in the venv.
    tests/integration/test_safety_kernel_force_observer_openarm.py
    tests/integration/test_sim_sensor_bridge_tf_guard.py
    # DeployRuntime.estimated_depth_camera: the real depth provider in metric
    # mode against a fake DA3 sidecar at its ZMQ boundary (no GPU).
    tests/integration/test_estimated_depth_provider_live.py
    tests/integration/test_hal_sigint_teardown_live.py
    # The kernel hangs or dies, or the twist relay does: the base stops by itself.
    tests/integration/test_silent_kernel_live.py
    # A signal ends the HAL process of a base: the platform still gets the zero twist.
    tests/integration/test_platform_base_exit_live.py
    # The same on an SO-100: the disconnect finishes, or the torque watcher cuts the torque.
    tests/integration/test_hal_exit_live.py
    # Defense-in-depth E-stop, on a real three-process graph: the in-band
    # safety node is SIGKILLed mid chunk-stream and /openral/estop still fires,
    # from a different process, with the structured KIND_TIMEOUT trigger. Needs
    # the colcon overlay for openral_safety / openral_safety_watchdog /
    # openral_human_estop executables, so only this image can run it.
    tests/integration/test_estop_watchdog_graph_live.py
    # ADR-0140: a stop sent before the kernel runs is repeated until it latches, on both RMWs.
    tests/integration/test_estop_repeats_until_confirmed_live.py
    # The stop adapter printed in openral_human_estop's README, two of its messages lost.
    tests/integration/test_human_estop_adapter_live.py
    # The same with an output that nobody reads (a frozen `ros2 launch`).
    tests/integration/test_unread_output_stop_sources_live.py
    # A deadman that a signal ends while a goal runs stops the robot first.
    tests/integration/test_deadman_ends_during_a_goal_live.py
    # A navigation goal whose runner dies or hangs is stopped within seconds.
    tests/integration/test_result_only_runner_silent_live.py
    # An interrupted `openral jog start` leaves no session open: signal pairs, the real kernel.
    tests/integration/test_jog_start_interrupted_live.py
    # One reset frees kernel, HAL and runner after a stop whose copies the kernel missed.
    tests/integration/test_stop_counts_meet_live.py
    # A real deploy that a crash ended starts stopped the next time; one ended by Ctrl+C is free.
    tests/integration/test_unplanned_end_live.py
    # A real start that comes up stopped powers no arm before the reset; one reset frees it.
    tests/integration/test_start_waits_for_reset_live.py
    # A stop goes out when ROS has no log folder and the disk is full.
    tests/integration/test_stop_without_a_log_folder_live.py
    # A host-only robot is bound to loopback: closed to the network, open to every stop.
    tests/integration/test_host_only_graph_live.py
    # ... and to the other robots of its scene on this computer (needs the octomap bridge).
    tests/integration/test_scene_peers_bound_live.py
    tests/integration/test_safety_status_latched_topic.py
    tests/integration/test_perception_overlay_live_topic.py
    # ADR-0097 place-witness attachment barrier. A bumped revision on an
    # unchanged payload must release the deferred action_applied tick; when it
    # did not, a SUCCESSFUL place aborted its own goal 8 s later.
    tests/integration/test_hal_attachment_barrier_live.py
    # A MoveIt or gripper-only row reaches the SO-101 HAL completed upstream of the kernel.
    tests/integration/test_partial_rows_reach_the_so101.py
    # The vision attachment leg heartbeats its set only while every gripper's
    # jaw-position channel is live, and its revision survives a re-activate.
    tests/integration/test_vision_attachment_heartbeat_live.py
    # Grasp masks back-project in the depth header's optical frame through the
    # driver's CameraInfo, never the manifest's body frame or nominal K.
    tests/integration/test_vision_attachment_optical_frame_live.py
    # A released payload stays a checked attached record, frozen in the base frame, until
    # the jaws are clear; the real kernel accepts the retreat only while it is published.
    tests/integration/test_vision_attachment_release_window_live.py
    # The pre-grasp target leg measures the declared target's region from the
    # search box, the voxel map and a SegmentInView mask; freezes it under a TTL
    # on a lost view, refuses two candidates, dies with the declaration.
    tests/integration/test_grasp_target_leg_live.py
    # Issue #353: a close that ends without an ATTACH publishes one KIND_GRASP_OUTCOME
    # miss on /openral/failure/hal (FAIL when declared, WARN when not), the recovery
    # ATTACH one INFO attach, a first-try ATTACH nothing.
    tests/integration/test_grasp_outcome_live.py
    # Megabyte best-effort clouds cross the real robot_self_filter (both lossy hops)
    # under the deploy's Fast DDS large-data profile: >= 95 % delivered, publish()
    # non-blocking. Forces rmw_fastrtps_cpp (the image defaults to Cyclone).
    tests/integration/test_large_cloud_transport_live.py
    # The real place producer leg measures the surface under the carried payload
    # in the voxel map (no fixture, no named target), declares it with a slab
    # region, attests the map_support_proximity witness, and retracts within the
    # freeze TTL on a silent grid; through a real aggregator into a real safety
    # kernel (needs the colcon kernel + openral_msgs overlay).
    tests/integration/test_place_target_leg_live.py
    # Set-down then release on a measured surface against the real kernel: the
    # retreat is accepted only with the map_support_proximity witness.
    tests/integration/test_place_target_release_live.py
    # Every scene vision_attachment_* param the deploy forwards is declared by the
    # real HAL node and reaches the grasp trigger (rclpy drops undeclared names).
    tests/integration/test_vision_attachment_hal_params_live.py
    # A reasoner-named grasp target grounds from a live lifted detection into a
    # search box on the goal's declaration (never a region); refusals send no goal.
    tests/integration/test_reasoner_grounded_targets_live.py
    # The sim producer measures a dispatched grasp declaration's target box and
    # rides it on every attachment envelope, revision unchanged, until retracted.
    tests/integration/test_sim_bridge_grasp_declaration_live.py
    # Grasp-target control pair on a MuJoCo twin: real kernel (20 mm margin,
    # grasp_allowance_enabled), World State node, SimSensorBridge producer.
    tests/sim/test_gripper_twin_hal_mujoco_grasp_pair.py
    # A world-voxel stop names its cell only as an index; the grid that index
    # addresses arrives on a different topic, and until joined the record
    # can't look at the map -- how the 2026-08-22 round adjudicated two stops
    # on ground truth that never examined the cell.
    tests/integration/test_estop_voxel_backing_live.py
    tests/integration/test_segment_in_view_service.py
    # `openral estop reset` clears the kernel, then the runner; a latched
    # goal rejection logs a WARNING naming the recovery.
    tests/integration/test_estop_cli_stop_live.py
    tests/integration/test_estop_reset_cli_live.py
    # A node that nobody woke ends with its ROS context.
    tests/integration/test_first_signal_ends_a_node_live.py
    # Our own stop tests, started from a robot's shell, reach nothing on that robot's domain.
    tests/integration/test_a_stop_test_stays_off_the_robot_live.py
    # Issue #557: `openral prompt` / `estop reset --robot ID` reach a real deploy's
    # per-robot ROS domain from a terminal that exported nothing.
    tests/integration/test_operator_cli_robot_domain_live.py
    # Issue #664: under the deploy Fast DDS profile, sims on adjacent ROS domains do not merge.
    tests/integration/test_adjacent_domain_isolation_live.py
    # Cyclone with OpenRAL's settings: 40 nodes and an `openral estop reset` fit on one computer,
    # and nodes that lost each other meet again within a second.
    tests/integration/test_cyclone_rediscovery_live.py
    # ADR-0130: each SROS2 enclave gets exactly its surfaces under Enforce; keyless participants are shut out.
    tests/integration/test_sros2_enclaves_live.py
    # ADR-0130: every E-STOP source still latches the real kernel under Enforce.
    tests/integration/test_sros2_estop_sources_live.py
    # Opt-in /cmd_vel relay for body_twist robots without base_joints: real
    # relay + real kernel booted from r1pro -- chunk content, one stale zero,
    # over-speed veto, and refusal of a base_joints manifest.
    tests/integration/test_twist_to_action_relay_live.py
    # Issue #883: a slow sim depth cast runs off the executor thread, so the
    # OpenArm MuJoCo twin's /joint_states stays fresh beside it.
    tests/integration/test_sim_depth_cast_never_starves_proprio_live.py
    # Under tests/unit/ -- pure constant contract, no graph -- but reads
    # numbers off the colcon-generated openral_msgs, so it importorskips
    # everywhere but this image. Pins the SafetyStatus/FailureTrigger KIND_*
    # redeclaration that decides which fault a dashboard renders for a real
    # safety stop.
    tests/unit/test_safety_status_msg.py
    # Same reasoning: no graph, but importing
    # tools/_nav2_costmap_silhouette_probe.py needs the colcon overlay. Pins
    # the counting rule for issue #108's payload half -- it compared
    # primitives placed against objects declared, so more than one primitive
    # per payload could never satisfy it. A live baguette carry measures 16
    # primitives on one object, which is why every scene run to date reported
    # it unmeasured.
    tests/unit/test_nav2_costmap_probe_payload_count.py
    # Pins the generated FailureTrigger constants against the plain-int copy
    # in openral_observability.failure_bus, both directions -- the leg a
    # ROS-free caller reads, which silently missed KIND_COLLISION for the
    # whole life of the collision stack.
    tests/unit/test_failure_bus_idl_mirror.py
    # ROS_DISTRO-gated rather than OPENRAL_TEST_ROS_LIVE-gated: needs the
    # colcon openral_msgs overlay only this image has -- without this entry a
    # deadline-abort semantics change shipped with a stale success assertion
    # nobody could see; caught on a dev host with the overlay sourced. Baked
    # in via `COPY packages/`, so PR builds run the PR's version. NOTE: keep
    # comments in this array free of close-parens -- the guard test parses
    # the block with a non-greedy regex.
    packages/openral_rskill_ros/test/test_rskill_runner_node.py
    # Same reasoning: ROS_DISTRO-gated, and its ExecuteRskill.Result
    # failure_kind assertions read the colcon-generated constants, so only
    # this image can run them.
    packages/openral_rskill_ros/test/test_rskill_runner_failure_reason.py
    # ADR-0097 place-declaration goal lifecycle; same overlay requirement.
    # Pins safety-relevant transitions -- retract on end / cancel / E-stop /
    # executor-escape -- so they must run on CI, not only a dev host.
    packages/openral_rskill_ros/test/test_place_declaration_lifecycle.py
    # Builds a real LaunchDescription, needs ROS `launch`, skips the
    # plain-pytest lane -- ran on NO CI surface until a diff first selected
    # this package, sitting latently broken. Pins the MCAP recorder's scope:
    # asserts /openral/estop, /openral/safe_action, and other actuation
    # topics are NOT reachable through the Bucket-1 record patterns.
    packages/openral_foxglove_bringup/test/test_record_launch.py
    # The root conftest's guard: no ROS node of one file reaches the next in this process.
    tests/unit/test_ros_node_leak_guard.py
)

# Files that need rclpy, the colcon overlay, or the live gate and ran on NO CI
# surface until the 2026-10-15 sweep -- the safety-kernel twin and
# synthetic-collision suites, the ROS-gated integration tests, the
# packages/*/test node suites that test-ros2 runs only on dispatch, and the
# tests/unit files that skip without ROS. Each runs in its OWN pytest process:
# the packages/*/test suites own rclpy init/shutdown per module, and sharing
# one interpreter with the block above cascades into failures. MUJOCO_GL
# (default egl): the camera-rendering twins need a GL context. On a GPU-less
# host MuJoCo's EGL backend finds no device, so the docker-build step sets
# MUJOCO_GL=osmesa (the image ships libosmesa6). A ROS-gated file that cannot run
# here is named with its reason in tests/unit/test_ros_live_targets.py, NOT_IN_THE_LIVE_SUITE.
ISOLATED_TARGETS=(
    # Builds the patched OpenArm driver from its pinned sources: the arms hold still at start.
    tests/integration/test_openarm_holds_on_activate.py
    # Starts processes with a real SROS2 keystore and looks for them; no node.
    tests/unit/test_operator_cli_robot_scope.py
    # A deploy's domain and SROS2 keystore checks, against a real keystore.
    tests/unit/test_dds_scope_guard.py
    # The OpenArm HAL drives a real controller_manager over ros2_control's mock hardware.
    tests/sim/test_openarm_hal_ros2_control.py
    # Both assert on who publishes a shared topic (/openral/attachment_state
    # publisher count; the camera mount on /tf_static), so a node an earlier
    # test in the shared interpreter left behind fails them (docker-build
    # 2026-10-25: "assert 1 == 0" publishers, "no zed_camera_link -> optical").
    # MuJoCo twins: rendered under MUJOCO_GL (see above).
    tests/integration/test_sim_depth_registered_colour_live.py
    # Asserts /openral/policy_state has NO publisher before it adds one; a HAL an
    # earlier test left behind would admit the skill early (#474).
    tests/integration/test_reasoner_palette_policy_state_gate.py
    # #787: a retired rSkill survives every re-seed; it adds and removes the
    # /openral/policy_state publisher too, so the same isolation applies.
    tests/integration/test_reasoner_retired_rskills.py
    # Every MuJoCo twin heartbeats a fresh, empty attachment set, not only the
    # HALs with attach mechanics (kernel fails closed on an unstamped set).
    tests/integration/test_sim_sensor_bridge_attachment_heartbeat.py
    packages/openral_foxglove_bringup/test/test_bucket2_markers.py
    packages/openral_foxglove_bringup/test/test_foxglove_launch.py
    packages/openral_foxglove_bringup/test/test_layout.py
    packages/openral_hal_node/test/test_lifecycle_estop_real_adapters.py
    packages/openral_hal_node/test/test_lifecycle_estop_safety.py
    packages/openral_hal_node/test/test_lifecycle_estop_while_inactive.py
    packages/openral_hal_node/test/test_lifecycle_node.py
    packages/openral_hal_node/test/test_lifecycle_slot_group_stop_boundary.py
    packages/openral_hal_node/test/test_mobile_base_helpers.py
    packages/openral_hal_node/test/test_real_hal_spans.py
    packages/openral_human_estop/test/test_forwarder_node.py
    packages/openral_human_estop/test/test_forwarder_node_sigint_shape.py
    packages/openral_compliance/test/test_recorder_node.py
    packages/openral_nav2_bringup/test/test_nav2_launch.py
    packages/openral_nav2_bringup/test/test_payload_scan_filter.py
    packages/openral_perception_ros/test/test_ros_image_detector_node_sigint_shape.py
    packages/openral_prompt_router/test/test_prompt_router_node.py
    packages/openral_prompt_router/test/test_prompt_router_node_sigint_shape.py
    packages/openral_reasoner_ros/test/test_reasoner_node.py
    packages/openral_reasoner_ros/test/test_reasoner_node_sigint_shape.py
    packages/openral_rskill_ros/test/test_deploy_e2e_autostart.py
    # #793: a scene carrier on a robot modelled from its MJCF. Composes the real
    # launch and configures the real kernel node on the composed parameters.
    packages/openral_rskill_ros/test/test_deploy_e2e_carrier_mjcf_model.py
    packages/openral_rskill_ros/test/test_deploy_e2e_base_motion.py
    packages/openral_rskill_ros/test/test_deploy_e2e_clock_domain.py
    packages/openral_rskill_ros/test/test_deploy_e2e_detector_available.py
    packages/openral_rskill_ros/test/test_deploy_e2e_estop_sources.py
    packages/openral_rskill_ros/test/test_deploy_e2e_end_record.py
    packages/openral_rskill_ros/test/test_deploy_e2e_joint_states_topic.py
    packages/openral_rskill_ros/test/test_deploy_e2e_octomap_frames.py
    # #793: a peer's scene carrier reaches the composed peer_voxels node.
    packages/openral_rskill_ros/test/test_deploy_e2e_peer_carrier.py
    packages/openral_rskill_ros/test/test_deploy_e2e_prompt_router_autostart.py
    packages/openral_rskill_ros/test/test_deploy_e2e_scene_sensor_mounts.py
    packages/openral_rskill_ros/test/test_deploy_e2e_visual_slam.py
    packages/openral_rskill_ros/test/test_deploy_rig_values_reach_nodes.py
    packages/openral_rskill_ros/test/test_grasp_declaration_lifecycle.py
    packages/openral_rskill_ros/test/test_kernel_params_no_empty_lists.py
    packages/openral_rskill_ros/test/test_no_dashboard_otlp_env.py
    packages/openral_rskill_ros/test/test_openarm_real_world_voxels_scene.py
    packages/openral_rskill_ros/test/test_rskill_runner_node_sigint_shape.py
    packages/openral_rskill_ros/test/test_rskill_runner_shutdown_publish.py
    packages/openral_rskill_ros/test/test_runtime_node_prewarm_shape.py
    packages/openral_rskill_ros/test/test_runtime_node_sigint_shape.py
    packages/openral_rskill_ros/test/test_world_state_executor.py
    packages/openral_safety/test/test_lowering_regression.py
    packages/openral_safety/test/test_supervisor_node.py
    packages/openral_safety/test/test_urdf_lowering_always_colliding.py
    packages/openral_safety/test/test_urdf_lowering_fk.py
    packages/openral_safety/test/test_urdf_lowering_geometry.py
    packages/openral_safety/test/test_urdf_lowering_lower_robot.py
    packages/openral_safety/test/test_urdf_lowering_sampling.py
    packages/openral_safety_watchdog/test/test_deadman_watchdog.py
    packages/openral_safety_watchdog/test/test_deadman_watchdog_node_sigint_shape.py
    packages/openral_safety_watchdog/test/test_hardware_estop_node.py
    packages/openral_safety_watchdog/test/test_hardware_estop_node_sigint_shape.py
    packages/openral_safety_watchdog/test/test_stop_repeater.py
    packages/openral_slam_bringup/test/test_cuvslam_launch.py
    packages/openral_slam_bringup/test/test_depth_height_filter.py
    packages/openral_slam_bringup/test/test_nvblox_launch.py
    packages/openral_slam_bringup/test/test_pycuvslam_launch.py
    packages/openral_slam_bringup/test/test_pycuvslam_node.py
    packages/openral_slam_bringup/test/test_slam_toolbox_launch.py
    packages/world_state/test/test_lifecycle_node_image_qos.py
    packages/world_state/test/test_lifecycle_node_sigint_shape.py
    python/observability/tests/test_dashboard_estop_publisher.py
    tests/integration/test_act_onnx.py
    tests/integration/test_autodetect_dds.py
    tests/integration/test_compose_deploy_sensors.py
    tests/integration/test_dashboard_attach_root_span.py
    tests/integration/test_dashboard_end_to_end.py
    tests/integration/test_dataset_recorder_bridge.py
    tests/integration/test_detect_ros2_topology.py
    tests/integration/test_doctor_ros.py
    tests/integration/test_failure_bus.py
    tests/integration/test_fastrtps_shm_purge_live.py
    tests/integration/test_hil_transport_publishes_and_caches_state.py
    tests/integration/test_manifest_hal_lifecycle_live.py
    # Issue #211: Nav2 filters observation z in each costmap's OWN
    # global_frame; `map`'s z origin isn't the floor -- slam_toolbox flattens
    # `base_link`, the arm mount 0.700 m up the pedestal, to z = 0, so
    # `min_obstacle_height` 0.0 kept local-costmap returns but discarded every
    # global one, and the planner ran against a blank grid silently. Paired
    # control restores the pre-fix gate and re-empties the grid -- claims the
    # upstream binary applies the cut TWICE, from two differently-scoped
    # parameters.
    tests/integration/test_nav2_global_costmap_height_live.py
    # PR #785: the launch hands bt_navigator a tree it runs -- Nav2's stock one by
    # path without robot_yaml (an empty key aborts every goal, "Empty Tree"), the
    # footprint-sized backup-recovery tree with one. Real launch, every Nav2 server.
    tests/integration/test_nav2_backup_tree_live.py
    # Issue #788: a differential base that coasts off its goal after the stop is
    # not reported arrived -- the settle tree re-checks it and the controller turns
    # it back. Real launch and Nav2 servers against fakes/fake_diff_base.py.
    tests/integration/test_nav2_settled_dock_live.py
    # Nav2's side of issue #108: a filtered scan keeps a carried payload out
    # of the cost grid, and a self-return inside the robot's own footprint is
    # dropped while a real obstacle at the same bearing survives -- only a
    # real nav2_costmap_2d binary settles this. Load-bearing since Nav2 is
    # base-only, with no footprint growth over the payload. Needs
    # ros-jazzy-nav2-bringup, which this image bakes.
    tests/integration/test_nav2_scan_filter_live.py
    tests/integration/test_object_lift_real_camera_live.py
    tests/integration/test_object_lift_world_state.py
    # Issue #418 object tracker: node lifecycle, query escalation, kernel K2/K5 wiring.
    tests/integration/test_object_query_escalation_live.py
    tests/integration/test_object_tracker_node_live.py
    tests/integration/test_object_tracker_attachment_revision_live.py
    tests/integration/test_object_tracking_kernel_live.py
    tests/integration/test_panda_mobile_hal_lifecycle.py
    tests/integration/test_real_bringup_graph_gate_live.py
    tests/integration/test_real_hal_estop_ros2_control_live.py
    tests/integration/test_record_profile_full_live.py
    tests/integration/test_sim_estop_freezes_physics_live.py
    tests/integration/test_sim_idle_stepper_wiring.py
    tests/integration/test_smolvla_eraser_place_rskill.py
    tests/integration/test_so100_digital_twin_e2e.py
    tests/integration/test_world_state_events_executor.py
    tests/integration/test_world_state_integration.py
    tests/integration/test_world_state_stamped_objects.py
    # The kernel's own launch tests: under this script a missing dependency fails them.
    cpp/openral_safety_kernel/test/launch/test_e2e_otel.py
    cpp/openral_safety_kernel/test/launch/test_e2e_passthrough.py
    cpp/openral_safety_kernel/test/launch/test_e2e_stop_record.py
    cpp/openral_safety_kernel/test/launch/test_e2e_violation.py
    tests/sim/safety/test_kernel_graded_scaling_approach.py
    tests/sim/safety/test_kernel_h1_self_collision.py
    tests/sim/safety/test_kernel_latency_soak.py
    tests/sim/safety/test_kernel_mjcf_lowered_self_collision.py
    tests/sim/safety/test_kernel_mobile_base_collision.py
    tests/sim/safety/test_kernel_per_mode_envelopes.py
    tests/sim/safety/test_kernel_self_collision_synthetic.py
    tests/sim/safety/test_kernel_voxel_bridge_staleness.py
    tests/sim/safety/test_kernel_voxel_collision_synthetic.py
    tests/sim/safety/test_kernel_with_gpu_policy_inference.py
    tests/sim/safety/test_kernel_with_h1_humanoid_twin.py
    tests/sim/safety/test_kernel_with_openarm_twin.py
    tests/sim/safety/test_kernel_with_rizon4_twin.py
    tests/sim/safety/test_kernel_with_so100_digital_twin.py
    tests/unit/test_composed_hal_parts.py
    tests/unit/test_deploy_e2e_camera_wiring.py
    tests/unit/test_deploy_e2e_coverage_ball.py
    tests/unit/test_deploy_e2e_voxel_resolution.py
    tests/unit/test_depth_convert.py
    tests/unit/test_execution_budget.py
    tests/unit/test_hal_lifecycle_error_logging.py
    tests/unit/test_hal_lifecycle_manifest.py
    tests/unit/test_hal_lifecycle_shutdown_verdict.py
    tests/unit/test_hal_policy_state_publisher.py
    # #793: loads the launch file, so it skips without ROS `launch`. Every manifest in
    # robots/ keeps its modelled links beside a scene carrier.
    tests/unit/test_kernel_model_with_scene_carrier.py
    tests/unit/test_lifecycle_autostart.py
    tests/unit/test_lifecycle_error_logging.py
    tests/unit/test_refuse_unavailable_transitions.py
    tests/unit/test_policy_state_palette_gate.py
    tests/unit/test_real_bringup_include.py
    tests/unit/test_reasoner_execute_prompt.py
    tests/unit/test_reasoner_gpu_probe.py
    tests/unit/test_reasoner_palette_action_gate.py
    tests/unit/test_reasoner_scene_objects_gate.py
    tests/unit/test_reasoner_search_cascade.py
    tests/unit/test_reasoner_subdivision.py
    tests/unit/test_resolution_ab_pairing.py
    tests/unit/test_ros2_image_sensor_reader.py
    tests/unit/test_safety_supervisor_per_mode.py
    tests/unit/test_ros_security.py
    # Its _peer_params tests load the launch file too: they ran on no CI surface.
    tests/unit/test_scene_peers.py
    tests/unit/test_skill_runner_deadline.py
    tests/unit/test_skill_runner_import_errors.py
    tests/unit/test_skill_runner_representation_dispatch.py
    # Files with a ROS gate that no CI job ran until 2026-12: the suite's guard only knew the
    # OPENRAL_TEST_ROS_LIVE gate, not ROS_DISTRO, importorskip or find_spec.
    packages/openral_hal_node/test/test_lifecycle_joint_state_stamp.py
    packages/openral_perception_ros/test/test_detector_continuous_leg_gate.py
    packages/openral_perception_ros/test/test_license_refusal_is_logged.py
    # The image detector node never gets a detector that cannot read its frames.
    packages/openral_perception_ros/test/test_detector_node_reads_bgr_frames.py
    packages/openral_prompt_router/test/test_prompt_router_lifecycle.py
    packages/openral_rskill_ros/test/test_deploy_e2e_mjcf_dof_guard.py
    packages/openral_rskill_ros/test/test_deploy_e2e_nav2_gate.py
    packages/openral_rskill_ros/test/test_deploy_e2e_real_graph_scope.py
    packages/openral_rskill_ros/test/test_deploy_e2e_sam3_sharing.py
    packages/openral_rskill_ros/test/test_deploy_e2e_scene_control_rate.py
    packages/openral_rskill_ros/test/test_deploy_e2e_tracking_autostart.py
    packages/openral_rskill_ros/test/test_deploy_e2e_widowx_twin_world_map.py
    packages/openral_rskill_ros/test/test_object_tracking_mode_consumers.py
    packages/openral_safety_watchdog/test/test_parameter_guard.py
    packages/openral_safety_watchdog/test/test_transition_guard.py
    python/hal/tests/test_sim_attached_idle_step.py
    python/observability/tests/test_dashboard_perception_overlays.py
    python/observability/tests/test_dashboard_reasoner_left_graph.py
    python/observability/tests/test_dashboard_safety_failure.py
    python/observability/tests/test_dashboard_safety_status.py
    tests/integration/test_attachment_state_forwarded_at_once.py
    tests/integration/test_look_at_franka.py
    tests/integration/test_manifest_hal_reset_to_pose.py
    tests/integration/test_moveit_all_robots.py
    tests/integration/test_moveit_joints_franka.py
    tests/integration/test_moveit_scene_node.py
    tests/integration/test_openarm_hal_lifecycle.py
    tests/integration/test_sim_attachment_fail_closed.py
    # A half-loaded SAM 2 is loaded again on the next configure.
    tests/integration/test_instance_mask_propagator_configure_live.py
    tests/sim/safety/test_so100_hal_mujoco_kernel_release.py
    tests/sim/test_openarm_hal_mujoco.py
    tests/unit/test_attached_collision_object.py
    tests/unit/test_camera_info_msg.py
    tests/unit/test_deploy_e2e_kernel_link_names.py
    tests/unit/test_deploy_e2e_rskills_dir.py
    tests/unit/test_deploy_e2e_scene_carriers.py
    tests/unit/test_deploy_launch_interpreter.py
    tests/unit/test_deploy_manifest_file.py
    tests/unit/test_depth_cloud_helpers.py
    tests/unit/test_diagnostics_heartbeat.py
    tests/unit/test_grasp_target_leg.py
    tests/unit/test_gripper_jaw_position_contract.py
    tests/unit/test_hal_tracking_watch.py
    tests/unit/test_image_frame_id.py
    tests/unit/test_instance_mask_propagator_pairing.py
    tests/unit/test_isaac_hal_action_packing.py
    tests/unit/test_isaac_sim_sidecar_wire.py
    tests/unit/test_local_resolver_license.py
    tests/unit/test_locate_contrast_labels.py
    tests/unit/test_locate_frame_contract.py
    tests/unit/test_logger_class_isolation.py
    tests/unit/test_manifest_skill_resolver.py
    tests/unit/test_mobile_base_tf_guard.py
    tests/unit/test_object_lift_real_camera.py
    tests/unit/test_object_surface_model.py
    tests/unit/test_object_surface_runtime.py
    tests/unit/test_object_tracker_mask_pick.py
    tests/unit/test_openarm_world_voxel_run.py
    tests/unit/test_operator_action_announce.py
    tests/unit/test_operator_jog.py
    tests/unit/test_platform_base_hal.py
    tests/unit/test_reasoner_execution_feedback.py
    tests/unit/test_reasoner_liveness.py
    tests/unit/test_ros_action_rskill.py
    tests/unit/test_ros_control_transport.py
    tests/unit/test_runner_still_held.py
    tests/unit/test_scene_vlm_and_place_escalation.py
    tests/unit/test_segmenter_projection_geometry.py
    tests/unit/test_sensor_leg.py
    tests/unit/test_sensor_ros_publisher.py
    tests/unit/test_sim_place_phase_witness.py
    tests/unit/test_skill_runner_station_perception.py
    tests/unit/test_success_condition.py
    tests/unit/test_tracked_object_schemas.py
    tests/unit/test_unitree_real_bringup_config.py
    tests/unit/test_vision_attachment_bridge.py
    tests/unit/test_vision_attachment_release_window.py
    tests/unit/test_workspace_contact.py
    # Its last test needs rclpy; the rest also runs in the core lane.
    tests/unit/test_ros_signals.py
)
# tests/unit/test_ros_live_targets.py asserts every OPENRAL_TEST_ROS_LIVE-gated
# file under tests/integration/ appears above — a gated test missing from this
# list runs on NO CI surface.

export OPENRAL_TEST_ROS_LIVE=1

# OPENRAL_LIVE_SHARD picks a slice for docker-build, which runs each in its own
# container on its own Docker network (one ROS graph, /dev/shm, /tmp and PID space
# per shard; on a shared network DDS discovery crosses containers):
#   unset  every list in order (`just test-ros-live` on a dev host)
#   I/K    every K-th TARGETS entry from the I-th (one process), and the I-th of K
#          longest-first splits of ISOLATED_TARGETS; tests marked wall_clock deselected
#   quiet  the wall_clock tests alone: every listed file that has one, one process each
# Tests that assert a wall-clock bound a loaded runner misses carry
# @pytest.mark.wall_clock, so docker-build runs them after the shards, on an idle CPU.
# A -m of your own replaces the shard's marker filter.
# OPENRAL_LIVE_REPORT=1 (docker-build sets it) fails the run on a skip that
# [ros_live_gaps] in tools/test_selection.toml does not declare: this suite is these
# tests' only CI run, and a skipped test proves nothing.
# OPENRAL_LIVE_LIST=1 prints the selection and runs nothing (test_ros_live_targets.py).
shard="${OPENRAL_LIVE_SHARD:-}"
# Wall seconds per ISOLATED_TARGETS file from a docker-build run (refresh it from the
# step's "wall time per process" list); a file missing from it counts 5 s.
declare -A cost=()
while read -r secs file; do
    if [[ "$secs" =~ ^[0-9]+$ ]]; then cost[$file]=$secs; fi
done < scripts/ros_live_durations.txt
balance() { # balance I K FILE...: shard I's files, each longest first onto the least-loaded
    local i=$1 k=$2 s best c t
    local -a load=()
    shift 2
    for ((s = 1; s <= k; s++)); do load[s]=0; done
    while read -r c t; do
        best=1
        for ((s = 2; s <= k; s++)); do
            if ((load[s] < load[best])); then best=$s; fi
        done
        load[best]=$((load[best] + c))
        if ((best == i)); then printf '%s\n' "$t"; fi
    done < <(for t in "$@"; do printf '%s %s\n' "${cost[$t]:-5}" "$t"; done | LC_ALL=C sort -k1,1nr -k2,2)
}
case "$shard" in
    "")
        batch=("${TARGETS[@]}")
        isolated=("${ISOLATED_TARGETS[@]}")
        marker=()
        ;;
    quiet)
        batch=()
        mapfile -t isolated < <(grep -l -- 'pytest.mark.wall_clock' "${TARGETS[@]}" "${ISOLATED_TARGETS[@]}")
        marker=(-m wall_clock)
        ;;
    *)
        if ! [[ "$shard" =~ ^([1-9][0-9]*)/([1-9][0-9]*)$ ]] \
            || [ "${BASH_REMATCH[1]}" -gt "${BASH_REMATCH[2]}" ]; then
            echo "OPENRAL_LIVE_SHARD=$shard: expected I/K with 1 <= I <= K, or quiet" >&2
            exit 2
        fi
        i=${BASH_REMATCH[1]} k=${BASH_REMATCH[2]}
        mapfile -t batch < <(printf '%s\n' "${TARGETS[@]}" | sed -n "${i}~${k}p")
        mapfile -t isolated < <(balance "$i" "$k" "${ISOLATED_TARGETS[@]}")
        marker=(-m "not wall_clock")
        ;;
esac
if [ -n "${OPENRAL_LIVE_LIST:-}" ]; then # print the selection, run nothing
    printf '%s\n' "${batch[@]}" "${isolated[@]}"
    exit 0
fi

# Exit 5 ("nothing collected") is expected under an explicit -k / -m selection,
# which empties some runs, for a file skipped whole at import -- pytest
# reports a module-level importorskip as "1 skipped" yet exits 5 -- and for a file
# whose every test the shard's wall_clock filter deselected. Otherwise it means a
# target ran nothing, which fails the step.
filtered=0
for a in "$@"; do
    case "$a" in -k | -k* | -m | -m*) filtered=1 ;; esac
done
rc=0
out=$(mktemp)
reports=$(mktemp -d)
trap 'rm -rf "$out" "$reports"' EXIT
nth=0
run() { # run LABEL CMD...
    local label=$1 r=0 start=$SECONDS
    shift
    nth=$((nth + 1))
    # pipefail (set above) makes the pipeline's status pytest's, not tee's.
    "$@" --junit-xml="$reports/$nth.xml" 2>&1 | tee "$out" || r=$?
    if [ "$r" -eq 5 ] && { [ "$filtered" -eq 1 ] || grep -qE '[0-9]+ (skipped|deselected)' "$out"; }; then
        r=0
    fi
    # Wall time per process, to balance the shards on.
    echo "--- live: $((SECONDS - start)) s, exit $r: $label"
    [ "$r" -eq 0 ] || rc=$r
}
if [ "${#batch[@]}" -gt 0 ]; then
    run "${#batch[@]} TARGETS in one process" python -m pytest "${batch[@]}" "${marker[@]}" "$@"
fi
for t in "${isolated[@]}"; do
    run "$t" env MUJOCO_GL="${MUJOCO_GL:-egl}" python -m pytest "$t" "${marker[@]}" "$@"
done
if [ -n "${OPENRAL_LIVE_REPORT:-}" ]; then
    junit=()
    for xml in "$reports"/*.xml; do junit+=(--junit-xml "$xml"); done
    python tools/lane_report.py --ledger "$reports/ledger.jsonl" lane --lane ros-live "${junit[@]}" || rc=1
fi
exit "$rc"
