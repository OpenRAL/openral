cmake_minimum_required(VERSION 3.16)
project(openral_msgs)

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()

find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(builtin_interfaces REQUIRED)
find_package(std_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(action_msgs REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  msg/PromptStamped.msg
  msg/ActionChunk.msg
  msg/FailureTrigger.msg
  # ADR-0096 — latched current safety state on /openral/safety_status.
  msg/SafetyStatus.msg
  msg/EstopCleared.msg
  msg/OperatorAction.msg
  # issue #847: an operator jog step, keyed to the session that /openral/jog_start opened.
  msg/JogStep.msg
  # generic per-frame critic/reward score on /openral/critic/score.
  msg/CriticScore.msg
  # bounded world obstacles for the kernel's world-collision check.
  # voxel phase — dense fixed-capacity 3-D occupancy grid (octomap path).
  msg/OccupancyVoxels.msg
  # typed WorldState publication.
  msg/AttachedCollisionPrimitive.msg
  msg/ContactForceWitness.msg
  msg/SupportContactWitness.msg
  msg/AttachedCollisionObject.msg
  msg/AttachmentState.msg
  msg/WorldStateStamped.msg
  # dispatch's typed place-phase declaration (ADR-0097). Gates the place
  # witness; exempts nothing on its own. Its producer-measured region carries the
  # bounded approach allowance of the 2026-08-14 amendment.
  msg/PlaceRegion.msg
  msg/ObjectQuery.msg
  msg/PlaceDeclaration.msg
  # dispatch's typed grasp-phase declaration (real pick-and-place design §2.1).
  # Exempts nothing on its own; the producer measures the region.
  msg/GraspDeclaration.msg
  # issue #418 object-centric tracking: prompt-named classes, the tracker's
  # object set, and the HAL's gripper-trigger events.
  msg/GraspEvent.msg
  msg/TrackedObject.msg
  msg/TrackedObjectSet.msg
  # DIAGNOSTIC-only mirror of the latest SegmentInView reply, so the dashboard's
  # mask overlay has a producer. Off by default on the segmenter node; nothing
  # in the safety or attachment path reads it.
  msg/SegmentMasks.msg
  # EXPERIMENT (vision + voxel fusion, sim-only): instance-mask-labelled voxel cells.
  msg/InstanceCells.msg
  # rosbag2 ↔ LeRobotDataset bridge.
  msg/Tick.msg
  msg/Episode.msg
  # rskill runner -> deadman watchdog: a goal that publishes no chunks and its wall bound
  # (ADR-0127 Decision 5).
  msg/ResultOnlyGoal.msg
  # issue #635: what success means for a policy run, on the ExecuteRskill goal.
  msg/SuccessCondition.msg
  action/ExecuteRskill.action
  # Snap a HAL's MuJoCo qpos to a manifest.starting_pose before the
  # skill_runner's first inference tick (fix for pi0.5 OOD drift).
  srv/ResetToPose.srv
  # reasoner's read-only locate_in_view query against a live VLM detector.
  srv/LocateInView.srv
  # reasoner's read-only query_scene question against a scene VLM (Qwen3.5-4B).
  srv/QueryScene.srv
  # reasoner's read-only query_task_progress against the Robometer reward monitor.
  srv/QueryTaskProgress.srv
  # HAL's vision attachment-evidence producer asking a kind:"segmenter" rSkill
  # (SAM 2.1) which wrist-frame pixels are the grasped payload. Raw mono8 mask.
  srv/SegmentInView.srv
  # issue #847: open (/openral/jog_start) or end (/openral/jog_stop) an operator jog session.
  srv/JogSession.srv
  DEPENDENCIES builtin_interfaces std_msgs geometry_msgs sensor_msgs
)

ament_export_dependencies(rosidl_default_runtime)
ament_package()
