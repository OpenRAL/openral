# Current safety state on the LATCHED topic /openral/safety_status (ADR-0096).
# QoS: RELIABLE + TRANSIENT_LOCAL + KEEP_LAST=1 — the "description/static"
# profile (CLAUDE.md §2), deliberately NOT the "safety/e-stop" profile
# /openral/estop and /openral/failure/safety use.
#
# Answers "what is true right now": a late-joining dashboard/runner must see
# current state without witnessing the transition, which VOLATILE can't
# deliver. /openral/failure/safety stays the VOLATILE event stream for the
# reasoner's replanning ladder; this topic replaces neither it nor
# /openral/estop.
#
# Publishers: the C++ safety kernel (cpp/openral_safety_kernel) and
# SafetyPassthroughNode (packages/openral_safety). Publish on every latch,
# fail-closed-drop, and clear/recovery transition, on every lifecycle
# activation (HZ-0096-1 mitigation 1: overwrite stale durable value within one
# activation cycle), and as a 1 Hz liveness refresh.
#
# Consumers MUST treat a `header.stamp` older than their liveness window as
# UNKNOWN, not safe (HZ-0096-1 mitigation 2/4 — fails toward "assume unsafe").

std_msgs/Header header

# True while a fault is latched and recovery requires an explicit
# /openral/estop_reset. False during a non-latching fail-closed drop
# (`drop_reason` still names the cause) and when all is clear.
bool latched

# drop_reason — why actions are being suppressed right now.
#
# The KIND_* block below is numerically IDENTICAL to
# openral_msgs/FailureTrigger's KIND_* constants, so one number means
# the same fault everywhere. ROS IDL has no cross-message constant
# reuse, so they are redeclared here rather than imported; the C++
# kernel gtest and tests/unit/test_safety_status_msg.py pin the two
# blocks together.
uint8 KIND_TIMEOUT             = 0
uint8 KIND_FORCE               = 1
uint8 KIND_WORKSPACE           = 2
uint8 KIND_PERCEPTION          = 3
uint8 KIND_CRITIC              = 4
uint8 KIND_CONTROLLER          = 5
uint8 KIND_SELFVERIFY          = 6
uint8 KIND_HUMAN               = 7
uint8 KIND_WAM                 = 8
uint8 KIND_REASONER_TIMEOUT    = 9
uint8 KIND_COLLISION           = 10

# DROP_* — a disjoint range covering the NON-latching fail-closed drop
# paths, so a consumer can tell "the kernel is fault-latched" from "the
# kernel is dropping because an upstream input is unavailable" from the
# enum value alone, without first reading `latched`. Values start at 100
# and can never collide with a KIND_* value.
uint8 DROP_ENVELOPE_UNCONFIGURED = 100
# 101 and 104 are RESERVED — never reuse them. They were DROP_WORLD_UNAVAILABLE
# / DROP_WORLD_OVERFLOW of the retired capsule world phase (ADR-0109) and still
# appear in recorded bags.
uint8 DROP_VOXEL_UNAVAILABLE     = 102
uint8 DROP_STATE_UNAVAILABLE     = 103
uint8 DROP_VOXEL_OVERFLOW        = 105
# An external /openral/estop publication latched us. The publisher of
# that std_msgs/Empty is unknowable from the wire, so this names the
# topic that latched the node rather than claiming a violation kind
# nobody reported (CLAUDE.md §1.2).
uint8 DROP_EXTERNAL_ESTOP        = 106

# ADR-0092 attached payloads. A grasped object the kernel cannot verify
# (never received, stale, or over-capacity / unknown-link) is its own
# fail-closed drop cause: "we do not know what the robot is carrying" is
# a different operator action from "the world model went stale", so it
# gets its own code rather than borrowing DROP_VOXEL_*.
uint8 DROP_ATTACHED_UNAVAILABLE   = 107
uint8 DROP_ATTACHED_OVERFLOW      = 108

# #176 advisory band: an attached payload that ARRIVED in its own live place
# declaration read within one voxel past the approach allowance, so this chunk
# was refused without a latch (the skill may retry; the refusal after
# `place_advisory_max_consecutive` in a row latches KIND_COLLISION).
uint8 DROP_PLACE_ADVISORY         = 109

# #349 workspace brake, openral-pro#109: a command the kernel refused for
# `workspace_contact_hold_max_consecutive` chunks in a row while the arm, held at
# its last accepted command, stayed clear. This chunk was dropped without a latch
# and the run of holds starts again: the goal ends, no operator reset is needed.
uint8 DROP_WORKSPACE_HOLD_EXHAUSTED = 110

# A carried payload (an attached object) touched the world, with
# `payload_world_contact_refuses` on: this chunk was refused without a latch. The
# e-stop is kept for the robot's own links touching the world, itself or a peer.
uint8 DROP_PAYLOAD_WORLD          = 111

# #847 operator jog. While a jog session is open (`/openral/jog_start` from a
# latched stop), only `/openral/jog_step` moves the robot: every other chunk is
# dropped with DROP_JOG_ACTIVE (latched false). A jog step that fails any open
# check is dropped with DROP_JOG_REFUSED and nothing latches. A session left idle
# past `jog_idle_timeout_s` re-latches with DROP_JOG_IDLE (latched true); a reset
# or a new jog session is needed.
uint8 DROP_JOG_ACTIVE             = 112
uint8 DROP_JOG_REFUSED            = 113
uint8 DROP_JOG_IDLE               = 114

# Latched: whoever started the kernel (`ros2 launch`, a terminal) is gone, so nobody
# supervises the robot. No reset is accepted; the deploy must be started again.
uint8 DROP_OUTPUT_GONE            = 115

# Not a drop: the kernel is publishing a hold in place of a refused command and
# has done so for half the cap above. Nothing is dropped and nothing is latched;
# the next accepted chunk publishes DROP_NONE.
uint8 HOLD_WORKSPACE             = 200

# Nothing is being dropped. Published explicitly on every clear /
# recovery transition and on lifecycle activation; never left implicit,
# because a default-initialised message would otherwise read as
# KIND_TIMEOUT.
uint8 DROP_NONE                  = 255
uint8 drop_reason

# Free-text elaboration — the role FailureTrigger.evidence_json plays
# there. Plain string, not JSON: the typed `drop_reason` above already
# carries the machine-readable signal.
string detail

# Correlation fields, matching FailureTrigger's. `rskill_id` is the
# in-flight skill from the chunk that caused the transition (empty when
# the transition had no chunk, e.g. activation or external e-stop);
# `trace_id` is a W3C traceparent.
string rskill_id
string trace_id

# stop_epoch — the kernel's count of /openral/estop messages: the one it publishes when it
# latches, and every one it receives from another publisher. Seeded from the wall clock
# (microseconds) at configure, so a restarted kernel never counts below its predecessor;
# never decreases while it runs. /openral/estop_cleared carries the value at the grant
# (openral_msgs/EstopCleared). A HAL or runner latches on a latched status whose
# stop_epoch is past the last release it honoured (ADR-0140). 0 from a publisher that
# predates the field.
uint64 stop_epoch

# Station mode (issue #790). How many times a mobile base's motion retired a live contact
# allowance (grasp, place, workspace, tracked declaration, release window): the kernel's
# `leave_station` with something to retire. 0 on a fixed base and until the first such exit;
# counts up across deactivation; cleanup resets it to 0. A change is the event (a reset
# included): the value is republished with every status, so compare it with the last one
# seen, never with a level. A drive with nothing live does not count. Not a stop: `latched`
# is unchanged.
uint32 station_epoch

# The newest exit's `safety.station_left` line: reason (base_moving / clock_reset), the dof,
# its displacement and limit, and what it retired (grasp=, place=, workspace=, tracked=,
# release=). Empty while `station_epoch` is 0.
string station_detail

# The newest tick the kernel refused without a latch (openral-pro#131): the refused chunk's
# `tick_index` and `runner_session_id`, and the DROP_* it was refused with. Published for every
# refused tick, also when `latched` and `drop_reason` stay as they were, so a runner can tell
# that its own tick was refused, and never takes a standing or late status for one. Compare the
# pair with the tick in flight. It stays after later chunks are accepted, and says nothing about
# now: `drop_reason` does. A chunk with `tick_index` 0 is not recorded, nor is one dropped while
# a stop is latched or a jog session is open. 0 until the first refusal, and from a publisher
# that does not set it.
uint32 refused_tick_index
uint64 refused_runner_session_id
uint8 refused_reason

# True only while this kernel process has not been stopped since it started: it did not come
# up latched (a stop record included) and never latched, reset or not; and on a real robot only
# with a stop record, without which a restarted kernel cannot know. For a node that starts
# late and must know whether the robot was stopped before it could listen (stop_epoch cannot
# tell: its seed is not published). False means "it was, or it is not known"; a publisher that
# does not set it (SafetyPassthroughNode) says false. Keep it the last field: DDS carries no
# field names, so a publisher built before a field that sits in the middle has its later bytes
# read as that field. Even so, run one build on a graph.
bool never_stopped
