# The safety kernel's release of a stop (ADR-0140): /openral/estop_cleared.
#
# QoS: RELIABLE, VOLATILE, KEEP_LAST=10 (CLAUDE.md §2 safety/e-stop profile). Published by
# the safety kernel only (the C++ kernel, or SafetyPassthroughNode), on every
# /openral/estop_reset it accepts, every operator jog start it accepts, and an accepted
# reset that found nothing latched. Under SROS2 only the safety enclave may publish it.
#
# stop_epoch — the kernel's count of stops (SafetyStatus.stop_epoch) when it granted this
#   release. A node that latches on /openral/estop (the HAL, the rSkill runner) un-latches
#   only when stop_epoch covers every stop it has received: a release granted before a
#   stop this node already holds is refused, however late it arrives (#847 review).
# reason      — what the kernel granted: "estop_reset", "jog_start" or "not_latched".

std_msgs/Header header
uint64 stop_epoch
string reason
