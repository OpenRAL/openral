# One operator jog step (issue #847): move one joint by a signed delta out of a latched stop.
#
# Topic: /openral/jog_step (RELIABLE, VOLATILE, depth 1). Published by the jog session's
# holder (the dashboard, `openral jog step`); under SROS2 only the operator enclave may
# publish it. The safety kernel ramps `joint` from its measured value, holds every other
# joint, runs every open check, and drops a refused step without a latch.
#
# session_id — the id /openral/jog_start returned to the session's opener. A step naming
#              another (or none) is ignored: only the operator who opened the session moves
#              the robot. An E-STOP ends any session, whoever holds it.
# joint      — a manifest joint name (a collision joint of the kernel).
# delta      — signed travel in rad, non-zero, within the kernel's jog_max_step_rad.

string session_id
string joint
float64 delta
