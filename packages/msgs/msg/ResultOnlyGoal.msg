# An ExecuteRskill goal that publishes no /openral/safe_action chunks while it runs: a
# wrapped result-only ros_action / ros_service rSkill (Nav2's navigate_to_pose), whose
# server moves the robot itself. Published by the rskill runner when such a goal starts.
# The deadman watchdog bounds that goal by wall_bound_s instead of its first-chunk window
# (ADR-0127 Decision 5); a goal never named here keeps the first-chunk window. With
# ends_at_next_chunk the window covers one planning step and ends at the next chunk.
# While the runner waits for the wrapped goal it repeats the message unchanged every 0.5 s;
# the watchdog stops the robot when it hears none for 5 s, counted from the first message
# (a planning step, ends_at_next_chunk, is not repeated).
# A watchdog that watches the goal, and can stop the robot, answers each such message on /openral/result_only_goal_watched
# (action_msgs/GoalInfo); the runner of a deploy starts no goal without that answer.
#
# Topic: /openral/result_only_goal (RELIABLE, TRANSIENT_LOCAL, KEEP_LAST 1).

# action_msgs/GoalInfo.goal_id.uuid of the ExecuteRskill goal.
uint8[16] goal_uuid
# Wall-clock (system time) moment the runner started the goal's budget. The watchdog counts
# the bound from here, so a watchdog that (re)joins mid-goal and receives this latched
# message does not start a fresh window.
builtin_interfaces/Time wall_start
# The rSkill the goal runs, for the watchdog's log and FailureTrigger evidence.
string rskill_id
# The runner's own wall-clock bound on the goal, in seconds: its execution budget, times
# the execution_wall_cap_factor backstop when the budget runs on the graph clock.
float64 wall_bound_s
# True: the window covers one blocking step that publishes no chunks (the runner's MoveIt
# plan inside a goal), and ends at the goal's next chunk, when the stream deadline applies
# again. False (Nav2's whole goal): the window lasts until the goal ends.
bool ends_at_next_chunk
# True: the runner cancelled the wrapped goal, and its server refused or has not confirmed the
# end for about 2 s. The server may still drive the robot, so the watchdog stops it, and stops
# it again after every reset. It ends when the runner sends the goal again with False: the
# server has reported the end. That releases no stop. Sent with True also for a goal that was
# never announced (its budget is off, wall_bound_s is 0).
bool cancel_unconfirmed
