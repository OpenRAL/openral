# openral_safety_watchdog

Defense-in-depth E-stop sources (reasoner + supervisor graph spec §5), independent
of the in-band `openral_safety` node and the C++ safety kernel so a crash in
either still triggers a brake event. Two lifecycle nodes:

| Node | Spec | What it does |
|---|---|---|
| `deadman_watchdog_node` | §5 bullet 4 | Fires `/openral/estop` if no `/openral/safe_action` arrives within `safe_action_deadline_s` while an execution window is open, or if an open window never produces a first chunk within `first_chunk_deadline_s` (see below). Also emits a `FailureTrigger(KIND_TIMEOUT, SEVERITY_ABORT)` on `/openral/failure/safety` so the reasoner sees a structured `TimeoutEvidence` event, not just a bare estop. |
| `hardware_estop_node` | §5 bullet 3 | Bridges a hardware estop source (GPIO relay via libgpiod, or a USB-HID pendant via `/dev/input`) onto `/openral/estop`, polling at `poll_rate_hz` (default 100 Hz) and publishing `std_msgs/Empty` + `FailureTrigger(KIND_HUMAN, SEVERITY_ABORT, HumanEvidence)` on the rising edge. The per-vendor device read is an overridable hook; the base class owns the poll loop, edge detection, and publication. **This repo ships no such vendor driver** — see "Hardware pendant" below. |

```
/openral/safe_action ──(silence > deadline, window open)──▶ deadman_watchdog_node ─┐
GPIO relay / USB pendant ──(rising edge, or read failure)─▶ hardware_estop_node ────┴─▶ /openral/estop (+ /openral/failure/safety)
```

`/openral/estop` never auto-clears — `/openral/estop_reset` (`std_srvs/Trigger`,
served by `openral_safety`'s supervisor node and by the C++ kernel) is the only
recovery path (CLAUDE.md §1.1, §3).

## A stop is repeated until the kernel has it

`/openral/estop` is VOLATILE, so a stop sent before the kernel's subscription is matched is
lost (matching took up to 4 s on Fast DDS). Both nodes here and the human forwarder therefore
stop through `stop_repeater.StopRepeater`: at once, then every 0.2 s until
`/openral/safety_status`, received after the stop, says latched with a higher `stop_epoch`
(`openral_core.stop_epoch.StopAcknowledgement`, the dashboard's rule). The `FailureTrigger` is
sent once per press.

- **A reset holds.** Repeats end for good at that confirmation. Before it the kernel refuses a
  reset, because each stop it receives restarts `estop_reset_cooldown_s` (0.5 s by default;
  it refuses one below 0.2 s). A release of a newer stop on `/openral/estop_cleared` ends them too, for a
  node that was held up and missed the latch.
- **The kernel may miss copies** the HAL and the runner count (it was held up, or not there yet).
  They tell it their count on `/openral/stop_held`, so one reset still frees all of them.
- **A kernel restarted with an earlier clock** counts below the last status heard. The first status
  with a lower count becomes the one to compare with; the next repeat it counts confirms the stop.
- **A full or read-only disk** does not keep a stop back: ROS refuses to start without a log
  folder, so each node first picks one that works (`openral_core.ros_log_dir`).
- **A kernel that never answers** keeps being sent the stop while the node exists, also after a
  deactivate or a cleanup. `safety.stop_unconfirmed` is logged at ERROR after 2 s and then every 10 s,
  with the number of subscribers and kernel statuses. A kernel that comes back is latched by the
  first repeat it receives.
- **A signal that ends the node** (Ctrl+C, the launch going down, a closed terminal) does not end
  a stop still unconfirmed. ROS is shut down in the process by then, so `stop_repeater.finish_stop` repeats
  it from a context of its own, ignoring further signals, until the kernel confirms it, until
  7.5 s after the end began (`ros2 launch` sends SIGTERM 5 s after its SIGINT, and SIGKILL 5 s after
  that). On a loaded machine Fast DDS needed up to 4.1 s to connect it with the kernel. Then
  `safety.stop_abandoned` is logged at ERROR. The node, and a graph that ends with it, therefore
  exits up to about 8.5 s later than without a stop pending. A kernel that comes up later still
  is not latched. The finisher sends at once, without waiting to hear whether the kernel had counted
  the stop: a reset granted in between, which takes a gap longer than the 0.5 s cooldown, is
  undone and must be given again.
- **A press at the moment of the signal** is not lost either. The signal does not cut off a running
  callback (`openral_core.ros_signals.let_callbacks_finish`), and the pendant bridge and the human
  forwarder look once more for a press whose callback had not started: the bridge reads its device
  again, the forwarder waits up to 3.5 s of those 7.5 s for a message on its way: Fast DDS can
  deliver a press sent right after the two had connected that late. Without a press it therefore
  ends 3.5 s later. The finisher sends the
  `FailureTrigger` for such a stop too, and the one of a callback that the signal overtook between
  its stop and its report (every source). It sends it once, as the recorder and the reasoner would
  take a second one for a second stop, and waits for the readers that the ended node knew: until
  1.5 s after the kernel confirmed the stop, or the 7.5 s. It logs `safety.stop_evidence_lost` with
  the names of those that may not have it, also of a reader that DDS lists but never connects (it
  asks for another QoS or type); it does not wait for such a one. When one of them had died, the others can get it more
  than 2 s after the latch (Fast DDS: 7 of 14): the compliance recorder then writes the stop without
  a cause and the person as a separate record. A driver that hangs in a
  read, this last one included, is interrupted once ROS is closed and the read has taken 2 s. The
  bridge then sends a stop without reading again (`reason='read_hung'`, at ERROR): the hung read may
  hide a press. That leaves time before `ros2 launch` or `docker stop` sends SIGKILL, 10 s after the
  first signal. A driver may use the process's alarm signal, and no signal disturbs its read while ROS
  runs. The bridge cannot interrupt a read that waits in C code and starts again after a signal
  (`EINTR`): a driver needs a timeout of its own there, shorter than 2 s. While ROS runs, a hung read is not noticed.
  The forwarder sends one with `reason='read_interrupted'` when a signal more than 10 s after the
  first cuts off its last look.
- **Output that nobody reads** does not hold up a stop. A launch that hangs (Ctrl+S in its terminal,
  a stalled ssh session) stops reading, and a full pipe would block a node at its next log line,
  the one after its first stop included. The stop sources, the dashboard, the reasoner and the skill
  runner lose such lines instead (`openral_core.unread_output`), as a real HAL does; `/rosout` and
  the ROS log files still have them. Each source sends its stop before it logs.
- **A deadman that a signal ends while a goal runs** (Ctrl+C, SIGTERM, a closed terminal) sends a
  stop, repeated in the same way, because nobody would watch the goal any more. It logs
  `safety.deadman_ended_during_goal` at ERROR. "While a goal runs" is an open execution window
  (below; free-running: while the node is active) unless the kernel has already reported the
  stop. With no goal it ends at once and sends nothing, as do the other sources
  (the forwarder after its look). Ctrl+C on a
  whole deploy with a goal running therefore latches the kernel, if it is still there to hear it.
- **A deadman that is deactivated or shut down while a goal runs** sends the stop too, and logs
  `safety.deadman_disarmed_during_goal` at ERROR, with a timeout `FailureTrigger` that names it as
  its operation. The transition does not wait for the kernel: the
  node goes on repeating the stop until it is confirmed, also after a cleanup.
- **What sends no stop:** SIGKILL and a crash of the Python interpreter itself. An uncaught Python
  exception does send it. In a deploy the launch ends the whole graph when the deadman process
  exits, for any reason. For a deadman started by hand nothing covers these: the kernel still
  checks each command, but nobody notices when the commands stop.

This needs `openral_core` importable (the workspace venv, as for every deploy); without it the
nodes do not start, and the deploy refuses to run without its deadman.

## Bringup

Both nodes are spawned by `packages/openral_rskill_ros/launch/deploy_e2e.launch.py`
(the launch behind `openral deploy sim|run`) in both `hal_mode:=sim` and
`hal_mode:=real`. Node names on the graph:
`/openral_deadman_watchdog`, `/openral_hardware_estop`.

**The robot's driver starts last.** The launch first brings up everything that can stop the robot:
the safety kernel, the deadman, the pendant when `hardware_estop_device` is set, and on a real robot
the human forwarder. Only when all of them are ACTIVE, and the kernel is not stopped, does it configure
and activate the HAL, and start the vendor's `ros2_control` bringup of a robot that has one (OpenArm,
the dual Rizon, G1, H2).
A driver that this deploy does not start, such as a controller already running on the robot, does
not wait for them. If
one does not get there, the deploy ends with exit code 1 and one `FATAL` line that names the node
and repeats its last error. In simulation a missing forwarder, or one that dies before that, is
only an ERROR (`deploy.human_estop_forwarder_missing`), as nothing real would miss its stop.

**A kernel that starts stopped holds the driver back** (after a crash, or on a first start). No arm is
powered before a person has looked. The console says why, at once and then every 30 s, and names the
command: `openral estop reset`. After the reset the driver starts by itself. There is no time limit;
Ctrl+C ends the wait and the deploy. The kernel's live status decides
(`tools/wait_for_free_kernel.py`): one that is missing or older than 3 s counts as stopped, and so does
an open jog session. So the HAL never inherits the old stop, and one reset is enough on every robot,
also on one whose HAL needs a restart after a stop. A stop that comes once the driver has started works
as always. The kernel is checked last some ms before the driver starts. The same holds in simulation,
where a kernel starts stopped only if somebody pressed a stop meanwhile; `/clock` stands still until
the simulated HAL runs, and neither the reset nor the wait needs it.

**What happens when one dies later:**

| It dies | What happens |
|---|---|
| the deadman | the whole deploy ends |
| the pendant bridge or the human forwarder | the deadman stops the robot (`operation=stop_source_gone`), and again after every reset, until the deploy is restarted |
| the safety kernel | no command passes any more. The deadman logs `safety.kernel_silent` at ERROR every 5 s. The deploy stays up, because ending it could drop an arm. Nothing restarts the kernel by itself |

The launch tells the deadman at once when the process of a source exits (SIGUSR1). For a source the
launch did not start, or one on another computer, the deadman waits until DDS drops it: about 10 s on
Cyclone DDS and 20 s on Fast DDS, and 2 s more. The 2 s count from the first look that misses the
source, so a pause of the deadman itself stops nothing. It does not notice one that hangs. The parameter `stop_sources` names the nodes; a node
that never appeared does not stop anything.

The pendant node is only configured and activated when `hardware_estop_device` is set. Without a device its configure
fails as expected, and that failure on every deploy would hide a real one.

## Deadman: the execution window

`/openral/safe_action` is bursty: the runner publishes chunks only while an
`ExecuteRskill` goal runs, and an idle deploy publishes none. A watchdog armed at
activation would E-stop and latch on every boot, so the node has an explicit gate:

| Parameter | Default | Meaning |
|---|---|---|
| `safe_action_deadline_s` | `0.2` | Maximum age of the newest `/openral/safe_action` before estop fires. `deploy_e2e.launch.py` overrides this to **8.0 s (sim) / 5.0 s (real)** — one VLA inference separates two consecutive chunks in a real rollout, so 0.2 s would fire mid-rollout. That override reuses the horizon the actuation path already applies to the same stream (`action_applied_timeout_s`); it is a deliberately conservative first value, and tightening it is a safety-WG decision backed by measured per-policy chunk gaps. |
| `check_period_s` | `0.05` | Internal deadline-check timer period. |
| `arm_status_topic` | `""` | Empty = **free-running**: the deadline is armed by `on_activate` and any silence past it fires. Non-empty names an `action_msgs/GoalStatusArray` topic — the deadline is evaluated only while some goal is ACCEPTED / EXECUTING / CANCELING, including one that was already live when the node was activated (it gets a first-chunk window from then). `deploy_e2e.launch.py` sets `/openral/execute_rskill/_action/status`, the runner's own action-status topic. |
| `first_chunk_deadline_s` | `60.0` | Bound on goal-accepted → first chunk, covering a cold policy load. `deploy_e2e.launch.py` sets 120 s. Gated mode only. Reopened once per goal by the runner's `ExecuteRskill` feedback `state: "warming"` (sent after its in-goal arms-home move, whose chunks would otherwise count as the policy's first): the window restarts for that goal only, while it is live and has streamed. |
| `result_only_topic` | `/openral/result_only_goal` | `openral_msgs/ResultOnlyGoal` from the rskill runner: a goal that publishes no chunks (a wrapped result-only rSkill, Nav2), with the runner's own wall bound. Gated mode only; empty disables it, so every goal keeps the first-chunk window. |
| `result_only_grace_s` | `30.0` | Added to an announced bound: the runner's goal-accept wait (up to 15 s, not stoppable) and its cancel of the wrapped goal (up to 5 s + 5 s) can run past its budget. Must be finite and > 0, else configure fails. |
| `result_only_max_s` | `1800.0` | Ceiling on a result-only window, whatever bound the runner announces; a capped bound is logged as a warning. Must be finite and > 0, else configure fails. |
| `safety_status_topic` | `/openral/safety_status` | Latched `SafetyStatus`. The post-estop latch is released on a `latched=True` → `latched=False` **transition** observed after this node latched, or on a `latched=False` that shows a stop and its reset were missed (see below); a sample older than `SAFETY_STATUS_LIVENESS_S` (3 s, HZ-0096-1) is ignored as unknown. Empty makes the node one-shot per activation. |

A `ResultOnlyGoal` with `ends_at_next_chunk` covers one blocking step of a goal, not the whole goal: the runner sends it before each MoveIt plan it makes (the moves home, the approach to a starting pose), with the plan's own bound. The step is held to that bound plus `result_only_grace_s`, and the goal's next chunk ends the window, so the stream deadline applies again (openral-pro#109: planning past 8 s on a loaded host e-stopped a healthy runner). A chunk received within 0.5 s of the announcement (or of a `warming` reopen) was in flight before it and ends neither.

The window is re-based whenever a goal id that was not live becomes live — not
only on a closed→open edge — because the status QoS is `KEEP_LAST` depth 1 and
the no-live-goal sample between two back-to-back goals can coalesce away, so a
second goal always gets its own first-chunk budget.

Only the runner's chunks count. The twist relay (`openral_nav2_bringup`) sends a platform's or Nav2's
base twists through the kernel as well, and those go on without the runner.
A deadman without `arm_status_topic` therefore stops a robot that only navigates.

A runner killed mid-goal never publishes a terminal goal status, so the window
stays open with the chunk stream dead: exactly the case that fires. An idle
deploy and a policy still loading before its first chunk do not fire.

**Why the action-status topic, not an advisory task string.** Only the action
server's own status topic has all three properties that matter:
a dead runner cannot publish a terminal status (so it cannot close its own
window and hide its death); there is exactly one writer (an advisory
`/openral/reward/active_task` is published by *both* the runner and the
reasoner, and the reasoner's dispatch watchdog clears it precisely when the
runner dies after accepting a goal — which would silence this node for its
headline case); and it is `TRANSIENT_LOCAL`, so a watchdog that joins mid-goal
inherits the current status instead of waiting for the next transition.

**Every suppressing guard is bounded.** A window that never produces a first
chunk fires at `first_chunk_deadline_s` instead of waiting forever on a dead runner.

Every deadline is measured on the monotonic clock, so an NTP step or a manual clock change
neither hides a dead stream nor brakes a live one.

**A goal that publishes no chunks (ADR-0127 Decision 5).** A wrapped result-only rSkill
(Nav2's `navigate_to_pose`) runs its whole goal inside one runner step while the wrapped
server moves the robot, so it never produces a chunk, and every such goal longer than
`first_chunk_deadline_s` used to be braked. The runner now announces it on
`/openral/result_only_goal` with its own wall bound on the goal (its execution budget,
times `execution_wall_cap_factor` on sim time) and the wall-clock moment the budget
started. While a goal so named is live, its window is that bound plus
`result_only_grace_s`, counted from that start (a watchdog that restarts and receives the
latched message does not open a fresh window; the start is moved to the watchdog's
monotonic clock once, on receipt) and capped by `result_only_max_s`. It
applies whether or not a chunk was seen (a starting-pose move publishes some before the
drive), and fires as `operation="result_only_goal"` with the skill in the
`FailureTrigger`'s `rskill_id`. The runner executes one goal at a time, so a goal queued
behind a result-only goal gets a fresh first-chunk window when that goal ends. A goal
never announced, an announcement for another goal id, a non-positive or non-finite bound,
and a start in the future all keep the first-chunk window. The relaxation is tracked in the hazard log (Entry 076).

**A runner that dies or hangs during such a goal.** Nav2 would drive on, and nobody would cancel
it. While the runner waits for the wrapped goal it repeats the announcement every 0.5 s, from that
wait itself, so the repeats show that this goal is waited for and not just that the process lives.
When they stop for 5 s (`RESULT_ONLY_SILENCE_S`, not a parameter) the deadman stops the robot with
`operation="result_only_runner_silent"`. The bound above stays as the outer limit.

- A repeat changes no deadline, and one that arrives after the goal's end opens nothing.
- A pause of the deadman itself counts for at most 0.5 s: the repeats are still in its queue.
- The announcement alone is enough: the goal counts as running until a status lists it as ended. The
  status topic can connect later, and a status sent before the goal can arrive after its start. An
  announcement past its deadline, or 15 minutes old and in no status, can be of a goal long over: that
  goal is watched from the first repeat, which only a runner that still waits for it sends.
- The first announcement starts the count, so a runner that dies before its first repeat is covered.
  **Runner and deadman must be of one release:** an older runner never repeats, and is stopped after
  5 s of every such goal. The ERROR then says that no repeat was ever heard.
- After an operator's reset the deadman stops again as long as the silent runner's goal is open:
  Nav2 may still drive to it. Restart the whole deploy, not only the runner: the action server of a
  new runner lists only its own goals, and the deadman goes on watching the open goal missing there.
  Its ERROR says so each time; `openral estop reset` itself reports only that the kernel released.
- **A false stop** costs the goal: the kernel latches, the base stops hard where it is (an arm whose
  stop cuts the torque drops), and a person has to reset it.
- **Not covered:** a runner that goes on repeating but would not cancel Nav2 when it should. If only
  its ROS callbacks hang, an operator's cancel is not heard while the repeats go on; a stop still
  works, and the goal's own bound still ends it. A runner that dies or hangs before the deadman is connected
  to it (the first seconds after a start), and a deadman that is itself restarted after the runner
  died: the deadman never hears of the goal. A planning step (`ends_at_next_chunk`) is not repeated;
  the robot stands still during it.

**A goal whose cancel is not confirmed.** The runner cancels the wrapped goal when its own goal ends
early: an operator's cancel, a budget that ran out, a stop. If the server refuses that and the goal
does not end within 0.5 s, or if its end is not reported 2 s later, it may still drive the robot. The
runner then sends the announcement with
`cancel_unconfirmed`, and the deadman stops the robot with `operation="cancel_unconfirmed"`, whether
or not anybody pressed a stop.

- It stops the robot again after every reset until the server has reported the end, also when the
  runner's own goal is long over or the runner has died. The end itself releases nothing: the next
  reset does, and holds. Its ERROR names the skill and says to stop the goal at its own server or to
  restart the whole deploy.
- Where the platform drives its own base (ADR-0127), this stop does not reach the base: only the
  platform's own stop does. The ERROR says that too, since the deadman does not know which it is.
- In that ERROR and in the `FailureTrigger` the elapsed time is how long the goal has run, and the
  deadline is the bound it had.
- When it stops the robot for such a goal it also answers for it again. A runner that has reported the
  end already then repeats that: a deadman that was frozen can have missed it.
- The deadman answers an announcement on `/openral/result_only_goal_watched`
  (`action_msgs/GoalInfo`) while it is active, watches that goal and can stop the robot for it: after
  a stop not before it has heard the reset. The runner of a deploy starts no such goal without that answer
  (`needs_deadman`), so a deadman of an older release, which never answers, keeps Nav2 goals from
  starting.
- **A false stop:** a server that only takes longer than 2 s to report an end it has reached.
- **Not covered:** a goal that the server accepts after the runner gave up waiting for the answer,
  and a wrapped service call: neither can be cancelled. A deadman that is restarted while the
  runner is gone does not learn of the open goal.

The node also **subscribes** `/openral/estop`: an estop from any other source
latches its internal `_triggered` flag so it never storms the topic behind the
kernel. That latch is released on the kernel's own `latched=True` → `latched=False`
transition — i.e. the kernel registered the stop, then the operator's
`/openral/estop_reset` cleared it. A bare `latched=False` is not enough: the
kernel republishes its *current* status at 1 Hz as a liveness refresh, and a
refresh landing between this node's estop reaching the wire and the kernel's
own estop callback would otherwise release the latch before the stop was even
registered. A node that was frozen or not connected through the whole stop never sees
that `latched=True`, and used to watch no goal again, without a word. So a `latched=False`
also releases the latch, with the warning `safety.deadman_missed_a_stop`, when its `stop_epoch`
is higher than before the stop: the kernel was stopped and reset since, or is a new one. With
no such count to compare (the node read the new status before the old stop message, or never
one before; a kernel restarted with an earlier clock; a publisher without the field) it does so
2 s after the last `/openral/estop` it heard: a stop the kernel has not taken yet is repeated
every 0.2 s. Neither applies while its own stop is unconfirmed. Without any release the node would be one-shot: the first estop of a
deploy, from any source including the dashboard stop button, would silence it
for the life of the process, unnoticed.

## Parameters are fixed once configured

Both nodes refuse every change to an existing parameter (`ros2 param set`, the
`/<node>/set_parameters*` services, in-process) from the start of their first
`on_configure` on, for ever: also after a configure that fails and after a
cleanup, so neither set → retry nor cleanup → set → configure gets a new value
in. This is the C++ safety kernel's guard (hazard-log Entry 078), applied here
because the deadman reads `safe_action_deadline_s` / `first_chunk_deadline_s`
on every tick: a same-host graph peer could otherwise widen them on a running
node and silence the brake. Launch parameters arrive at
declaration and are unaffected, a set before the first configure still works,
and declaring a new parameter still passes. To change a value, relaunch.

## Lifecycle transitions: an unavailable one is refused, not fatal

On Jazzy, an id-only `change_state` request (a launch_ros `ChangeState` event, a
hand-typed `ros2 service call`) naming a transition the node's current state lacks, such
as a second `activate`, makes rclpy raise out of the executor and **kills the node**,
which for a brake source takes it off the graph. Both nodes therefore call
`transition_guard.refuse_unavailable_transitions(self)` in `__init__`: such a request is
answered `success: false`, logged at WARN, and the state is unchanged. Labelled requests,
valid transitions and failures inside a transition are left to rclpy. The guard is a
dependency-free copy of `openral_observability.refuse_unavailable_transitions`, so a
broken observability install cannot keep a brake source from starting.

## Hardware pendant

`hardware_estop_node` is a bridge, not a driver: `HardwareEstopNode._read_pressed`
is the per-vendor hook, and **no vendor subclass ships in this repository**. The
base implementation would answer "not pressed" forever, which reads exactly like
a healthy pendant, so `on_configure` stays UNCONFIGURED unless a real read
source exists:

| Parameter | Default | Meaning |
|---|---|---|
| `device` | `""` | Path of the GPIO chip / HID node. Empty declares *no hardware E-stop on this host*. |
| `poll_rate_hz` | `100.0` | Device poll rate. |
| `active_low` | `true` | Contact polarity, for vendor subclasses; unused by the base class. |
| `channel_label` | `"hardware_pendant"` | Tag on the emitted `HumanEvidence`. |

A read that *raises* is not a "not pressed" answer either. An unplugged pendant
or a driver fault means the state is unknown, and for a brake source unknown
fails closed: `_poll` catches the error, sends one (repeated until confirmed) stop with
`HumanEvidence(reason="read_failed")`, and latches so a persistently broken
driver cannot storm the topic. Letting the exception escape would kill the timer
and take this E-stop source off the graph with no estop and no diagnostic.

`on_configure` returns `FAILURE` — leaving the node visibly not-ready on the
graph, with the reason logged at ERROR — when `device` is empty, when the
declared path is absent on the host, or when a path is present but no driver
(subclass override or injected `read_pressed_hook`) can read it. The deploy
graph passes `hardware_estop_device` (default empty). On a host with no pendant
the process is spawned but never configured, so it stays unconfigured and logs
nothing. A declared device that fails to configure logs
`safety.hardware_estop_unavailable` and, as a required stop source, ends the
deploy.

## Tests

* `test/test_deadman_watchdog.py` — real lifecycle node + real `openral_msgs`
  IDL: fires on silence, stays quiet under a live chunk stream and while a
  policy is still loading, suppresses itself behind an external estop, bounds
  the arm→first-chunk wait, re-arms on a genuine latched→cleared transition or
  after a stop it missed (a 1 Hz liveness refresh right after the stop cannot release it), ignores stale status, and gives a
  second coalesced goal its own first-chunk budget.
* `test/test_hardware_estop_node.py` — the not-ready refusals, the rising-edge
  publish through an injected device state source, the fail-closed brake on a
  read that raises, and a button held across activation braking on the first
  active poll.
* `test/test_stop_repeater.py` — the repeat ends only at a latched, newer epoch; a restarted
  kernel does not end it; a source that was held up does not undo a reset.
* `tests/integration/test_estop_repeats_until_confirmed_live.py` — all four sources stop before
  the real kernel runs; it latches when it comes up, and a reset then holds (both RMWs). The same with
  the source ended by Ctrl+C or a closed terminal before the kernel can hear it; with no kernel, it
  ends in time.
* `tests/integration/test_unread_output_stop_sources_live.py` — the same sources with a full output
  pipe that nobody reads: the stop still goes on until the kernel has it, and goes out before the
  log line; the reasoner and the skill runner still answer, and the dashboard's E-STOP goes out.
* `tests/integration/test_deadman_ends_during_a_goal_live.py` — Ctrl+C, SIGTERM and a closed
  terminal during a goal latch the real kernel, and a reset then holds; without a goal, after it, or
  with the robot already stopped nothing is sent (both RMWs).
* `test/test_parameter_guard.py` — a peer's `set_parameters` on a configured
  deadman is refused over the real service and the deadlines stay put, also
  across cleanup → configure; a failed hardware-estop configure locks too; a
  new declaration still passes.
* `test/test_transition_guard.py` — the real guarded `change_state` callback of both
  nodes refuses an id-only transition the state lacks and leaves the state unchanged
  (live path: `tests/integration/test_safety_lifecycle_unavailable_transition_live.py`).
* `tests/integration/test_estop_watchdog_graph_live.py` — a
  real multi-process graph where the in-band safety node is killed and
  `/openral/estop` still fires from this package.

See also [`openral_human_estop`](../openral_human_estop/) (the human-channel
forwarder) and `packages/openral_safety` (the in-band envelope/collision node).
