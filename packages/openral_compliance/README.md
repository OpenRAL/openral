# openral_compliance

The compliance recorder. `recorder_node` (lifecycle) listens to what the graph already
publishes and emits typed `openral_core.ComplianceRecord`s as OTLP log records through
`openral_observability.compliance.ComplianceEmitter`:

| Source | Record |
|---|---|
| `FailureTrigger` on `/openral/failure/<source>` | `FailureRecord` (evidence decoded; undecodable evidence keeps the record without it) |
| `/openral/safety_status` turning `latched` | `SafetyStopRecord`, linked by `parent_record_id` to the safety failure whose kind matches the drop reason, arriving up to 2 s before **or after** the latch (an e-stop forwarder publishes `/openral/estop` before its trigger) |
| node activate / deactivate / SIGINT | `SessionRecord` start / end |

Only an ACTIVE node records. The first `safety_status` sample after configure only syncs
the latch state: the topic is TRANSIENT_LOCAL, so a restart replays a latch that may
already be recorded. From then on it reads every sample, not only the newest: a stop and its
reset that both came while the recorder was held up are still recorded (up to 50 samples).

```
/openral/failure/* ─┐
                    ├─▶ recorder_node ──OTLP logs──▶ collector (dashboard, or a hosted plane)
/openral/safety_status ┘
```

It is not on the actuation path: a recorder crash loses records, never motion control.
Its only publishes are the stop below (`/openral/estop` plus a safety `FailureTrigger`). Each record carries `openral.record.kind` / `openral.schema.version`
/ `openral.record.id` / `openral.retention.class` attributes and its JSON as the body; the
machine is named by the OTel resource (`openral.unit.serial`, `openral.org.id`,
`openral.site.id`, stamped by the deploy launch).

With `$OPENRAL_COMPLIANCE_DIR` set (always on `deploy run`), each record is also written to
the on-robot, hash-chained log as writer `recorder`, and every activation records a
`SoftwareInventoryRecord` (`docs/reference/compliance-log.md`). Each latch clearing is recorded as an `estop_reset` intervention, attributed by an
`OperatorAction` on `/openral/operator_action` (published by `openral estop reset` and the
dashboard) or recorded as unattributed. A stop and reset the recorder never heard (it was cut off)
show only in the kernel's stop count: the recorder then records one `SafetyStopRecord` that says
so, when it notices, and the reset when somebody announced it. A kernel that restarted counts much
higher: then the record says that, with `latched=False`. A reset and a second stop between two
latched statuses are recorded only when the second stop has another reason; under the same one they
look like one stop that was sent twice. When a record cannot be written to the log, the recorder sends
`/openral/estop` until the safety kernel confirms it
([`StopRepeater`](../openral_safety_watchdog/README.md#a-stop-is-repeated-until-the-kernel-has-it),
hazard-log Entry 070), and for up to 7.5 s after a signal (Ctrl+C, a closed terminal) has ended the
recorder, also when the signal arrives in the callback that stops. Its `FailureTrigger` goes out
with it, and the node's own log has the reason too (`compliance.estop_published`). A low disk only logs a warning. On `deploy run` it is a required
node.

A disk that fails only at the session's end, after a signal, stops nothing: ROS is closed by then
and the recorder ends with the robot. The log says `compliance.log_write_failed`, and the next start
stops the robot if the disk still takes no record.

## Which failure explains a stop

A stop is linked to the safety `FailureTrigger` of the matching kind that was *sent* (its
`header.stamp`) after the last reset and near the latch. It may arrive up to 5 s after an external
stop (a source that is ending waits for its readers), 2 s after one of the kernel's own. A trigger
that arrives after a reset, or during the next stop, therefore still names its own stop. A stop
nobody explains is recorded without a cause, and the trigger as a failure of its own.

A stop that nobody explains is written when that time is over: a power cut before then loses it. One
whose cause is known is written at once.

**Another computer's clock.** A stop program on a laptop without time synchronisation stamps with its
own clock. DDS also says when that computer sent the message, so the difference is known and taken
out. A clock behind looks the same as a message that came late. When the recorder itself was held
up, by a slow disk say, it notices that and trusts the stamp. What is left:
- During such a hold-up and for 1 s after it, a clock behind by up to the hold-up plus 1 s is not
  corrected.
- A clock *behind by up to 1 s* is not corrected: a stop that soon after a reset can be recorded
  without a cause, or a late trigger can name it wrongly.
- A message that came more than 1 s late for another reason, a slow network or many short delays in
  the recorder that add up, counts from its arrival and can name the wrong stop.

Above 1 s the recorder warns once per sender (`compliance.clock_differs`): who it was, how many
seconds, the nodes that publish there, and what to do if one is on another computer.

The skill runner takes a stop report for a goal's result only if it was sent after the goal began,
and corrects the clock in the same way. The recorder is the one that warns.

## Parameters

| Parameter | Default | Meaning |
|---|---|---|
| `run_mode` | `"sim"` | `"sim"` or `"hardware"`, recorded on the `SessionRecord`. The deploy launch sets it from `hal_mode`. |
| `stop_when_inactive` | `false` | When true, deactivating the recorder also sends that stop. The deploy launch sets it for `hal_mode:=real`. |

## Bringup

Spawned by `packages/openral_rskill_ros/launch/deploy_e2e.launch.py` in both
`hal_mode:=sim` and `hal_mode:=real` as `/openral_compliance_recorder`, and driven to ACTIVE by `tools/lifecycle_autostart.py`.

## Tests

`test/test_recorder_node.py` runs the real lifecycle node against real
`FailureTrigger` / `SafetyStatus` publishers (no mocks) and reads the records back from an
in-memory OTel log exporter.
