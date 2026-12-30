# openral_compliance

The compliance recorder. `recorder_node` (lifecycle) listens to what the graph already
publishes and emits typed `openral_core.ComplianceRecord`s as OTLP log records through
`openral_observability.compliance.ComplianceEmitter`:

| Source | Record |
|---|---|
| `FailureTrigger` on `/openral/failure/<source>` | `FailureRecord` (evidence decoded; undecodable evidence keeps the record without it) |
| `/openral/safety_status` turning `latched` | `SafetyStopRecord`, linked by `parent_record_id` to the safety failure whose kind matches the drop reason, arriving up to 2 s before **or after** the latch (5 s after an external one; [then in a second record](#which-failure-explains-a-stop)) |
| node activate / deactivate / SIGINT | `SessionRecord` start / end |

Only an ACTIVE node records. The first `safety_status` sample after configure only syncs
the latch state: the topic is TRANSIENT_LOCAL, so a restart replays a latch that may
already be recorded. From then on it reads every sample (up to 50 waiting ones), not only the
newest: a stop and its reset that both came while the recorder was held up are still recorded.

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
look like one stop that was sent twice. When a record cannot be written to the log, the
recorder sends `/openral/estop` until the safety kernel confirms it, and for up to 7.5 s after a
signal (Ctrl+C, a closed terminal) has ended the recorder, also when the signal arrives in the
callback that stops. Its `FailureTrigger` goes out with it, and the node's own log has the reason
too (`compliance.estop_published`)
([`StopRepeater`](../openral_safety_watchdog/README.md#a-stop-is-repeated-until-the-kernel-has-it),
hazard-log Entry 070); a low disk only logs a warning; on `deploy run`
it is a required node.

A disk that fails only at the session's end, after a signal, stops nothing: ROS is closed by then
and the recorder ends with the robot. The log says `compliance.log_write_failed`, and the next start
stops the robot if the disk still takes no record.

## Which failure explains a stop

The recorder goes by the order in which messages arrive. A stop is linked to a safety
`FailureTrigger` of the matching kind that arrives within 2 s before or after it, and is then written
at once. A stop nobody has explained is written without a cause after 2 s, or at the next stop: a
power cut before then loses it.

**One stop can have two records.** A source that is ending sends its trigger up to about 5 s after an
external stop. If it comes after the stop was written, within 5 s of the stop and before a reset, a
second `SafetyStopRecord` follows with the same `ts_ns` and `drop_reason`, now with the person or the
deadman and `parent_record_id`. The last one counts; a log is never changed. Who counts stops must
count each `ts_ns` of a machine once.

**After a hold-up nobody is named.** When the recorder was more than 1 s behind (a slow disk), the
order in which it reads the waiting messages says nothing. It records the stops and resets among them,
and those still waiting for a cause or a person, without one, and logs `compliance.held_up`. The
failures and operator commands themselves are recorded as always.

**What can still be wrong.** Without a hold-up, a trigger that arrives late is taken for the stop it
arrives near: up to 2 s before a newer stop, or while a newer one waits for its cause. The record can
then name the wrong person. A second stop command sent while the robot is already stopped can also be
named for a stop nobody has explained yet.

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
