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
already be recorded.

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
so, when it notices. A restarted kernel counts higher too, so the reset is recorded only when
somebody announced it. When a record cannot be written to the log, or the
disk runs low, the recorder sends `/openral/estop` until the safety kernel confirms it, and for up to 8.5 s after a
signal (Ctrl+C, a closed terminal) has ended the recorder, also when the signal arrives in the
callback that stops. Its `FailureTrigger` goes out with it, and the node's own log has the reason
too (`compliance.estop_published`)
([`StopRepeater`](../openral_safety_watchdog/README.md#a-stop-is-repeated-until-the-kernel-has-it),
hazard-log Entry 070); a low disk only logs a warning; on `deploy run`
it is a required node.

A disk that fails only at the session's end, after a signal, stops nothing: ROS is closed by then
and the recorder ends with the robot. The log says `compliance.log_write_failed`, and the next start
stops the robot if the disk still takes no record.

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
