# The on-robot compliance log

A robot running OpenRAL keeps its own evidence: every compliance record (failures, safety
stops, sessions, interventions, the installed software) is written to an append-only,
hash-chained log on the machine, with no network needed. This page describes the format, the
retention rules and the `openral compliance` command, in a form integrators can cite in their
instructions for use (AI Act Art. 13(3)(f): how deployers "collect, store and interpret the
logs").

It serves the EU Machinery Regulation 2023/1230, Annex III:

- §1.1.9 — "collect evidence of a legitimate or illegitimate intervention" in the software or
  its configuration, and "identify the software installed … necessary for it to operate
  safely … at all times";
- §1.2.1(f) — the tracing log of interventions and safety-software versions is "enabled for
  five years after such upload", producible on a competent authority's reasoned request.

The records themselves are the typed `openral_core.ComplianceRecord` kinds (JSON Schemas in
`docs/reference/schemas/`, producers in [Telemetry](telemetry.md#compliance-records)). The same
records also go out over OTLP; the log is the record of truth when the network is down.

## Where it is and when it is on

| | |
|---|---|
| Location | `$OPENRAL_COMPLIANCE_DIR`, else `$XDG_STATE_HOME/openral/compliance` (`~/.local/state/openral/compliance`) |
| `openral deploy run` (real hardware) | always on |
| `openral deploy sim` | only when `OPENRAL_COMPLIANCE_DIR` is set |

Put the directory on storage that survives a re-image of the robot, and back it up: the
five-year duty outlives most SD cards.

## Layout

```
<root>/
  hold                                  present → nothing is deleted (legal hold)
  ship.state                            what `ship` has delivered: lines per segment, hash of the last
  <writer>/                             one per recording process: recorder, runtime, cli
    <retention_class>/
      <YYYY-MM-DD>.jsonl                one record per line, UTC day of the record
      <YYYY-MM-DD>.quarantine           a torn last line found after a power cut
      pruned                            retention has deleted older segments
      head                              hash and segment day of the newest line
      lost_tail                         newest lines found missing at a start: hash and segment day
```

Each line is `{"prev_hash": "<sha256 of the previous line>", "record": {...}}`. The chain
runs across days inside one writer's class; the first line's `prev_hash` is 64 zeros. Each
record carries the `stream_id` of the process that wrote it and a gap-free `seq` within that
stream. So an edited, deleted or reordered line breaks a chain, and a missing record leaves a
`seq` gap — `openral compliance verify` reports both. Nothing follows the newest line, so its
hash is also kept in `head`: `verify` reports newest lines that `head`, or `ship.state`, knew
and the segments no longer hold, until the segment they were lost from passes its retention. It
also reports a segment that is gone without the `retention_delete` record a prune leaves, and a
`ship.state` it cannot read. Another `*.jsonl` file in a class folder, one whose name is not a
day, is not part of the log. 0.4.0 could write records into such a file: `verify` names a file with
records that are in no segment, and nothing else reads it. It also names a folder or a dead link
called `*.jsonl`.

**What a log on the robot cannot show.** The chain has no key. Someone who can write to the
directory can rewrite the segments, `head` and `ship.state` together, and `verify` will find
nothing wrong. It detects accidents: a torn write, a damaged or lost line, a careless edit.
Do not cite it as proof that nobody altered the log on purpose. For that, keep a copy the robot's users cannot change: `ship` the records off the machine, or
note the line counts and head hashes `verify` prints somewhere else and compare them later. A
log written before `head` existed has none until its next record.

Writes are one `O_APPEND` write per line. Records of the safety-decision, trace and incident
classes are `fsync`'d before the recorder moves on, so a power cut can lose at most the line
being written; that torn tail is moved to `.quarantine` on the next start and reported. The
other classes can lose their last seconds, which `verify` then reports as missing newest lines.

## Retention

| Class | Kept at least | Records |
|---|---|---|
| `ai_log_6m` | 184 days | failures, sessions |
| `mr_safety_decision_1y` | 366 days | safety stops, kernel and planner decisions |
| `mr_trace_5y` | 1827 days | interventions, software inventories |
| `incident_10y` | 3653 days | security incidents |
| `telemetry_raw` | 90 days (default) | — |

A robot that boots with a wrong clock (no RTC, before NTP) dates fresh records years back, so
the day in a segment's name does not decide alone. `prune` deletes the oldest segments of a
class, and one only when all of this holds:

- The **next** segment of its class was started longer ago than the floor: the records are older
  than that, whatever their own day says. The day the file was last written must be, too.
- No gap of more than 366 days follows it, up to today, or the day after the last such gap is
  itself past the floor. A gap that long can be a clock that was set. A class that was really
  silent for over a year therefore keeps its older segments until its next record passes the floor.
  While it is silent nothing of it goes at all, and `prune` says so and since when.
- A segment dated in the future (a clock that was ahead) does not hold the ones before it back. It
  counts from the first of its records with a possible date, or from the day after the last such gap
  between those dates. Every later record of the class goes into that same file, so those stay until
  the date in its name.
- It is not the segment with the class's newest line. That one always stays.
- On a robot that ships its log (a collector has accepted at least one record), `ship` has
  delivered everything in it and in the segments before it. `prune` says which ones it keeps for
  this; `prune --include-unshipped` deletes them too. While `ship.state` cannot be read, all are
  kept. If no collector has ever accepted a record (nobody runs `ship`, or every run was refused),
  segments past the floor do go: `prune` then warns, on the console and as
  `compliance_log.undelivered_deleted` in the log, with the number of records no collector is known
  to have. A line `ship` could not read is counted there too; it does not keep its segment.

A record more than 366 days after the newest day of the writer's log, or more than a day before
it, logs `compliance_log.clock_jump`. Deployer policy may keep a class longer, never shorter.
While `<root>/hold` exists nothing is deleted (AI Act Art. 73(6): no alteration before the authorities are informed of a serious incident).
Every deletion is itself recorded as an `intervention` record (`retention_delete`): `diff_ref`
names the segment and `before_digest` is the hash of its last line. The first line still in the
class must chain to that hash, so `verify` also sees a segment that went missing after a prune.
For segments pruned by a release that did not record the hash, it sees only missing segments that
`ship` had delivered, and a class whose newest line is gone.

Personal data is minimised at the source: operators appear only as a pseudonymous
`actor_id`, and no camera frames are logged.

## Interventions and the stop on a lost log

Every e-stop **reset** is recorded as an `intervention` (`estop_reset`), whatever path made it:
the recorder sees the safety latch clear. `openral estop reset --operator NAME` and the
dashboard announce who acted on `/openral/operator_action` (`openral_msgs/OperatorAction`)
just before they act; the record then carries the channel and the operator as
`HMAC-SHA256(identity, $OPENRAL_ACTOR_KEY)` — the deployer keeps the key, so only the deployer
can link the id back to a person. A reset nobody announced (a raw `ros2 service call`, say) is
still recorded, with `channel: unknown` and `legitimate: null`: the Machinery Regulation asks
for evidence of illegitimate interventions too.

The dashboard announces **every** action it runs (ADR-0129): besides a reset, an operator
E-STOP (announced just *after* the stop, so attribution never delays it), a prompt and an
rSkill run are recorded as `override` interventions whose `diff_ref` names the action
(`estop`, `prompt`, `skill_execute:<rskill id>`). An operator jog (#847, dashboard or
`openral jog`) records its opening as a reset (`estop_reset`, detail `jog_start`) and each step
and its end (Done) as an `override` (`jog`, detail `"<joint> <delta>"` or `stop`). Who acted comes from sign-in: through the
robot's tunnel the identity is the openral.com user (the sign-in token's `sub`, with the
token's `jti` in `diff_ref`) and the channel is `remote`; on the robot itself or its LAN it is
the client address and the channel is `dashboard`. Either way the record holds only the
HMAC. An intervention is `legitimate: true` only when the operator is identified (a
pseudonymous id under the deployer's key); without the key, the record names the channel
with `legitimate: null`. Announced `param_set` changes are still recorded as `param_set`
interventions; the dashboard no longer makes free-form parameter writes.

**A machine that cannot keep its safety evidence does not move.** If a record cannot be
written to the log (full disk, read-only filesystem), the recorder sends `/openral/estop`
until the safety kernel confirms it, and a `FailureTrigger(KIND_CONTROLLER, SEVERITY_ABORT)` with
`ControllerEvidence(state="log_write_failed")`; a reset while the log still fails cannot be
recorded and latches again. The recorder warns in its log while the filesystem has under 20 %
free. On `deploy run` the recorder is required: a deploy whose recorder cannot start or exits
(cleanly or not) shuts down, and deactivating it stops the machine
(`ControllerEvidence(state="inactive")`).

## `openral compliance`

| Command | What it does |
|---|---|
| `verify [--partial]` | Detect accidental damage: walk every chain and print its newest hash; exit 1 on a broken link, a `seq` gap or missing newest lines (`--partial` for an exported subset) |
| `inventory [--live]` | The last recorded software inventory (or this host now); safety software marked with its digest |
| `export --out bundle.tar.gz [--class C …] [--since YYYY-MM-DD]` | Whole segments for an authority; the recipient can run `verify --partial` on the unpacked bundle |
| `hold true\|false` | Legal hold on or off |
| `prune [--dry-run] [--include-unshipped]` | Delete what is past retention, recording each deletion. Segments with undelivered records stay on a robot that ships its log, unless `--include-unshipped` |
| `ship [--endpoint URL --serial S --org O]` | Send not-yet-shipped records to an OTLP collector; resumes after an outage, never re-sends an accepted record. Exit 1 when the collector refused a record (it is named; see below), a line is unreadable (named on every run; the lines after it still go), or shipped lines are missing (named by the run that finds it; `verify` keeps reporting it). Exit 0 when the collector cannot be reached or is busy: run it again. Exit 2 on a protocol or URL it cannot use |

All take `--root` (default `$OPENRAL_COMPLIANCE_DIR`). `ship` reads the standard
`OTEL_EXPORTER_OTLP_HEADERS` / `OTEL_EXPORTER_OTLP_PROTOCOL` variables, so a bearer token
for a hosted collector goes in the headers variable. It is sent to a collector outside your own
network only over `https://`; otherwise `ship` sends nothing and exits 2. The same goes for a
password in the endpoint (HTTP only) or in `~/.netrc`, and for headers when
`OTEL_EXPORTER_OTLP_LOGS_ENDPOINT` names another collector than the one `ship` sends to.

A record counts as shipped only when the collector took it: over HTTP a 2xx answer to the POST
itself that is empty or an OTLP response without rejected records, over gRPC an OK without
rejected records. A rejected record, an expired token (401), a wrong path (404), a server error
(500), a redirect or a login page answering 200 is reported, and the record stays unshipped.
The report quotes what the collector said, cut to 200 characters. Masked in it are the values of the
request's own headers, the password in a Basic header or a URL, and anything that looks like a token.

After a refusal `ship` offers the newest records, first the last one of each chain, until about ten
are refused. If the collector takes one, it refused that record and not everything (it may take only
a week of history, say): the record is noted in `ship.state` as refused, and the others go on. Later
runs send the new records first, then try the noted ones again, without naming them, until ten of
them are refused once more. A run in which the collector accepts nothing and refuses noted records
reports that in one line and exits 1: its token may have expired. They never count as shipped:
`prune` keeps their segments, unless `--include-unshipped`. If the collector takes none, it probably
refuses everything: the run stops, and the next one starts at the same record. A token can also
expire during a run, so at the second, fourth, eighth, ... refusal in a row `ship` sends the last
record it delivered once more, and stops if that is refused. Until then good records may be noted as
refused, at most about as many as were refused in a row; later runs deliver them, about ten a run.

Only no answer at all, and the "try again later" ones (HTTP 408, 429, 502, 503 and 504, gRPC
`UNAVAILABLE`, `DEADLINE_EXCEEDED`, `CANCELLED`, `ABORTED`, and `RESOURCE_EXHAUSTED` with a time to
retry), pass as an outage.

`ship.state` remembers the hash of the last delivered line of each segment. When that line is not
where it was (a power cut took it, and new records may be in its place), `ship` sends the segment
again from its first line; the receiver drops duplicates by `record_id` and must answer them with success. The state is saved every
100 records, sent or refused, so a killed run re-sends at most that many. If the file is damaged,
`ship` says so and sends everything again. A `ship.state` of 0.4.0 has only line counts, which do
not show whether lost lines were replaced, so after the update every record is sent once more. Those
the collector now finds too old are noted as refused. A collector that does not drop duplicates by
`record_id` stores them twice.

Run `prune` from a daily timer and `ship` as often as the site's network allows; `verify`
before any export.
