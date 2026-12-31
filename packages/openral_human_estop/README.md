# openral_human_estop

Human-driven E-stop forwarder (reasoner + supervisor graph spec §5 bullet 2). `forwarder_node`
subscribes to a high-level `/openral/human_estop` request (from the dashboard,
a voice/prompt channel, or any operator UI) and republishes it onto the canonical
`/openral/estop` topic, alongside a `FailureTrigger(KIND_HUMAN, SEVERITY_ABORT,
HumanEvidence)` on `/openral/failure/safety` so the reasoner records a structured
human-abort event. The stop is repeated until the safety kernel confirms it
([`StopRepeater`](../openral_safety_watchdog/README.md#a-stop-is-repeated-until-the-kernel-has-it)).

```
operator UI / voice / Slack adapter ──/openral/human_estop──▶ forwarder_node ──▶ /openral/estop (+ /openral/failure/safety)
```

It is separate from the hardware/deadman sources in
[`openral_safety_watchdog`](../openral_safety_watchdog/): a software stop and a
deadman timeout are different evidence channels, and its own process means a
stuck UI can't wedge the brake path.
`/openral/estop` is latching — recovery is only via `/openral/estop_reset`
(`std_srvs/Trigger`, served by `openral_safety`'s supervisor node and by the C++
kernel; CLAUDE.md §1.1, §3).

**An operator UI on another machine is an addition, never the only stop.** While the network is out
a press there does nothing, and the robot moves on
([measured](../../docs/reference/ros-graph-security.md)). Keep a hardware e-stop wired to the robot
within reach.

## Bringup

Spawned by `packages/openral_rskill_ros/launch/deploy_e2e.launch.py` (the
launch behind `openral deploy sim|run`) in both `hal_mode:=sim` and
`hal_mode:=real`, as `/openral_human_estop_forwarder`, and
driven to ACTIVE by `tools/lifecycle_autostart.py`. A real robot's driver starts only after it, and
the deploy ends if it does not start; in simulation that is an ERROR. If it dies later, the deadman
stops the robot ([what happens when one dies](../openral_safety_watchdog/README.md#bringup)).

## Producers

**No node in this repository publishes `/openral/human_estop` today.** The
dashboard's stop button publishes `/openral/estop` directly, through
`openral_observability.dashboard.estop_publisher`. This forwarder exists for
external operator adapters — a UI, a voice channel, a chat bridge — which are
out of tree; it runs with the graph so such an adapter can attach without a relaunch. Its presence is not evidence that a software stop button is wired.

### An adapter repeats its press until the kernel confirms it

**A press sent before the connection to the forwarder is up is lost, and nothing logs it. So repeat
it.** The topic is VOLATILE, and DDS took up to about 3 s to connect a new forwarder (measured on Fast
DDS). A subscriber count does not help: it still includes a forwarder that has crashed. Send the press
again until the kernel shows a stop that is newer than the press, or has released one, and tell the
operator while it does not. Without the second, a missed status could undo a person's reset:

```python
"""One operator stop. A real adapter creates its node at start-up, not at the press."""

import os
import time

import rclpy
from openral_core.dds_loopback import bind_robot_graph
from openral_core.stop_epoch import KernelStatus, StopAcknowledgement
from openral_msgs.msg import EstopCleared, SafetyStatus
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import Empty

bind_robot_graph(os.environ)  # as the robot's nodes do; without it Cyclone DDS reaches none of them
rclpy.init()
node = rclpy.create_node("my_stop_adapter")
status = KernelStatus(received=0, latched=False, stop_epoch=0)


def on_status(msg: SafetyStatus) -> None:
    global status
    status = KernelStatus(status.received + 1, msg.latched, msg.stop_epoch)


def on_cleared(msg: EstopCleared) -> None:
    global released
    released = released or stop.by_release(msg.stop_epoch, msg.reason)


button = node.create_publisher(Empty, "/openral/human_estop", 10)
durable = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
node.create_subscription(SafetyStatus, "/openral/safety_status", on_status, durable)
node.create_subscription(EstopCleared, "/openral/estop_cleared", on_cleared, 10)

stop, released = StopAcknowledgement(status), False
pressed_at = time.monotonic()
while not (stop.by(status) or released):
    button.publish(Empty())
    rclpy.spin_once(node, timeout_sec=0.2)
    if time.monotonic() - pressed_at > 2.0:
        print("NOT CONFIRMED: use the hardware E-stop. Still sending.", flush=True)
print("The safety kernel has stopped the robot.", flush=True)
```

Every message stops the robot. Messages at most 1 s apart are one press and get one
`FailureTrigger`; after a release by the kernel, or a longer pause, the next one is a new press.

The adapter needs the robot's `ROS_DOMAIN_ID`: start it in a terminal where you first ran
`eval "$(openral deploy env --robot <robot_id>)"`. **An adapter made before OpenRAL bound its graph to
this computer needs that line or the `bind_robot_graph` call too**, or its stop reaches nobody.

An adapter without ROS can call the dashboard's `POST /api/actions/estop` instead. It repeats in the
same way and answers whether the kernel has confirmed the stop.

## Parameters

| Parameter | Default | Meaning |
|---|---|---|
| `channel_label` | `"unknown_human_channel"` | Free-text tag placed on the emitted `HumanEvidence` as its **`actor`** (e.g. `"dashboard"`, `"slack"`, `"voice"`). The deploy graph leaves it at the default, because naming a channel would assert a producer that does not exist; an adapter that owns the topic should set it. |

The emitted `evidence_json` is `{"kind": "human", "actor": <channel_label>, "reason": "human_estop"}` (`"read_interrupted"` when the node ended, a signal cut off its last look, and it stops for a press that nobody saw) — it validates against `openral_core.HumanEvidence`, whose `actor` is required and which forbids extra keys.

## Tests

* `test/test_forwarder_node.py` — real lifecycle node + real `openral_msgs` IDL:
  `/openral/human_estop` → `/openral/estop` + `FailureTrigger(KIND_HUMAN)`.
* `tests/integration/test_human_estop_adapter_live.py` — the adapter above, as printed, against the
  real forwarder and safety kernel, with its first two messages lost.
* `tests/integration/test_estop_watchdog_graph_live.py` — the forwarder in a
  real multi-process deploy-shaped graph, alongside the deadman watchdog.
