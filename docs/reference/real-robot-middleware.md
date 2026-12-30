# Middleware on a real robot

ROS 2 programs talk through a middleware. Two are common: **Fast DDS**, which ROS 2 Jazzy uses
when nothing is set, and **Cyclone DDS**, which the OpenRAL images set. For a real robot use
Cyclone DDS. `openral deploy run` warns when it does not. It changes nothing by itself, and a
simulation runs on either.

## How they compare

| | Fast DDS | Cyclone DDS as OpenRAL sets it |
| --- | --- | --- |
| **A program is killed at the wrong moment** | Others can wait for ever, the e-stop programs included. The killed program leaves an empty file in `/dev/shm`, and whoever opens it waits. Seen by itself once. | Does not use these files. |
| **A stop pressed right after a break** of 12 to 25 s (a frozen computer, a cable out) | Heard within 0.35 s, 75 of 75. In one of 33 other rounds two test programs never found each other again. | Heard at once, 20 of 20. |
| **Programs on one computer** | No limit found: 50 of 50 start. | 99. |
| **Large depth clouds** | Arrive, with the profile that the deploy sets. | Arrive with a larger network buffer, see step 3. |

While the connection is out, no stop arrives on either, and one pressed then can be lost. Use the
robot's hardware stop, and press the software stop again until it is confirmed. After such a break,
restart the deploy.

**Cyclone needs OpenRAL's settings.** With its own defaults a stop pressed after a break was
heard about 7 s late in 40 of 130 tries, and only 32 programs per computer get a ROS node. The next
one ends with `error creating node: error not set`, whichever it is. The settings are:

- 99 programs instead of 32 (`MaxAutoParticipantIndex` 99). A deploy with Nav2 has about 35.
- An announcement every second instead of every 8 s (`SPDPInterval`).
- A receive buffer of up to 4 MB instead of 1 MB (`SocketReceiveBufferSize`). The computer must
  allow it, see step 3.

Every `openral` command sets them, also for the deploy it starts. So do, on a graph that stays on
this computer, OpenRAL's watchdog, pendant, human E-stop, compliance and HAL nodes and its launch
files. Any other program you start by hand needs step 4, and so do those on a graph over the
network: without it **the program may not start beside a large deploy**. The cost is a little CPU: 50 idle nodes used 13 % of one core of a 2.1 GHz Xeon.

## Switch to Cyclone DDS

1. Install it once:

    ```bash
    sudo apt install ros-$ROS_DISTRO-rmw-cyclonedds-cpp
    ```

2. In **every** terminal and service that talks to the robot, before anything starts:

    ```bash
    export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
    ```

    Put it in `~/.bashrc` or the service file, so that no terminal is forgotten. With two
    different middlewares, topics mostly work but services do not: `openral estop reset` gets no
    answer, although the reset may have happened.

3. On a robot with cameras, give the network a larger buffer. Cyclone sends an image or a depth
   cloud in many pieces, and Ubuntu's standard buffer (212992 bytes) overflows:

    ```bash
    echo net.core.rmem_max=4194304 | sudo tee /etc/sysctl.d/60-openral.conf
    sudo sysctl --system
    ```

    A container uses the setting of its host.

4. In a terminal where you start a ROS program **without** `openral`, a stop button of your own or
   `ros2 topic` for example:

    ```bash
    eval "$(openral deploy env --robot <robot_id>)"      # a sim: openral deploy env
    ```

    Without it the program starts without an error and **a stop pressed on it does nothing**: it
    is not on the robot's ROS domain, or not bound to this computer as the robot is
    ([the loopback binding](ros-graph-security.md#the-loopback-binding)). The line also holds the
    settings above. Run it again after a reboot. Then press the stop once and see that the robot reports it, before you rely on it.

    If you have a `CYCLONEDDS_URI` of your own, OpenRAL adds only the binding to it: add these
    settings yourself, or the 33rd program does not start:

    ```xml
    <CycloneDDS><Domain><Discovery><MaxAutoParticipantIndex>99</MaxAutoParticipantIndex><SPDPInterval>1s</SPDPInterval></Discovery><Internal><SocketReceiveBufferSize max="4MB"/></Internal></Domain></CycloneDDS>
    ```

    `openral deploy run` warns when one of the first two is missing. It does not check the
    values.

Then start the deploy again. The line `dds_transport_ready: rmw=rmw_cyclonedds_cpp` confirms it.

## Measured

40 depth clouds of 2.8 MB sent on one computer, Cyclone DDS with best-effort topics:

| `net.core.rmem_max` | arrived |
| --- | --- |
| 208 kB (emulated through Cyclone's own setting) | 2 of 40 |
| 4 MB | 40 of 40 |

That was one cloud at a time. By itself Cyclone takes only 1 MB, whatever the computer allows.
OpenRAL's setting lets it take all 4 MB, for several clouds at once.

The [older table](dds-large-messages.md) says 31 of 40. That was another computer, and its buffer
was not noted. How many arrive with a small buffer depends on how fast the reader is.

When clouds are missing, the safety kernel refuses motion that needs them
(`DROP_VOXEL_UNAVAILABLE`). That is safe, but the robot stands still.

A whole simulated deploy (Galaxea A1, 12 programs, up to 15 while it starts) was started again and
again on Cyclone with OpenRAL's settings, on one computer:

| | came up completely |
| --- | --- |
| idle computer, and with four busy programs beside it | 30 of 32 |
| with 30 other ROS programs running first, 42 in all | 3 of 3 |

The other two were not finished when the test ended them after 150 s: the computer was busy with
other work, and the skill runner was still loading. No start failed.

Not measured: a Jetson, and a camera on another computer than the safety kernel.

Fast DDS stays usable, also for a real robot. It then needs the profile described in
[DDS transport for large messages](dds-large-messages.md), which the deploy sets itself.
