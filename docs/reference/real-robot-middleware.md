# Middleware on a real robot

ROS 2 programs talk through a middleware. Two are common: **Fast DDS**, which ROS 2 Jazzy uses
when nothing is set, and **Cyclone DDS**, which the OpenRAL images set. For a real robot use
Cyclone DDS. `openral deploy run` warns when it does not. It changes nothing by itself, and a
simulation runs on either.

## What can happen on Fast DDS

- **A killed program can make the others hang.** Programs on one computer share memory with locks
  in it. One that is killed while it holds such a lock leaves it locked. Others then wait for it,
  the e-stop programs included.
- **Two programs may not find each other again** after a break of more than 20 s, for example a
  suspended program or a pulled network cable. Both look healthy. An e-stop pressed in one is then
  not heard by the other.

Both were seen in tests with Jazzy's Fast DDS. The same tests on Cyclone DDS showed neither. That
is no proof that Cyclone cannot do it.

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

Then start the deploy again. The line `dds_transport_ready: rmw=rmw_cyclonedds_cpp` confirms it.

## Measured

40 depth clouds of 2.8 MB sent on one computer, Cyclone DDS:

| `net.core.rmem_max` | arrived |
| --- | --- |
| 208 kB (emulated through Cyclone's own setting) | 2 of 40 |
| 4 MB | 40 of 40 |

When clouds are missing, the safety kernel refuses motion that needs them
(`DROP_VOXEL_UNAVAILABLE`). That is safe, but the robot stands still.

Not measured: a Jetson, and a camera on another computer than the safety kernel. One older report
is still open: on Cyclone, `ros2 launch` sometimes failed while it started the prompt router. That
shows at the start of a deploy, before the robot moves. Please open an issue if you see it.

Fast DDS stays usable, also for a real robot. It then needs the profile described in
[DDS transport for large messages](dds-large-messages.md), which the deploy sets itself.
