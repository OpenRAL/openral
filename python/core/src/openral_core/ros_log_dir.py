"""A log folder ROS can start with, for a process that has to be able to stop the robot."""

from __future__ import annotations

import os
import tempfile

__all__ = ["writable_ros_log_dir"]


def writable_ros_log_dir() -> dict[str, str]:
    """``ROS_LOG_DIR`` for a stop when ROS's own log folder cannot take a file, else empty.

    ``rcl`` refuses to initialise without one, so on a full or read-only disk no E-STOP source
    would start. Call before ``rclpy.init()``: ``os.environ.update(writable_ros_log_dir())``.

    Example:
        >>> set(writable_ros_log_dir()) <= {"ROS_LOG_DIR"}
        True
    """
    home = os.environ.get("ROS_HOME") or os.path.join(os.path.expanduser("~"), ".ros")
    own = os.environ.get("ROS_LOG_DIR") or os.path.join(home, "log")
    for folder in (own, "/dev/shm", "/run", "/tmp"):
        try:
            if folder == own:
                os.makedirs(folder, exist_ok=True)
            fd, probe = tempfile.mkstemp(prefix=".openral-", dir=folder)
            os.close(fd)
            os.unlink(probe)
        except OSError:
            continue
        return {} if folder == own else {"ROS_LOG_DIR": folder}
    return {}
