"""A private ROS domain for these tests: they publish real operator prompts.

A deploy on this host runs on a domain up to 101 (``openral_cli._dds_scope``); its reasoner
must never hear one, also when the shell that runs the tests exports that deploy's domain.
"""

from __future__ import annotations

import os

os.environ["ROS_DOMAIN_ID"] = str(110 + os.getpid() % 90)
os.environ["ROS_AUTOMATIC_DISCOVERY_RANGE"] = "LOCALHOST"
