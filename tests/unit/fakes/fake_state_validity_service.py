"""Process-boundary fake of move_group's ``/check_state_validity`` service.

CLAUDE.md §1.11 boundary double: the rSkill runner asks a separate ``move_group`` process
whether the monitored state collides (``moveit_msgs/srv/GetStateValidity``). This serves the
real IDL on a real rclpy node, answering with the reply the test sets (``valid`` and the
contact pairs), so the runner's own client, ``_station_call`` and the contact filter run
unchanged. It never computes a collision: the reply is whatever the test sets.
"""

from __future__ import annotations

import threading
from typing import Any


class FakeStateValidityService:
    """Serves ``/check_state_validity`` on ``node`` with the reply set in ``answer``.

    Example:
        >>> # fake = FakeStateValidityService(node)  # needs a live rclpy node
        >>> # fake.answer(valid=False, contacts=[("Tote", "finger")])
    """

    def __init__(self, node: Any) -> None:
        from moveit_msgs.srv import GetStateValidity

        self._lock = threading.Lock()
        self._valid = True
        self._contacts: list[tuple[str, str]] = []
        self.requests: list[Any] = []
        self._service = node.create_service(GetStateValidity, "/check_state_validity", self._serve)

    def answer(self, *, valid: bool, contacts: list[tuple[str, str]] | None = None) -> None:
        """Set the reply: ``valid`` and the colliding body pairs."""
        with self._lock:
            self._valid = valid
            self._contacts = list(contacts or [])

    def _serve(self, request: Any, response: Any) -> Any:
        from moveit_msgs.msg import ContactInformation

        with self._lock:
            self.requests.append(request)
            response.valid = self._valid
            response.contacts = [
                ContactInformation(contact_body_1=a, contact_body_2=b) for a, b in self._contacts
            ]
        return response
