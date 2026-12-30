"""Serial-boundary fake of lerobot's ``SerialMotorsBus`` for the SO-100/SO-101 e-stop.

CLAUDE.md §1.11 boundary double: the SO-100/SO-101 follower's servos sit
behind a USB-serial Feetech bus no CI box has. This fake stands in for the
bus object lerobot's ``SOFollower`` exposes as ``robot.bus`` — the register
I/O surface ``SO100FollowerHAL.estop`` drives (``write`` / ``read`` of
``Torque_Enable``, ``ping`` at connect). It keeps
real per-servo register state and records every transaction, so tests assert
on what reached each servo rather than on mock bookkeeping.

Failure injection mirrors what the real bus raises (lerobot 0.7 rustypot-backed
``SerialMotorsBus.write`` / ``read``): ``ConnectionError`` when a servo sends no
status packet (dark servo, unplugged cable), and a register that silently keeps
its value (``stuck_torque``) for the read-back check.
"""

from __future__ import annotations

from dataclasses import dataclass, field

#: The SO-100/SO-101 follower's servo names, in lerobot's bus order.
SO_FOLLOWER_MOTORS: tuple[str, ...] = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)


@dataclass
class FakeFeetechBus:
    """Per-servo ``Torque_Enable`` register state behind a fake serial port.

    Args:
        dark: Servos that answer no packet: every ``write``/``read`` raises
            ``ConnectionError``, as lerobot does after its retries.
        stuck_torque: Servos that acknowledge the ``Torque_Enable`` write but
            keep reading back ``1`` (a write that did not take).
        unreadable: Servos whose write is acknowledged but whose read-back
            raises ``ConnectionError``.
    """

    dark: frozenset[str] = frozenset()
    stuck_torque: frozenset[str] = frozenset()
    unreadable: frozenset[str] = frozenset()
    #: lerobot ``SerialMotorsBus.default_baudrate`` (the rate the torque watcher opens at).
    default_baudrate: int = 1_000_000
    torque: dict[str, int] = field(default_factory=lambda: dict.fromkeys(SO_FOLLOWER_MOTORS, 1))
    writes: list[tuple[str, str, int]] = field(default_factory=list)
    reads: list[tuple[str, str]] = field(default_factory=list)
    #: Raw encoder ticks; the power-up ``Goal_Position`` of a real STS3215 is 0.
    present: dict[str, int] = field(
        default_factory=lambda: {m: 2048 + 100 * i for i, m in enumerate(SO_FOLLOWER_MOTORS)}
    )
    goal: dict[str, int] = field(default_factory=lambda: dict.fromkeys(SO_FOLLOWER_MOTORS, 0))
    #: Servos whose ``Goal_Position`` write is acknowledged but does not take.
    stuck_goal: frozenset[str] = frozenset()
    #: ``Torque_Limit``; the power-up value is ``Max_Torque_Limit``.
    limit: dict[str, int] = field(default_factory=lambda: dict.fromkeys(SO_FOLLOWER_MOTORS, 1000))
    max_limit: dict[str, int] = field(
        default_factory=lambda: dict.fromkeys(SO_FOLLOWER_MOTORS, 1000)
    )
    #: Servos whose ``Torque_Limit`` write is acknowledged but does not take.
    stuck_limit: frozenset[str] = frozenset()
    #: ``Goal_Position`` of each servo at the moment its torque was enabled.
    goal_at_enable: dict[str, int] = field(default_factory=dict)

    @property
    def motors(self) -> dict[str, int]:
        """Motor name → id, the shape lerobot's ``MotorsBus.motors`` keys by."""
        return {name: i + 1 for i, name in enumerate(SO_FOLLOWER_MOTORS)}

    def ping(self, motor: str, num_retry: int = 0) -> int | None:
        """Return the STS3215 model number, or ``None`` for a dark servo."""
        del num_retry
        return None if motor in self.dark else 777

    def write(
        self,
        data_name: str,
        motor: str,
        value: int,
        *,
        normalize: bool = True,
        num_retry: int = 0,
    ) -> None:
        """Write one register; raises ``ConnectionError`` for a dark servo."""
        del normalize, num_retry
        if motor in self.dark:
            raise ConnectionError(f"[TxRxResult] There is no status packet! ({motor})")
        self.writes.append((data_name, motor, int(value)))
        if data_name == "Torque_Enable" and motor not in self.stuck_torque:
            self.torque[motor] = int(value)
        if data_name == "Goal_Position" and motor not in self.stuck_goal:
            self.goal[motor] = int(value)
        if data_name == "Torque_Limit" and motor not in self.stuck_limit:
            self.limit[motor] = int(value)

    def enable_torque(self, motors: str | list[str] | None = None, num_retry: int = 0) -> None:
        """lerobot's torque-on: ``Torque_Enable=1`` per motor (records the goal it drives to)."""
        names = (
            list(self.motors) if motors is None else [motors] if isinstance(motors, str) else motors
        )
        for motor in names:
            self.goal_at_enable[motor] = self.goal[motor]
            self.write("Torque_Enable", motor, 1, normalize=False, num_retry=num_retry)

    def read(
        self,
        data_name: str,
        motor: str,
        *,
        normalize: bool = True,
        num_retry: int = 0,
    ) -> int:
        """Read one register; raises ``ConnectionError`` for a dark/unreadable servo."""
        del normalize, num_retry
        if motor in self.dark or motor in self.unreadable:
            raise ConnectionError(f"[TxRxResult] There is no status packet! ({motor})")
        self.reads.append((data_name, motor))
        registers = {"Torque_Enable": self.torque, "Present_Position": self.present}
        registers["Goal_Position"] = self.goal
        registers |= {"Torque_Limit": self.limit, "Max_Torque_Limit": self.max_limit}
        if data_name not in registers:
            raise KeyError(data_name)
        return registers[data_name][motor]
