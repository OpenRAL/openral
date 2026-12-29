"""A model sidecar on a loopback ZMQ socket that gives the replies it was handed."""

from __future__ import annotations

import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager

import pytest


@contextmanager
def scripted_sidecar(
    answers: list[tuple[float, bytes]],
) -> Iterator[tuple[int, list[str]]]:
    """A server that answers the next request with the next (delay, reply); the asked ops."""
    msgpack = pytest.importorskip("msgpack")
    zmq = pytest.importorskip("zmq")
    socket = zmq.Context.instance().socket(zmq.REP)
    port = socket.bind_to_random_port("tcp://127.0.0.1")
    asked: list[str] = []

    def serve() -> None:
        for delay, reply in answers:
            if not socket.poll(5_000):
                return
            asked.append(msgpack.unpackb(socket.recv(), raw=False)["op"])
            time.sleep(delay)
            socket.send(reply)

    worker = threading.Thread(target=serve, daemon=True)
    worker.start()
    try:
        yield port, asked
    finally:
        worker.join(timeout=10)
        socket.close(linger=0)
