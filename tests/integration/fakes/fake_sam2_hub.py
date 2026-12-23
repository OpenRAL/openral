"""Network-boundary fake of the Hugging Face download of SAM 2's four parts.

`from_pretrained` fetches weights from the Hub, a network boundary CLAUDE.md §1.11 allows a double
at. This one drops the connection once, at the third part, and records what was asked for.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest

__all__ = ["FakeSam2Hub"]


class FakeSam2Hub:
    """Stand in for the four SAM 2 downloads; the first request for ``Sam2Model`` fails."""

    PARTS = ("Sam2VideoModel", "Sam2VideoProcessor", "Sam2Model", "Sam2Processor")

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Replace ``from_pretrained`` on each part for the life of *monkeypatch*."""
        import transformers

        self.requested: list[str] = []
        self._dropped = False
        for part in self.PARTS:
            monkeypatch.setattr(
                getattr(transformers, part), "from_pretrained", staticmethod(self._download(part))
            )

    def _download(self, part: str) -> Callable[..., object]:
        import torch

        def from_pretrained(*_args: object, **_kwargs: object) -> object:
            self.requested.append(part)
            if part == "Sam2Model" and not self._dropped:
                self._dropped = True
                raise OSError("connection dropped")
            return torch.nn.Module()

        return from_pretrained
