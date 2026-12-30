"""One readable line for a file that does not load, in place of a traceback."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import yaml
from openral_core.exceptions import ROSConfigError
from pydantic import ValidationError

__all__ = ["readable_load_errors"]


@contextmanager
def readable_load_errors(path: Path, *, what: str = "") -> Iterator[None]:
    """Turn what loading ``path`` raises for its content into a ``ROSConfigError``.

    One part per problem, with the key it is about, and the file named once.

    Args:
        path: The file that is loaded inside the ``with`` block.
        what: Names the file in the message, e.g. ``--config scene.yaml``; default: ``path``.

    Raises:
        ROSConfigError: The file is no YAML or UTF-8 text, it does not fit its schema, or it or a
            file it names cannot be opened.

    Example:
        >>> from openral_core import RobotDescription
        >>> with readable_load_errors(Path("robot.yaml")):
        ...     RobotDescription.model_validate({})  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        openral_core.exceptions.ROSConfigError: failed to load robot.yaml: name: Field required; ...
    """
    try:
        yield
    except ValidationError as exc:
        # A message may start with the file (``_StrictKeys``).
        detail = "; ".join(
            (".".join(map(str, e["loc"])) + ": " if e["loc"] else "")
            + e["msg"].replace(f"{path}: ", "")
            for e in exc.errors()
        )
    except UnicodeDecodeError as exc:
        detail = f"not UTF-8 text: {exc}"
    except OSError as exc:  # also of a file it names, such as an imported robot
        detail = f"{exc.strerror or exc}: {exc.filename}" if exc.filename else str(exc)
    except yaml.YAMLError as exc:
        detail = "not valid YAML: " + " ".join(str(exc).replace(f'in "{path}", ', "").split())
    else:
        return
    raise ROSConfigError(f"failed to load {what or path}: {detail}")
