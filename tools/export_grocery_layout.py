"""Export upstream's grocery dark store layout to ``scenes/deploy/assets/grocery_dark_store/``.

The OpenAMRobot 2.0 grocery scene (``compose_openamrobot_v2_grocery_mjcf``) reads
``layout.json``: upstream ``openamr-upperbody-sw``'s ``simulation/scenes/grocery/store.py``
``layout()`` output, with the tote's parts expanded and floats rounded to 6 significant
digits. This script writes it from an upstream checkout at the pinned commit (``ea20059``
with #169's ``a9d0451`` cherry-picked), or with ``--check`` compares it to the committed
file, including the recorded ``store_yaml_sha256``.

Usage:
    python tools/export_grocery_layout.py <upperbody-sw checkout> [--check]

It imports the checkout's ``store.py``: point it only at a clone you trust.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

LAYOUT = Path(__file__).resolve().parents[1] / "scenes/deploy/assets/grocery_dark_store/layout.json"
SOURCE = {
    "repository": "openAMRobot/openamr-upperbody-sw",
    "commit": "ea2005923d28b5c8f98ebd5c4deacb77b2c3cfd8",
    "patches": ["a9d0451420ce46c589dd16d5f6fa40cc1362b059"],
    "generator": "simulation/scenes/grocery/store.py layout()",
    "licence": "MIT",
    "copyright": "Copyright (c) 2021-2026 OpenAMRobot (Botshare LTD)",
}


def _round(v: Any) -> Any:  # reason: walks arbitrary JSON values
    if isinstance(v, float):
        return float(f"{v:.6g}")
    if isinstance(v, list | tuple):
        return [_round(x) for x in v]
    if isinstance(v, dict):
        return {k: _round(x) for k, x in v.items()}
    return v


def export(checkout: Path) -> str:
    """The ``layout.json`` text for the ``store.py`` / ``store.yaml`` in ``checkout``."""
    grocery = checkout / "simulation/scenes/grocery"
    spec = importlib.util.spec_from_file_location("store", grocery / "store.py")
    if spec is None or spec.loader is None:
        raise SystemExit(f"no store.py under {grocery}")
    st = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(st)
    lay = st.layout(st.load())

    def clean(e: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in e.items() if k != "role"}

    tote = lay["tote"]
    parts = st.tote_parts(tote["size"], tote["wall"])
    yaml_sha = hashlib.sha256((grocery / "store.yaml").read_bytes()).hexdigest()
    data = _round(
        {
            "source": {**SOURCE, "store_yaml_sha256": yaml_sha},
            "static": [clean(e) for g in ("shelves", "fillers", "packing") for e in lay[g]],
            "markings": [clean(e) for e in lay["markings"]],
            "lights": [{"pos": li["pos"], "dir": li["dir"]} for li in lay["lights"]],
            "tote": {
                **clean(tote),
                "parts": [{"name": n, "size": s, "pos": c} for n, s, c in parts],
            },
            "product": clean(lay["product"]),
        }
    )
    # One entry per line, so an upstream change diffs per shelf board or filler.
    lines = ["{"]
    for i, (key, value) in enumerate(data.items()):
        end = "," if i < len(data) - 1 else ""
        if isinstance(value, list):
            lines.append(f' "{key}": [')
            lines += [
                "  " + json.dumps(e) + ("," if j < len(value) - 1 else "")
                for j, e in enumerate(value)
            ]
            lines.append(" ]" + end)
        else:
            lines.append(f' "{key}": {json.dumps(value)}{end}')
    return "\n".join([*lines, "}"]) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("checkout", type=Path, help="openamr-upperbody-sw checkout at the pin")
    parser.add_argument("--check", action="store_true", help="compare, do not write")
    args = parser.parse_args()
    text = export(args.checkout)
    if args.check:
        if LAYOUT.read_text() != text:
            print(f"{LAYOUT} differs from the export of {args.checkout}", file=sys.stderr)
            return 1
        print(f"{LAYOUT} matches {args.checkout}")
        return 0
    LAYOUT.write_text(text)
    print(f"wrote {LAYOUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
