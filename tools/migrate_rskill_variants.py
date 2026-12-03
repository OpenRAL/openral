#!/usr/bin/env python3
"""tools/migrate_rskill_variants.py — one-off ADR-0139 migration: dtype-free rSkill ids.

ADR-0139 moves an rSkill's precision out of its Hub id and into
``quantization.dtype`` / ``quantization.variants``. This tool does the
mechanical part, in three stages:

::

    # 1. Plan: read the in-tree manifests, write tools/rskill_id_migration.json
    #    (old id -> new id, the quantized rSkills' restructuring, the retired ones).
    uv run python tools/migrate_rskill_variants.py plan

    # 2. Rewrite the tree from the plan: rename ids everywhere, rename folders
    #    named after an id, restructure the quantized manifests (load-time and
    #    pre-quantized packs), and remove retired rSkills. Idempotent: a manifest
    #    that already declares variants is left alone. Review with `git diff`.
    uv run python tools/migrate_rskill_variants.py rewrite-tree

    # 3. Hub: rename every repo with HfApi.move_repo (history kept, the old id
    #    redirects) and point retired repos at their successor. Dry run unless
    #    --apply. Run it BEFORE the in-tree rename merges: old ids keep resolving
    #    through the redirect, so master works on both sides of the merge.
    uv run python tools/migrate_rskill_variants.py hub            # print only
    uv run python tools/migrate_rskill_variants.py hub --apply    # needs HF_TOKEN

Pre-quantized packs (``weights_uri`` pointing at the rSkill's own repo, shape
``pack`` in the plan) become a full-precision default plus an ``int4`` variant whose
weights are the pack's pinned Hub revision: ``weights_uri`` moves to the pinned
upstream checkpoint (``source_repo``; an unpinned one is pinned to its current
commit, read-only), and the old pin becomes ``variants.int4.weights_uri``. The pack
files stay where they are on the Hub; the variant names that commit.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
PLAN_PATH = REPO_ROOT / "tools" / "rskill_id_migration.json"
sys.path.insert(0, str(REPO_ROOT / "python" / "core" / "src"))

# The LingBot-VLA 2 sidecar rSkill duplicates the in-process one (decided 2026-12-01).
RETIRE = {
    "OpenRAL/rskill-lingbot_vla2-aloha_agilex-robotwin-nf4": (
        "OpenRAL/rskill-lingbot_vla_v2-aloha_agilex-robotwin"
    ),
}
_SUB_16 = {"int4", "int8"}
# Text files the id rename touches; generated schema exports are rebuilt instead.
_TEXT_SUFFIXES = {".py", ".yaml", ".yml", ".md", ".json", ".toml", ".txt", ".sh", ".launch", ".xml"}
_SKIP_DIRS = {".git", ".venv", "node_modules", "build", "install", "log", "__pycache__"}


def _manifests() -> list[tuple[Path, Any]]:
    from openral_rskill.loader import load_rskill_manifest

    out = []
    for f in sorted((REPO_ROOT / "rskills").glob("*/rskill.yaml")):
        if f.parent.name != "template":
            out.append((f.parent, load_rskill_manifest(str(f.parent))))
    return out


def _strip(name: str) -> str:
    return name.rsplit("-", 1)[0]


def _self_hosted(m: Any) -> bool:
    """``weights_uri`` points at the rSkill's own Hub repo."""
    return bool(m.weights_uri) and m.weights_uri.split("@")[0] == f"hf://{m.name}"


def cmd_plan() -> None:
    """Write PLAN_PATH from the current (legacy) tree."""
    from openral_core import repo_name_has_dtype_segment

    renames: dict[str, str] = {}
    quantized: dict[str, dict[str, Any]] = {}
    for d, m in _manifests():
        if m.name in RETIRE:
            continue
        if repo_name_has_dtype_segment(m.name):
            renames[m.name] = _strip(m.name)
        q = m.quantization
        if q.dtype.value not in _SUB_16:
            continue
        stored = str(q.extra.get("stored_dtype", "bf16"))
        pack = _self_hosted(m) and "stored_dtype" not in q.extra
        quantized[m.name] = {
            "dir": d.name,
            "shape": "pack" if pack else "load_time",
            "default": stored,
            "variant": q.dtype.value,
            "benchmarks": dict(m.benchmarks),
        }
    if len(set(renames.values())) != len(renames):
        sys.exit("plan: two rSkills would get the same id")
    plan = {
        "adr": "ADR-0139",
        "renames": renames,
        "retire": RETIRE,
        "quantized": quantized,
    }
    PLAN_PATH.write_text(json.dumps(plan, indent=2, ensure_ascii=False) + "\n")
    print(
        f"plan: {len(renames)} renames, {len(quantized)} quantized "
        f"({sum(v['shape'] == 'pack' for v in quantized.values())} packs), "
        f"{len(RETIRE)} retired -> {PLAN_PATH.relative_to(REPO_ROOT)}"
    )


def _load_plan() -> dict[str, Any]:
    if not PLAN_PATH.exists():
        sys.exit(f"no plan at {PLAN_PATH}; run `plan` first")
    plan: dict[str, Any] = json.loads(PLAN_PATH.read_text())
    return plan


def _restructure_load_time(path: Path, entry: dict[str, Any]) -> bool:
    """Rewrite one load-time quantized manifest: bf16 default + its variant.

    ``quantization.dtype`` becomes the stored precision (open-loadable), the old
    dtype becomes ``variants`` + ``pro_default``, and recorded ``benchmarks`` move
    onto the variant they were measured at (CLAUDE.md §1.4).
    """
    text = path.read_text()
    if re.search(r"(?m)^  variants:", text):
        return False
    variant, default = entry["variant"], entry["default"]
    text, n = re.subn(
        r'(?m)^(  dtype: *)"?' + variant + r'"?(.*)$',
        rf'\1"{default}"\2',
        text,
        count=1,
    )
    if n != 1:
        raise SystemExit(f"{path}: no `quantization.dtype: {variant}` line")
    bench = entry["benchmarks"]
    block = ["  variants:", f"    {variant}:" if bench else f"    {variant}: {{}}"]
    if bench:
        block += ["      benchmarks:", *(f"        {k}: {v}" for k, v in bench.items())]
    block.append(f'  pro_default: "{variant}"')
    text = _insert_in_quantization_block(text, block)
    if bench:
        text, n = re.subn(r"(?m)^benchmarks:\n(?:  [^\n]*\n)+", "benchmarks: {}\n", text, count=1)
        if n != 1:
            raise SystemExit(f"{path}: benchmarks block not found")
    path.write_text(text)
    return True


def _insert_in_quantization_block(text: str, block: list[str]) -> str:
    """Insert ``block`` after the last indented, non-comment line of ``quantization:``."""
    lines = text.split("\n")
    start = lines.index("quantization:")
    last = start
    for i in range(start + 1, len(lines)):
        line = lines[i]
        if line and not line.startswith((" ", "#")):
            break
        if line.startswith("  ") and not line.lstrip().startswith("#"):
            last = i
    lines[last + 1 : last + 1] = block
    return "\n".join(lines)


def _pinned(uri: str) -> str:
    """``hf://org/repo[@rev]`` pinned to a commit sha (resolves an unpinned one, read-only)."""
    repo, _, rev = uri.removeprefix("hf://").partition("@")
    if re.fullmatch(r"[0-9a-f]{40}", rev):
        return uri
    from huggingface_hub import HfApi

    sha = HfApi().model_info(repo, revision=rev or None).sha
    return f"hf://{repo}@{sha}"


def _restructure_pack(path: Path, entry: dict[str, Any]) -> bool:
    """Rewrite one pre-quantized pack manifest: upstream default + its pack as a variant.

    ``quantization.dtype`` becomes the upstream precision, ``weights_uri`` the pinned
    upstream checkpoint, and the old self-hosted pin ``variants.<dtype>.weights_uri``
    with ``pro_default``. Recorded ``benchmarks`` move onto the variant (CLAUDE.md
    §1.4); ``policy_extras.prequantized_nf4`` goes (the variant's own weights_uri says
    the same). A manifest that already declares variants is left alone.
    """
    text = path.read_text()
    if re.search(r"(?m)^  variants:", text):
        return False
    variant, default = entry["variant"], entry["default"]
    pack = re.search(r'(?m)^weights_uri: *"(hf://[^"]+)"', text)
    source = re.search(r'(?m)^source_repo: *"(hf://[^"]+)"', text)
    if pack is None or source is None:
        raise SystemExit(f"{path}: needs a quoted hf:// weights_uri and source_repo")
    upstream = _pinned(source.group(1))
    text = text.replace(source.group(0), f'source_repo: "{upstream}"', 1)
    text = text.replace(pack.group(0), f'weights_uri: "{upstream}"', 1)
    text, n = re.subn(
        r'(?m)^(  dtype: *)"?' + variant + r'"?(.*)$', rf'\1"{default}"\2', text, count=1
    )
    if n != 1:
        raise SystemExit(f"{path}: no `quantization.dtype: {variant}` line")
    bench = entry["benchmarks"]
    block = ["  variants:", f"    {variant}:", f'      weights_uri: "{pack.group(1)}"']
    if bench:
        block += ["      benchmarks:", *(f"        {k}: {v}" for k, v in bench.items())]
    block.append(f'  pro_default: "{variant}"')
    text = _insert_in_quantization_block(text, block)
    if bench:
        text, n = re.subn(r"(?m)^benchmarks:\n(?:  [^\n]*\n)+", "benchmarks: {}\n", text, count=1)
        if n != 1:
            raise SystemExit(f"{path}: benchmarks block not found")
    text = re.sub(r"(?m)^  prequantized_nf4: *true *\n", "", text)
    path.write_text(text)
    return True


def _text_files() -> list[Path]:
    out = []
    for p in REPO_ROOT.rglob("*"):
        if any(part in _SKIP_DIRS for part in p.relative_to(REPO_ROOT).parts):
            continue
        # CHANGELOG entries are history: they keep the ids of their day.
        if (
            p.is_file()
            and p.suffix in _TEXT_SUFFIXES
            and p != PLAN_PATH
            and p.name != "CHANGELOG.md"
        ):
            out.append(p)
    return out


def cmd_rewrite_tree() -> None:
    plan = _load_plan()
    renames: dict[str, str] = plan["renames"]

    # 1. Retired rSkills leave the tree.
    for old in plan["retire"]:
        for d, m in _manifests():
            if m.name == old:
                subprocess.run(["git", "rm", "-rq", str(d)], cwd=REPO_ROOT, check=True)
                print(f"removed {d.relative_to(REPO_ROOT)}")

    # 2. Quantized manifests get a full-precision default + variant.
    for entry in plan["quantized"].values():
        restructure = _restructure_load_time if entry["shape"] == "load_time" else _restructure_pack
        if restructure(REPO_ROOT / "rskills" / entry["dir"] / "rskill.yaml", entry):
            print(f"restructured {entry['dir']}: {entry['default']} + variant {entry['variant']}")

    # 3. Folders named after an id follow it.
    short = {o.split("/", 1)[1]: n.split("/", 1)[1] for o, n in renames.items()}
    for d in sorted((REPO_ROOT / "rskills").iterdir()):
        if d.name in short:
            subprocess.run(
                ["git", "mv", str(d), str(d.with_name(short[d.name]))], cwd=REPO_ROOT, check=True
            )
            print(f"renamed rskills/{d.name} -> rskills/{short[d.name]}")

    # 4. Every id, short id (with and without the ``rskill-`` prefix) and folder
    # reference, longest first, on whole tokens.
    short |= {o.removeprefix("rskill-"): n.removeprefix("rskill-") for o, n in short.items()}
    pairs = sorted(short.items(), key=lambda kv: -len(kv[0]))
    pattern = re.compile(
        r"(?<![A-Za-z0-9_-])(" + "|".join(re.escape(o) for o, _ in pairs) + r")(?![A-Za-z0-9_-])"
    )
    changed = 0
    for f in _text_files():
        try:
            text = f.read_text()
        except UnicodeDecodeError:
            continue
        new = pattern.sub(lambda mo: short[mo.group(1)], text)
        if new != text:
            f.write_text(new)
            changed += 1
    print(f"rewrote ids in {changed} files")


def cmd_hub(apply: bool) -> None:
    from huggingface_hub import HfApi

    plan = _load_plan()
    api = HfApi()
    for old, new in plan["renames"].items():
        new_ok = api.repo_exists(new)
        # A moved repo leaves a redirect: the old id still "exists" but resolves to the new one.
        old_ok = api.repo_exists(old) and api.model_info(old).id == old
        if new_ok and not old_ok:
            print(f"done     {old} -> {new}")
        elif not old_ok:
            print(f"absent   {old} (not on the Hub; nothing to move)")
        elif new_ok:
            print(f"CONFLICT {old} and {new} both exist; resolve by hand")
        else:
            print(f"{'move' if apply else 'would move'} {old} -> {new}")
            if apply:
                api.move_repo(from_id=old, to_id=new, repo_type="model")
    for old, successor in plan["retire"].items():
        target = plan["renames"].get(successor, successor)
        note = (
            f"# Retired\n\nThis rSkill is retired (ADR-0139). Use "
            f"[`{target}`](https://huggingface.co/{target}) instead.\n"
        )
        try:
            current = Path(api.hf_hub_download(old, "README.md")).read_text()
        except Exception:
            current = ""
        if current.startswith("# Retired"):
            print(f"done     {old} retired -> {target}")
            continue
        print(f"{'retire' if apply else 'would retire'} {old} -> README points to {target}")
        if apply and api.repo_exists(old):
            api.upload_file(
                path_or_fileobj=note.encode(),
                path_in_repo="README.md",
                repo_id=old,
                commit_message="Retired (ADR-0139): point to the successor rSkill",
            )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("plan")
    sub.add_parser("rewrite-tree")
    hub = sub.add_parser("hub")
    hub.add_argument("--apply", action="store_true", help="perform the moves (default: print)")
    args = p.parse_args()
    if args.cmd == "plan":
        cmd_plan()
    elif args.cmd == "rewrite-tree":
        cmd_rewrite_tree()
    else:
        cmd_hub(args.apply)


if __name__ == "__main__":
    main()
