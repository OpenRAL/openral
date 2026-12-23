#!/bin/bash
# Claude Code Stop hook: Claude cannot end a turn while scripts/check.py fails.
# Exit 0 lets it stop; exit 2 sends it back with stderr. Any other code reads as a
# broken hook and lets it stop, so every failure path below exits 2.

# Cloud sessions only: hooks run outside the local sandbox.
[ "${CLAUDE_CODE_REMOTE:-}" = "true" ] || exit 0
cd "${CLAUDE_PROJECT_DIR:?}" || exit 2
input=$(cat)
field() { python3 -c 'import json, sys; print(json.loads(sys.argv[1]).get(sys.argv[2], ""))' "$input" "$1" 2>/dev/null; }

# CLAUDE_PROJECT_DIR stays at the start directory, so follow Claude into another worktree
# of this repo, and only of this repo.
tree=$(git -C "$(field cwd)" rev-parse --show-toplevel 2>/dev/null)
common() { git -C "$1" rev-parse --path-format=absolute --git-common-dir 2>/dev/null; }
if [ -f "$tree/scripts/check.py" ] && [ "$(common "$tree")" = "$(common .)" ]; then
  cd "$tree" || exit 2
fi

# Count failures in a row per session, so a check that cannot pass does not loop forever.
session=$(field session_id | tr -c 'A-Za-z0-9\n' _)
count_file="${TMPDIR:-/tmp}/openral-stop-${session:-unknown}"

if python3 scripts/check.py >&2; then
  rm -f "$count_file"
  exit 0
fi

tries=$(($(cat "$count_file" 2>/dev/null || echo 0) + 1))
# A count that cannot be saved (a full disk) would never reach 3, so give up at once.
if [ "$tries" -ge 3 ] || ! echo "$tries" 2>/dev/null >"$count_file"; then
  rm -f "$count_file"
  echo '{"systemMessage": "scripts/check.py still fails and Claude is out of tries, so Claude was allowed to stop. Do not merge before it passes."}'
  exit 0
fi
echo "Checks failed (try $tries of 3)"
echo "scripts/check.py failed: fix the cause. If it is not yours to fix, say what fails and why." >&2
exit 2
