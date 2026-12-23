#!/bin/bash
# Claude Code Stop hook: Claude cannot end a turn while scripts/check.py fails.
# Exit 0 lets it stop; exit 2 sends it back with stderr. Any other code reads as a
# broken hook and lets it stop, so every failure path below exits 2.

# Cloud sessions only: hooks run outside the local sandbox.
[ "${CLAUDE_CODE_REMOTE:-}" = "true" ] || exit 0
cd "${CLAUDE_PROJECT_DIR:?}" || exit 2

# Count failures in a row per session, so a check that cannot pass does not loop forever.
session=$(python3 -c 'import json, re, sys; print(re.sub(r"\W", "_", json.load(sys.stdin)["session_id"]))' 2>/dev/null)
count_file="${TMPDIR:-/tmp}/openral-stop-${session:-unknown}"

if python3 scripts/check.py >&2; then
  rm -f "$count_file"
  exit 0
fi

tries=$(($(cat "$count_file" 2>/dev/null || echo 0) + 1))
if [ "$tries" -ge 3 ]; then
  rm -f "$count_file"
  echo '{"systemMessage": "scripts/check.py still fails after 3 tries, so Claude was allowed to stop. Do not merge before it passes."}'
  exit 0
fi
echo "$tries" >"$count_file"
echo "Checks failed (try $tries of 3)"
echo "scripts/check.py failed: fix the cause. If it is not yours to fix, say what fails and why." >&2
exit 2
