#!/usr/bin/env bash
# Install the workspace's own wheels the way a user does, and run the CLI.
#
# CI installs from uv.lock into a clone with the `dev` group. A user gets neither:
# `uv tool install openral-cli` resolves today's PyPI and only declared dependencies.
# OpenTelemetry 1.46 broke every published command that way while CI stayed green,
# and a runtime import that only `dev` provided went unnoticed. This builds every
# `python/*` wheel, installs openral-cli from them UNLOCKED into a fresh venv, then:
#   1. every installed openral-* package is one of the wheels just built;
#   2. `openral --version` and `openral doctor` exit 0;
#   3. both OTLP exporters (gRPC, HTTP) import;
#   4. lerobot.policies imports: every in-process policy needs it;
#   5. every module of the wheels imports (tools/check_wheel_imports.py, when present).
#
# Usage: tools/check_wheel_install.sh   (from anywhere; needs uv and network)
# Env:   UV_TORCH_BACKEND   default cpu; empty = PyPI's CUDA torch (no torch index)
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
export UV_TORCH_BACKEND="${UV_TORCH_BACKEND-cpu}"
[ -n "$UV_TORCH_BACKEND" ] || unset UV_TORCH_BACKEND

(cd "$root" && uv build --quiet --all-packages --wheel --out-dir "$work/dist")

# PyPI has the same version numbers, so each sibling is tied to its file here.
for whl in "$work"/dist/openral_*.whl; do
    name="$(basename "$whl")"
    name="${name%%-*}"
    echo "${name//_/-} @ file://$whl"
done > "$work/built.txt"

cd "$work" # away from the clone: no [tool.uv], no lock, no sources
uv venv --quiet --python 3.12 venv
export VIRTUAL_ENV="$work/venv"
uv pip install --constraints built.txt openral-cli

python="$work/venv/bin/python"
"$python" -I - <<'PY'
import json
from importlib.metadata import distributions

foreign = [
    d.name
    for d in distributions()
    if d.name.startswith("openral-")
    and not json.loads(d.read_text("direct_url.json") or "{}").get("url", "").startswith("file://")
]
assert not foreign, f"installed from PyPI, not from the wheels just built: {foreign}"
PY

unset OTEL_EXPORTER_OTLP_ENDPOINT
"$work/venv/bin/openral" --version
"$work/venv/bin/openral" doctor

for protocol in grpc http/protobuf; do
    OTEL_EXPORTER_OTLP_PROTOCOL="$protocol" "$python" -I -c \
        'from openral_observability._sdk import _load_exporters; print(_load_exporters())'
done
"$python" -I -c 'import lerobot.policies'

if [ -f "$root/tools/check_wheel_imports.py" ]; then
    "$python" -P "$root/tools/check_wheel_imports.py"
fi
echo "wheel install OK"
