#!/usr/bin/env bash
#
# OpenRAL — Tier-0 curl-bash installer.
#
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/OpenRAL/openral/master/scripts/install.sh | bash
#
# Tier-0 only (no sudo, no apt, no GPU, no ROS 2): detects OS/arch, installs
# `uv` (a pinned release, sha256-verified) and CPython 3.12 (both user-local), then
# `uv tool install --python 3.12 openral-cli` into ~/.local/bin/, prints PATH
# guidance and the opt-in-groups menu. Does NOT install ROS 2, MuJoCo/LIBERO/
# RoboCasa, or NVIDIA drivers/CUDA (use `openral install <group>` instead);
# refuses to run as root (CLAUDE.md §4).
#
# Env:
#   OPENRAL_INSTALL_SOURCE   pypi (default) | git+https://github.com/OpenRAL/openral
#   OPENRAL_INSTALL_VERSION  PyPI version specifier (default: latest)
#   OPENRAL_INSTALL_INDEX    extra `--extra-index-url` for openral-* (deps
#                            still come from PyPI). TestPyPI does NOT resolve
#                            cleanly — it hosts placeholder deps (e.g.
#                            rich==0.0.0) that `--index-strategy
#                            unsafe-best-match` would pull in; use it to
#                            verify a publish, not a full install.
#   OPENRAL_TORCH_BACKEND    default cpu (~1.6 GB, no NVIDIA wheels) vs the
#                            ~5-6 GB CUDA stack. `auto` detects the installed
#                            driver, or set cu128/cu130/etc.; empty skips the
#                            flag (uv's default). `openral doctor` probes GPU
#                            via NVML regardless of this setting.
#   OPENRAL_UV_VERSION       uv release installed when uv is missing (default
#                            below). The archive is checked against the
#                            .sha256 that release publishes; nothing is piped
#                            into a shell.
#   OPENRAL_INSTALL_DEBUG    1 → set -x.

set -euo pipefail

if [[ "${OPENRAL_INSTALL_DEBUG:-}" == "1" ]]; then
    set -x
fi

# ── Helpers ────────────────────────────────────────────────────────────────────

_color() {
    # $1=ansi $2=text   (no-op when stdout is not a TTY)
    if [[ -t 1 ]]; then printf '\033[%sm%s\033[0m\n' "$1" "$2"; else printf '%s\n' "$2"; fi
}
info()  { _color "0;36" "==> $*"; }
warn()  { _color "0;33" "warn: $*" >&2; }
fatal() { _color "0;31" "error: $*" >&2; exit 1; }

# ── Pre-flight ─────────────────────────────────────────────────────────────────

if [[ "$(id -u)" == "0" ]]; then
    fatal "do not run this installer as root — it installs to your user-local ~/.local/."
fi

OS="$(uname -s)"
case "${OS}" in
    Linux)  PLATFORM="linux"  ;;
    Darwin) PLATFORM="darwin" ;;
    *)      fatal "unsupported OS: ${OS} (supported: Linux, Darwin)" ;;
esac
info "detected platform: ${PLATFORM} $(uname -m)"

# ── 1. Install uv if missing ───────────────────────────────────────────────────

OPENRAL_UV_VERSION="${OPENRAL_UV_VERSION:-0.12.5}"

sha256_of() {
    if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1" | cut -d' ' -f1
    else shasum -a 256 "$1" | cut -d' ' -f1; fi
}

if ! command -v uv >/dev/null 2>&1; then
    case "$(uname -m)" in
        x86_64|amd64)  uv_arch="x86_64"  ;;
        aarch64|arm64) uv_arch="aarch64" ;;
        *) fatal "no prebuilt uv for $(uname -m): install uv by hand (https://docs.astral.sh/uv/)" ;;
    esac
    if [[ "${PLATFORM}" == "darwin" ]]; then uv_target="${uv_arch}-apple-darwin"
    else uv_target="${uv_arch}-unknown-linux-gnu"; fi
    uv_asset="uv-${uv_target}.tar.gz"
    uv_url="https://github.com/astral-sh/uv/releases/download/${OPENRAL_UV_VERSION}/${uv_asset}"
    info "uv not found — installing uv ${OPENRAL_UV_VERSION} from ${uv_url} (sha256-verified)"
    uv_tmp="$(mktemp -d)"
    trap 'rm -rf "${uv_tmp}"' EXIT
    curl --proto '=https' --tlsv1.2 -fsSL -o "${uv_tmp}/${uv_asset}" "${uv_url}"
    curl --proto '=https' --tlsv1.2 -fsSL -o "${uv_tmp}/${uv_asset}.sha256" "${uv_url}.sha256"
    uv_expected="$(cut -d' ' -f1 "${uv_tmp}/${uv_asset}.sha256")"
    uv_actual="$(sha256_of "${uv_tmp}/${uv_asset}")"
    [[ -n "${uv_expected}" && "${uv_actual}" == "${uv_expected}" ]] \
        || fatal "uv archive checksum mismatch (got ${uv_actual}, release says ${uv_expected})"
    tar -xzf "${uv_tmp}/${uv_asset}" -C "${uv_tmp}"
    mkdir -p "${HOME}/.local/bin"
    install -m 0755 "${uv_tmp}/uv-${uv_target}/uv" "${uv_tmp}/uv-${uv_target}/uvx" "${HOME}/.local/bin/"
    export PATH="${HOME}/.local/bin:${PATH}"
    command -v uv >/dev/null 2>&1 || fatal "uv installation finished but \`uv\` is still not on \$PATH."
fi
info "uv: $(command -v uv) ($(uv --version))"

# ── 2. Ensure CPython 3.12 is available (uv-managed, no apt needed) ────────────

info "installing CPython 3.12 (uv-managed; pyproject.toml pins >=3.12,<3.13)"
uv python install 3.12

# ── 3. uv tool install openral-cli ─────────────────────────────────────────────

OPENRAL_INSTALL_SOURCE="${OPENRAL_INSTALL_SOURCE:-pypi}"
OPENRAL_INSTALL_VERSION="${OPENRAL_INSTALL_VERSION:-}"

case "${OPENRAL_INSTALL_SOURCE}" in
    pypi)
        if [[ -n "${OPENRAL_INSTALL_VERSION}" ]]; then
            spec="openral-cli==${OPENRAL_INSTALL_VERSION}"
        else
            spec="openral-cli"
        fi
        ;;
    git+*)
        # e.g. git+https://github.com/OpenRAL/openral
        spec="openral-cli @ ${OPENRAL_INSTALL_SOURCE#git+}#subdirectory=python/cli"
        ;;
    *)
        fatal "unknown OPENRAL_INSTALL_SOURCE: ${OPENRAL_INSTALL_SOURCE} (expected: pypi | git+https://…)"
        ;;
esac

# See OPENRAL_INSTALL_INDEX above. `${arr[@]+"${arr[@]}"}` is the
# bash-3.2-safe (macOS) empty-array expansion under `set -u`.
extra_index_args=()
if [[ -n "${OPENRAL_INSTALL_INDEX:-}" ]]; then
    info "extra index: ${OPENRAL_INSTALL_INDEX}"
    extra_index_args=(--extra-index-url "${OPENRAL_INSTALL_INDEX}")
fi

# See OPENRAL_TORCH_BACKEND above; same bash-3.2-safe empty expansion as
# extra_index_args.
OPENRAL_TORCH_BACKEND="${OPENRAL_TORCH_BACKEND-cpu}"
torch_backend_args=()
if [[ -n "${OPENRAL_TORCH_BACKEND}" ]]; then
    info "torch backend: ${OPENRAL_TORCH_BACKEND}"
    torch_backend_args=(--torch-backend "${OPENRAL_TORCH_BACKEND}")
fi

# OpenRAL requirements the published 0.4.0 wheels lack: OpenTelemetry 1.46 removed an API
# every `openral` command imports, the OTLP/HTTP exporter was not a dependency, and lerobot
# 0.7.1 does not import on the torch<2.10 that openral-hal needs. Keep in step with
# python/{observability,hal}/pyproject.toml (tests/unit/test_installer_pins.py checks it):
# a cap left behind here would make uv pick an old openral-cli once a release needs more.
dep_args=(
    --with 'opentelemetry-api<1.46'
    --with 'opentelemetry-sdk<1.46'
    --with 'opentelemetry-exporter-otlp-proto-http'
    --with 'lerobot<0.7.1'
)

info "installing ${spec} (uv tool install)"
# --force re-installs even when the tool is already present; matches the
# `curl … | bash` muscle memory of "running it again gives me the latest".
uv tool install --force --python 3.12 \
    "${dep_args[@]}" \
    ${extra_index_args[@]+"${extra_index_args[@]}"} \
    ${torch_backend_args[@]+"${torch_backend_args[@]}"} "${spec}"

# ── 3b. just (user-local task runner) ──────────────────────────────────────────

# `just` (task runner, used in every doc snippet) installs user-local via uv
# (`rust-just` wheel) — no sudo, unlike the system bootstrap's /usr/local/bin
# install. Non-fatal: must not sink the CLI install the user actually asked for.
if ! command -v just >/dev/null 2>&1; then
    info "installing just (uv tool install rust-just)"
    uv tool install rust-just || warn "could not install just — \`openral\` itself is unaffected."
fi

# Add `export PATH="<dir>:$PATH"` to file $2, by default the one a bash login shell (incl.
# `ssh host bash -lc ...`) reads: ~/.bash_profile, else ~/.bash_login, else ~/.profile. Once per
# dir and file. Prints the file when it wrote to it.
add_to_profile() {
    local dir="$1" f="${2:-}" line
    if [ -z "$f" ]; then
        for f in "${HOME}/.bash_profile" "${HOME}/.bash_login" "${HOME}/.profile"; do
            [ -e "$f" ] && break
        done
    fi
    line="export PATH=\"${dir}:\$PATH\""
    grep -qsxF "$line" "$f" && return 0
    printf '\n# openral: PATH\n%s\n' "$line" >> "$f"
    echo "$f"
}

# ── 4. PATH guidance ───────────────────────────────────────────────────────────

# `uv tool install` prints its own PATH instructions; we re-emit a compact
# version here so the user sees them even when uv decided everything was fine.
TOOL_BIN="$(uv tool dir --bin 2>/dev/null || echo "${HOME}/.local/bin")"
# Login shells and `ssh host bash -lc` (the Pro fleet launcher), then new terminal tabs:
# non-login bash reads ~/.bashrc, zsh (macOS's default) ~/.zshrc.
added="$(add_to_profile "${TOOL_BIN}")"
case "${SHELL:-}" in
    *zsh) rc="${HOME}/.zshrc" ;;
    *) rc="${HOME}/.bashrc" ;;
esac
wrote="$(add_to_profile "${TOOL_BIN}" "${rc}")"
added="${added}${added:+${wrote:+ and }}${wrote}"
[ -n "${added}" ] && info "added ${TOOL_BIN} to \$PATH in ${added}"
case ":${PATH}:" in
    *":${TOOL_BIN}:"*) ;;
    *) warn "${TOOL_BIN} is not on this shell's \$PATH yet: open a new terminal, or run  export PATH=\"${TOOL_BIN}:\$PATH\"" ;;
esac

# ── 5. Verify ──────────────────────────────────────────────────────────────────

if command -v openral >/dev/null 2>&1; then
    info "openral installed: $(command -v openral)"
else
    warn "openral is installed but not yet on \$PATH (see PATH guidance above)."
    warn "Run \`openral doctor\` after restarting your shell."
fi

# ── 6. Next steps ──────────────────────────────────────────────────────────────

cat <<'EOF'

==> Tier-0 install complete.

Quick start:
  openral doctor                  # diagnose the host (Python, OS, GPU, USB)
  openral --help                  # list every subcommand

Opt-in extras (installed into the same managed venv):
  openral install vla             # in-process VLA runtime (pi0.5 / SmolVLA / xVLA / MolmoAct2 / OpenVLA)
  openral install sim             # gym-aloha + gym-pusht + MuJoCo (CPU sim)
  openral install libero          # LIBERO task suite (mutually exclusive with robocasa)
  openral install metaworld       # MetaWorld MT50 (Sawyer)
  openral install maniskill3      # SAPIEN GPU physics
  openral install simpler-env     # real-to-sim correlator
  openral install robocasa        # RoboCasa kitchens (excludes libero — conflicting robosuite pins)
  openral install rldx            # RLDX-1 sidecar client
  openral install behavior-groot  # BEHAVIOR-1K GR00T + OmniGibson sidecar wire
  openral install list            # show every known group

System bootstrap (needs sudo; no clone required — the script ships in the wheel):
  openral install ros             # ROS 2 + libusb + udev (apt)

Notes:
  - Bare `openral` (no args) drops into the interactive REPL; pass a
    subcommand (e.g. `openral doctor`) for one-shot mode in scripts / CI.
  - Re-run this installer at any time to upgrade to the latest openral-cli.

EOF
