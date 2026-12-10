#!/bin/sh
# Install `ur` and link its agent skill across local harnesses.
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/abiome-org/ur/main/install.sh | sh
#   curl -fsSL https://raw.githubusercontent.com/abiome-org/ur/main/install.sh | sh -s -- --yes
set -eu

REPO_URL="${UR_SOURCE:-git+https://github.com/abiome-org/ur.git}"
BIN_DIR="${UR_BIN_DIR:-$HOME/.local/bin}"
DATA_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/ur"

# When run from a local checkout (`./install.sh`), install from disk; when piped (`curl | sh`), install from git.
src="$REPO_URL"
case "${0:-}" in
    */*)
        here=$(cd "$(dirname "$0")" 2>/dev/null && pwd || true)
        if [ -n "$here" ] && [ -f "$here/pyproject.toml" ] && grep -q '^name = "ur"' "$here/pyproject.toml"; then
            src="$here"
        fi
        ;;
esac

if ! command -v git >/dev/null 2>&1; then
    echo "ur install: git is required but was not found on PATH." >&2
    exit 1
fi

if command -v uv >/dev/null 2>&1; then
    uv tool install --force --reinstall "$src"
elif command -v pipx >/dev/null 2>&1; then
    pipx install --force "$src"
else
    if ! command -v python3 >/dev/null 2>&1; then
        echo "ur install: python3 (3.11+) or uv is required." >&2
        exit 1
    fi
    venv_dir="$DATA_DIR/venv"
    mkdir -p "$DATA_DIR" "$BIN_DIR"
    python3 -m venv "$venv_dir"
    "$venv_dir/bin/pip" install --quiet --upgrade pip
    "$venv_dir/bin/pip" install --quiet --upgrade "$src"
    ln -sf "$venv_dir/bin/ur" "$BIN_DIR/ur"
fi

# Resolve `ur` binary even when ~/.local/bin is not yet on PATH.
if command -v ur >/dev/null 2>&1; then
    ur_bin=$(command -v ur)
    need_path_hint=0
elif [ -x "$BIN_DIR/ur" ]; then
    ur_bin="$BIN_DIR/ur"
    need_path_hint=1
else
    echo "ur install: installed package, but could not locate the 'ur' binary." >&2
    exit 1
fi

# When piped (`curl ... | sh`), fd 0 is the pipe; rebind to /dev/tty so the interactive selector still works.
rc=0
if [ ! -t 0 ] && [ -t 1 ] && [ -r /dev/tty ] && [ "${CI:-}" = "" ]; then
    "$ur_bin" install "$@" </dev/tty || rc=$?
else
    "$ur_bin" install "$@" || rc=$?
fi

if [ "$need_path_hint" -eq 1 ]; then
    printf '  Note: add %s to your PATH (e.g. export PATH="%s:$PATH")\n' "$BIN_DIR" "$BIN_DIR"
fi

exit "$rc"
