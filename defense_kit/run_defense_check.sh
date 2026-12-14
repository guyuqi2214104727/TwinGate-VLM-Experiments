#!/usr/bin/env sh
set -eu
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
if [ -z "${PYTHON:-}" ]; then
    if [ -x "$here/../.venv/bin/python" ]; then
        PYTHON="$here/../.venv/bin/python"
    elif [ -x "$here/../.venv/Scripts/python.exe" ]; then
        PYTHON="$here/../.venv/Scripts/python.exe"
    else
        PYTHON=python3
    fi
fi
exec "$PYTHON" "$here/verify_twingate_defense.py" "$@"
