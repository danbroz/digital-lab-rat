#!/usr/bin/env bash
# Contact dan@danbroz.com to arrange sharing under a different license.
# SPDX-License-Identifier: GPL-3.0-only
set -euo pipefail
APP_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${NEUROWORKBENCH_PYTHON:-python3}"
if ! "$PYTHON_BIN" -c 'import pandas, reportlab, flask' >/dev/null 2>&1; then
  bundled_venv="$APP_DIR/../tmp/brain-ui-cloudrun/venv/bin/python"
  if [[ -z "${NEUROWORKBENCH_PYTHON:-}" && -x "$bundled_venv" ]] &&
      "$bundled_venv" -c 'import pandas, reportlab, flask' >/dev/null 2>&1; then
    PYTHON_BIN="$bundled_venv"
  else
    printf '%s\n' 'Missing local dependencies. Install with: python3 -m pip install -r brain-ui/requirements.txt' >&2
    exit 1
  fi
fi
exec "$PYTHON_BIN" "$APP_DIR/server.py" "$@"
