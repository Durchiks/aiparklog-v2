#!/usr/bin/env bash
set -euo pipefail
demo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
project_root="${1:-$HOME/aiparklog-2}"
python_path="$project_root/.venv-cv/bin/python"
if [[ ! -x "$python_path" ]]; then
    echo 'Existing .venv-cv is missing. See docs/LIVE_DEMO_RU.md.' >&2
    exit 2
fi
exec "$python_path" "$demo_root/live_demo.py" --project "$project_root" --port 8877
