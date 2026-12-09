#!/bin/bash
# Run a command in the project's conda environment, from the project folder:  ./run.sh python am_jepa.py ...
source "$(dirname "$(readlink -f "$0")")/nyu_env.sh"
[ "${CONDA_DEFAULT_ENV:-}" = "$CONDA_ENV" ] || { echo "conda env '$CONDA_ENV' not found: run setup_env.sh first"; exit 1; }
cd "$PROJ"
exec "$@"
