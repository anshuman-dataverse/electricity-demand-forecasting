#!/usr/bin/env bash
# Build a notebook from its jupytext source in scripts/nbsrc/ and (by default) execute it.
# usage: scripts/build_notebook.sh 01_data_preparation [--no-exec]
set -euo pipefail
PROJ="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC="$PROJ/scripts/nbsrc"
PY="${PYTHON:-$PROJ/.venv/bin/python}"
NB="$1"
TMP="$SRC/_build_$NB.py"

# insert common.py where the source has the "# %% [include common]" marker
"$PY" "$SRC/include_common.py" "$SRC/$NB.py" "$SRC/common.py" "$TMP"

mkdir -p "$PROJ/notebooks"
"$PY" -m jupytext --quiet --to ipynb --set-kernel electricity -o "$PROJ/notebooks/$NB.ipynb" "$TMP"
rm "$TMP"

if [ "${2:-}" != "--no-exec" ]; then
  cd "$PROJ/notebooks"
  "$PY" -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 "$NB.ipynb"
fi
