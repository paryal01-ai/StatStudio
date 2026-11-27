#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="$ROOT/PYPI"

python -m pip install --quiet build twine
(cd /tmp && python -m build --outdir "$OUT" "$ROOT")
python -m twine check "$OUT"/*.whl "$OUT"/*.tar.gz

export TWINE_USERNAME="${TWINE_USERNAME:-__token__}"
: "${TWINE_PASSWORD:?Set TWINE_PASSWORD to a TestPyPI API token}"

python -m twine upload --repository testpypi --non-interactive "$OUT"/*.whl "$OUT"/*.tar.gz "$@"
