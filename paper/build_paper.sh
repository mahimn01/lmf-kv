#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TECTONIC="/Users/mahimn/Documents/Dev/lmf-clp/.venv/bin/tectonic"

if [[ ! -x "${TECTONIC}" ]]; then
  if command -v tectonic >/dev/null 2>&1; then
    TECTONIC="$(command -v tectonic)"
  else
    echo "Error: tectonic binary not found." >&2
    exit 1
  fi
fi

"${ROOT}/.venv/bin/python" "${ROOT}/experiments/make_figures.py"

cd "${ROOT}/paper"
"${TECTONIC}" -X compile --only-cached main_preprint.tex
"${TECTONIC}" -X compile --only-cached main_anonymous.tex
echo "Built ${ROOT}/paper/main_preprint.pdf and ${ROOT}/paper/main_anonymous.pdf"
