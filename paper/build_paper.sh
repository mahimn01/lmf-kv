#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TECTONIC="${TECTONIC:-$(command -v tectonic || echo "${ROOT}/.venv/bin/tectonic")}"

if [[ ! -x "${TECTONIC}" ]]; then
  echo "Error: tectonic binary not found (install tectonic or set TECTONIC=/path/to/tectonic)." >&2
  exit 1
fi

PYTHON="${PYTHON:-${ROOT}/.venv/bin/python}"
if [[ ! -x "${PYTHON}" ]]; then
  PYTHON="$(command -v python3)"
fi

"${PYTHON}" "${ROOT}/experiments/export_v2_macros.py"
"${PYTHON}" "${ROOT}/experiments/make_v2_figures.py"

cd "${ROOT}/paper"
BUILT=()
if [[ -f "main_preprint.tex" ]]; then
  "${TECTONIC}" -X compile --only-cached main_preprint.tex
  BUILT+=("${ROOT}/paper/main_preprint.pdf")
fi
"${TECTONIC}" -X compile --only-cached main_anonymous.tex
BUILT+=("${ROOT}/paper/main_anonymous.pdf")
echo "Built: ${BUILT[*]}"
