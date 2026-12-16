#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
PYTHON_BIN="${ROOT_DIR}/.venv/bin/python"
PYINSTALLER_BIN="${ROOT_DIR}/.venv/bin/pyinstaller"

echo "==> Generating macOS app icon..."
"${PYTHON_BIN}" "${ROOT_DIR}/packaging/make_icon.py"

echo "==> Building standalone LQR-CBF-RRT-Star.app bundle..."
rm -rf "${ROOT_DIR}/build" "${ROOT_DIR}/dist"
PYINSTALLER_CONFIG_DIR="${TMPDIR:-/tmp}/pyinstaller_cache" "${PYINSTALLER_BIN}" --noconfirm --clean "${ROOT_DIR}/packaging/LQRCBFRRTStar.spec"

APP_PATH="${ROOT_DIR}/dist/LQR-CBF-RRT-Star.app"
echo "==> Ad-hoc codesigning ${APP_PATH}..."
codesign --force --deep --sign - "${APP_PATH}"

echo "==> Done! Bundle size:"
du -sh "${APP_PATH}"
echo "Launch with: open \"${APP_PATH}\""
