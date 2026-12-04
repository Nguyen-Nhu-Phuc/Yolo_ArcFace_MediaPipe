#!/usr/bin/env bash
# Cai thu vien lan dau tren macOS: tao .venv roi cai theo requirements.txt
set -euo pipefail
cd "$(dirname "$0")"

pick_python() {
  if command -v python3.12 >/dev/null 2>&1; then
    command -v python3.12
    return
  fi
  if command -v python3 >/dev/null 2>&1; then
    local ver
    ver="$(python3 -c 'import sys; print(f"{sys.version_info[0]}.{sys.version_info[1]}")')"
    case "$ver" in
      3.10|3.11|3.12) command -v python3; return ;;
    esac
  fi
  return 1
}

PY="$(pick_python || true)"
if [[ -z "${PY}" ]]; then
  echo "[LOI] Can Python 3.10–3.12 (khuyen nghi 3.12)."
  echo "      Cai bang Homebrew: brew install python@3.12"
  echo "      Sau do mo Terminal moi va chay lai ./cai_dat.sh"
  exit 1
fi

echo "Dung Python: $PY ($("$PY" --version 2>&1))"

if [[ ! -x ".venv/bin/python" ]]; then
  echo "Dang tao moi truong ao .venv ..."
  "$PY" -m venv .venv
fi

echo "Dang cai thu vien (10-30 phut, can Internet) ..."
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt

echo
echo "Cai dat xong. Chay: ./chay.sh"
