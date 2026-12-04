#!/usr/bin/env bash
# Chay may chu web tren macOS. Vi du: ./chay.sh --port 5001
set -euo pipefail
cd "$(dirname "$0")"

if [[ ! -x ".venv/bin/python" ]]; then
  echo "[LOI] Chua cai dat. Hay chay: chmod +x cai_dat.sh && ./cai_dat.sh"
  exit 1
fi

export PYTHONIOENCODING=utf-8
PORT=5000
args=("$@")
i=0
while [[ $i -lt ${#args[@]} ]]; do
  if [[ "${args[$i]}" == "--port" && $((i + 1)) -lt ${#args[@]} ]]; then
    PORT="${args[$((i + 1))]}"
  fi
  i=$((i + 1))
done

# Mo trinh duyet khi server san sang (lan dau co the mat vai phut de tai mo hinh)
(
  for _ in $(seq 1 150); do
    if curl -fsS "http://127.0.0.1:${PORT}" >/dev/null 2>&1; then
      open "http://127.0.0.1:${PORT}" 2>/dev/null || true
      break
    fi
    sleep 2
  done
) &

echo "Dang khoi dong... Bam Ctrl+C de dung."
exec .venv/bin/python app.py "$@"
