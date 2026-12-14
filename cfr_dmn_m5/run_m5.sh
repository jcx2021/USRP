#!/bin/bash
set -euo pipefail
umask 077

here=$(cd -- "$(dirname -- "$0")" && pwd)
python_path="${M5_PYTHON:-${M5_PREFIX:-$HOME/venvs/work3-m5}/bin/python}"
if [[ "$(uname -s)-$(uname -m)" != Darwin-arm64 || ! -x "$python_path" ]]; then
    echo '需要 arm64 macOS 和 M5 Python 环境，请参阅 docs/macos.md。' >&2
    exit 1
fi
run_dir="${M5_RESULTS:-$HOME/USRP/results}/$(date -u +%Y%m%dT%H%M%SZ)_$$"
exec "$python_path" -B -Es -u "$here/bench_m5.py" "$@" --out "$run_dir"
