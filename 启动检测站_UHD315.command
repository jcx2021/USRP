#!/bin/zsh
set -e
conda_sh="${CONDA_ROOT:-$HOME/miniforge3}/etc/profile.d/conda.sh"
if [[ ! -r "$conda_sh" ]]; then
    echo "未找到 Conda，请设置 CONDA_ROOT，或参阅 docs/macos.md。" >&2
    exit 1
fi
source "$conda_sh"
conda activate n310-uhd315
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"
export MPLBACKEND=TkAgg
exec python -B usrp_detector/drone_rf_station_app.py
