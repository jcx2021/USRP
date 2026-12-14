#!/bin/zsh
set -eu
cd "${0:A:h}"
prefix="${M5_PREFIX:-$HOME/venvs/work3-m5}"
if [[ ! -x "$prefix/bin/python" || ! -x "$prefix/bin/uhd_config_info" ]]; then
    echo "未找到 Python 或 UHD，请按 docs/macos.md 安装，或设置 M5_PREFIX。" >&2
    exit 1
fi
export PATH="$prefix/bin:$PATH"
export UHD_IMAGES_DIR="$prefix/share/uhd/images"
export MPLBACKEND=TkAgg
case "${1:-station}" in
    station) entry=usrp_detector/drone_rf_station_app.py ;;
    replay)  entry=usrp_detector/usrp_realtime_app.py ;;
    offline) entry=usrp_detector/s3r_detector_app.py ;;
    check)   shift; exec "$prefix/bin/python" -B -Es scripts/check_m5_env.py "$@" ;;
    cfr-replay) shift; exec "$prefix/bin/python" -B -Es -m cfr_dmn_m5.n310_replay "$@" ;;
    cfr-capture) shift; exec "$prefix/bin/python" -B -Es -m cfr_dmn_m5.n310_capture "$@" ;;
    *) echo '可选参数为 station、replay、offline、check、cfr-replay 或 cfr-capture' >&2; exit 2 ;;
esac
exec "$prefix/bin/python" -B -Es "$entry"
