#!/bin/sh
set -eu

if [ "$(uname -s)" != Darwin ] || [ "$(uname -m)" != arm64 ]; then
    echo "Build cfr_dmn_vdsp on native arm64 macOS." >&2
    exit 1
fi

here=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
output="${1:?Specify a temporary output library}"
clang -arch arm64 -std=c11 -O3 -ffp-contract=off -Wall -Wextra -fPIC -dynamiclib \
    "$here/cfr_dmn_vdsp.c" -framework Accelerate -o "$output"
