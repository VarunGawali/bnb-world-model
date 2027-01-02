#!/bin/sh
# Optional local extension for the current interpreter and CPU.
set -eu
cd "$(dirname "$0")"
PYTHON=${PYTHON:-python}
suffix=$("$PYTHON" -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')
"${CXX:-c++}" -std=c++17 -O3 -march=native -ffp-contract=off -shared -fPIC -fvisibility=hidden \
  $("$PYTHON" -m pybind11 --includes) dp_kernel.cpp -o "_dp_kernel$suffix"
