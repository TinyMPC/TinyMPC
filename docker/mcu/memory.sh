#!/bin/bash
# Program size of the authors' Teensy 4.1 programs, built with PlatformIO.
# Usage: memory.sh <bench dir> <work dir> [horizons...]
set -eu
BENCH=$1; WORK=$2; shift 2
HORIZONS=${*:-2 4 8 16 32 64 128 192 256}
R=$BENCH/rocket_landing

size_line() {  # name log
  python3 - "$1" "$2" <<'PY'
import re
import sys

text = open(sys.argv[2], encoding="utf-8", errors="replace").read()
flash = re.search(r"FLASH: code:(\d+), data:(\d+)", text)
ram1 = re.search(r"RAM1: variables:(\d+), code:(\d+)", text)
ram2 = re.search(r"RAM2: variables:(\d+)", text)
if not (flash and ram1 and ram2):
    print(f"MEM {sys.argv[1]} build failed")
    print(text[-1500:])
else:
    print(f"MEM {sys.argv[1]} flash_code={flash[1]} flash_data={flash[2]} ram1_variables={ram1[1]} "
          f"ram1_code={ram1[2]} ram2_variables={ram2[1]}")
PY
}

project() {  # source dir, name
  rm -rf "${WORK:?}/$2"; cp -r "$1" "$WORK/$2"
  sed -i 's/^platform = teensy$/platform = teensy@4.18.0/' "$WORK/$2/platformio.ini"
}

project "$R/tinympc/tinympc_teensy" tiny
# the committed project lacks the library; take it from tinympc_generated
mkdir -p "$WORK/tiny/lib/tinympc"
cp "$R"/tinympc/tinympc_generated/src/tinympc/*.[ch]pp "$WORK/tiny/lib/tinympc/"
cp -r "$R"/tinympc/tinympc_generated/include/Eigen/. "$WORK/tiny/lib/tinympc/"
sed -i 's/^#include <Eigen.h>/#include "Eigen.h"/' "$WORK/tiny/lib/tinympc/types.hpp"
rm -f "$WORK/tiny/lib/library.json"
printf '\nbuild_flags = -fstack-usage\n' >> "$WORK/tiny/platformio.ini"
for n in $HORIZONS; do
  sed -i "s/#define NHORIZON .*/#define NHORIZON $n/" "$WORK/tiny/lib/tinympc/glob_opts.hpp"
  (cd "$WORK/tiny" && pio run -j2 -v > "$WORK/tiny_$n.log" 2>&1) || true
  size_line "TinyMPC N=$n" "$WORK/tiny_$n.log"
  # the workspace is a local variable of main(), so it is on the stack
  find "$WORK/tiny/.pio" -name 'rocket_landing_mpc*.su' -exec grep -E 'main' {} \; \
    | awk -F'\t' -v n="$n" '{print "STACK TinyMPC N=" n " main_frame=" $2}'
done
for s in scs ecos; do
  project "$R/$s/${s}_teensy" "$s"
  (cd "$WORK/$s" && pio run -j2 > "$WORK/$s.log" 2>&1) || true
  size_line "$(echo $s | tr a-z A-Z) N=32" "$WORK/$s.log"
done
