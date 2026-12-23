#!/bin/bash
# Instruction counts of the authors' Teensy programs on an emulated Cortex-M7.
# An indication only: instructions are not cycles and not microseconds.
# Usage: qemu_count.sh <bench dir> <work dir> <steps>
set -eu
BENCH=$1; WORK=$2; STEPS=$3
HERE=$(cd "$(dirname "$0")" && pwd)
TC=$(ls -d "${PLATFORMIO_CORE_DIR:-/opt/platformio}"/packages/toolchain-gccarmnoneeabi-teensy*/bin | head -1)
CPU="-mcpu=cortex-m7 -mthumb -mfloat-abi=hard -mfpu=fpv5-d16"
OPT="-O2 -w -ffunction-sections -fdata-sections -fno-common $CPU -I$HERE/shim"
LINK="-T $HERE/an500.ld -nostartfiles --specs=nosys.specs -Wl,--gc-sections -u _printf_float"
CC=$TC/arm-none-eabi-gcc; CXX=$TC/arm-none-eabi-g++

link() {  # keep the output readable: newlib warns about unused system calls
  "$@" 2> link.log || { cat link.log; exit 1; }
}

run() {  # name elf
  timeout 500 qemu-system-arm -M mps2-an500 -nographic -monitor none -serial none \
    -semihosting-config enable=on,target=native -icount shift=0 -kernel "$2" > "$WORK/$1.txt" 2>&1 || true
}

rm -rf "$WORK/q"; mkdir -p "$WORK/q"; cd "$WORK/q"
R=$BENCH/rocket_landing
$CC $OPT -c "$HERE/start.c" -o start.o

archive() {  # output, then compiler flags, "--", sources; duplicates are fine in an archive
  local out=$1 flags=() i=0; shift
  while [ "$1" != -- ]; do flags+=("$1"); shift; done; shift
  for f in "$@"; do $CC $OPT "${flags[@]}" -c "$f" -o "$out.$i.o"; i=$((i + 1)); done
  "$TC/arm-none-eabi-ar" rc "$out" "$out".*.o
}

tiny() {  # horizon, steps, output name
  mkdir -p "tiny$1/tinympc"; cp "$R"/tinympc/tinympc_generated/src/tinympc/*.[ch]pp "tiny$1/tinympc/"
  sed -i "s/#define NHORIZON 16.*/#define NHORIZON $1/" "tiny$1/tinympc/glob_opts.hpp"
  # shorten the loop; print the final state
  sed -e "s/k < NTOTAL; ++k/k < $2; ++k/" \
      -e 's|^        return 0;|        printf("LANDING %.4f\\n", (double)x0.norm()); return 0;|' \
      "$R"/tinympc/tinympc_teensy/src/rocket_landing_mpc.cpp > "tiny$1/main.cpp"
  link $CXX $OPT -std=gnu++17 -fno-exceptions -fno-rtti "-Itiny$1/tinympc" "-Itiny$1" \
    -I"$R"/tinympc/tinympc_teensy/src -I"$R"/tinympc/tinympc_generated/include/Eigen \
    "tiny$1/main.cpp" "tiny$1/tinympc/admm.cpp" start.o $LINK -o "tiny$1.elf"
  run "$3" "tiny$1.elf"
}

# horizon 32 like the committed ECOS and SCS programs; horizon 16 as in Table II
tiny 32 "$STEPS" TinyMPC_N32
tiny 16 NTOTAL TinyMPC_N16_full

S=$R/scs/scs_teensy
sed "s/k < NTOTAL; ++k/k < $STEPS; ++k/" "$S/src/main.c" > scs_main.c
INC=$(find "$S/lib/scs" -type d ! -path '*indirect*' -printf '-I%p ')
archive libscs.a $INC -- $(find "$S/lib/scs" -name '*.c' ! -path '*indirect*')
link $CC $OPT -I"$S/include" $INC scs_main.c "$S"/src/cpg_*.c start.o libscs.a $LINK -lm -o scs.elf
run SCS_N32 scs.elf

S=$R/ecos/ecos_teensy
INC=$(find "$S/lib/ecos" -type d -printf '-I%p ')
archive libecos.a $INC -- $(find "$S/lib/ecos" -name '*.c' ! -name 'runecos*')
link $CC $OPT -I"$S/include" $INC "$S"/src/*.c start.o libecos.a $LINK -lm -o ecos.elf
run ECOS_N32 ecos.elf

python3 "$HERE/qemu_report.py" "$BENCH" "$WORK"
