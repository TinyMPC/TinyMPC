#!/bin/bash
# Usage: docker/run_demo.sh all|examples|table2|quality|memory|qemu|rawdata|posthoc
# Text output goes to the screen and to $OUT_DIR/<part>.txt.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
BENCH=${BENCH_DIR:-/opt/bench}
OUT=${OUT_DIR:-$(mktemp -d)}
WORK=$(mktemp -d)
mkdir -p "$OUT"
GEN=$BENCH/rocket_landing/tinympc/tinympc_generated
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 PYTHONWARNINGS=ignore

examples() {  # README build, all examples, and the code they generate
  local ok=1 name dir=$WORK/TinyMPC
  mkdir "$dir"
  cp -r "$ROOT"/{CMakeLists.txt,src,include,examples,tests} "$dir"
  mkdir "$dir/build"; cd "$dir/build"
  if ! (cmake .. && cmake --build . -j2) > "$WORK/build.log" 2>&1; then
    tail -5 "$WORK/build.log"; echo "C1 not met"; return
  fi
  for src in "$dir"/examples/*.cpp; do
    name=$(basename "$src" .cpp)
    if "./examples/$name" > "$WORK/$name.log" 2>&1; then echo "EX $name exit 0 | $(tail -1 "$WORK/$name.log")"
    else echo "EX $name failed"; ok=0; fi
  done
  for name in generated_cartpole generated_random; do  # README, "Generate, build and run"
    if cmake --build . --target $name > "$WORK/gen.log" 2>&1 && "./examples/$name" > "$WORK/$name.log" 2>&1
    then echo "GEN $name exit 0 | $(tail -1 "$WORK/$name.log")"
    else echo "GEN $name failed: $(grep -m1 -i 'error' "$WORK/gen.log")"; ok=0; fi
  done
  if ctest > "$WORK/ctest.log" 2>&1; then echo "CTEST $(grep 'tests passed' "$WORK/ctest.log")"
  else echo "CTEST failed (not part of C1)"; fi
  if [ $ok = 1 ]; then echo "C1 ok"; else echo "C1 not met"; fi
}

table2() {  # Table II with the authors' benchmark program, ECOS and SCS
  g++ -std=c++17 -O2 -w -Wl,--wrap=malloc -I"$GEN/src" -I"$GEN/include/Eigen" -I"$GEN/examples" \
      "$ROOT/docker/bench/table2_tinympc.cpp" "$GEN/src/tinympc/admm.cpp" -o "$WORK/t2"
  for cap in 22200 444 222 44; do
    for seed in 0 1 2 3 4 5; do "$WORK/t2" $cap $seed 2> /dev/null; done
  done
  python "$ROOT/docker/bench/table2_baselines.py"
}

quality() {  # same problem for all solvers, first control against Clarabel
  local v
  mkdir "$WORK"/{head,headfix}
  cp -r "$ROOT/src" "$WORK/head"; cp -r "$ROOT/src" "$WORK/headfix"
  patch -s -d "$WORK/headfix" -p1 < "$ROOT/docker/patches/euclidean_soc_projection.patch"
  for v in head headfix; do
    g++ -std=c++17 -O2 -w -DNDEBUG -Wl,--wrap=malloc -I"$WORK/$v/src" -I"$ROOT/include/Eigen" \
      "$ROOT/docker/bench/quality_tinympc.cpp" "$WORK/$v"/src/tinympc/*.cpp -o "$WORK/$v.bin"
  done
  python "$ROOT/docker/bench/quality.py" "HEAD=$WORK/head.bin" "HEAD+projection=$WORK/headfix.bin"
}

memory() { bash "$ROOT/docker/mcu/memory.sh" "$BENCH" "$(mktemp -d)"; }
qemu() { bash "$ROOT/docker/mcu/qemu_count.sh" "$BENCH" "$(mktemp -d)" 10; }
rawdata() { python "$ROOT/docker/bench/raw_data.py" "$BENCH"; }

posthoc() {  # not part of the verdict: which problem the benchmark program solves
  g++ -std=c++17 -O2 -w -Wl,--wrap=malloc -I"$GEN/src" -I"$GEN/include/Eigen" -I"$GEN/examples" \
      "$ROOT/docker/bench/table2_tinympc.cpp" "$GEN/src/tinympc/admm.cpp" -o "$WORK/t2"
  "$WORK/t2" 22200 0 2> /dev/null
  "$WORK/t2" 22200 0 1000 1 1000 1
  "$WORK/t2" 22200 0 100 2 100 1 1e-4  # cache with R + 2 rho, linear term R = 1: the problem as stated
  python "$ROOT/docker/bench/effective_problem.py"
}

part() { echo "==== $1"; "$1" 2>&1 | tee "$OUT/$1.txt"; }

case "${1:-all}" in
  examples|table2|quality|memory|qemu|rawdata|posthoc) part "$1" ;;
  all) for p in examples rawdata memory qemu quality table2; do part $p; done
       python "$ROOT/docker/bench/verdict.py" "$OUT" ;;
  *) echo "unknown part: $1" >&2; exit 2 ;;
esac
