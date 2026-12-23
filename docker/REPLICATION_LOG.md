---
venue: ICRA
year: 2026
repo: TinyMPC__TinyMPC
url: https://github.com/TinyMPC/TinyMPC
commit: 023f36b
pr_base_commit: 7adecb8
paper: "Code Generation and Conic Constraints for Model-Predictive Control on Microcontrollers with Conic-TinyMPC"
languages: C++ (Eigen)
ros: none
upstream_docker: none
replication_files: "Dockerfile, .dockerignore, docker/run_demo.sh, docker/bench/*, docker/mcu/*, docker/patches/euclidean_soc_projection.patch"
base_image: python:3.11-slim-bookworm
gpu_required: "no"
data: "downloaded: the authors' benchmark programs, problem data and raw board measurements (mcu-solver-benchmarks dfa77a5)"
demo: "README build and examples; authors' raw timing data re-analysed; authors' Teensy 4.1 programs cross-compiled (memory) and run on an emulated Cortex-M7 (QEMU); first control compared with Clarabel; rocket-landing Table II with ECOS and SCS"
run_command: "docker build -t tinympc:demo . && docker run --rm tinympc:demo"
result: partial
result_detail: "No boards here. Reproduced: static memory of the Teensy program (67424 bytes for every N, as in the authors' spreadsheet), solutions within 0.94 % of Clarabel on the landing problem, and from the authors' raw data 13.5x (SCS) and 139.6x (ECOS) per iteration (paper 13.8x, 142.7x). Not reproduced: Table II, TinyMPC landing error 1.37 (paper 0.87), not below ECOS 1.18 or SCS 1.20 at 1000 ms; generated code does not compile at 023f36b, builds and runs on main 7adecb8. Safety-filter 20.4x and 7.2x are not in the released data (max 3.2x and 2.0x). [demo] RESULT: FAIL (023f36b: C1, C2 fail; main 7adecb8: only C2 fails)"
fixes: "none to upstream files; ECOS and SCS closed loops, Clarabel comparison and Cortex-M7 start-up code written by us; optional patch for the cone projection, which is not Euclidean for mu other than 1"
image_size: 1.8 GB
build_minutes: 4
work_minutes: 65
date: "2026-12-23"
---

## Which commit is which

The replication was made with 023f36b. This branch starts from main at 7adecb8 (2026-12-15), which contains PR 85, 86
and 89, and the whole demo was run again there. Unless a line says otherwise:

- numbers of the library (`examples`, `quality`) are given for both commits;
- numbers of the benchmark programs (`table2`, `memory`, `qemu`, `rawdata`, `posthoc`) do not use this repository's
  library but the authors' `mcu-solver-benchmarks` at dfa77a5. They were identical in both runs.

| Part | 023f36b | main 7adecb8 |
|---|---|---|
| C1 README build, examples, generated code | FAIL (generated code) | PASS (9 examples, both generated programs, 2 of 2 tests) |
| C2 Table II | FAIL | FAIL (same numbers) |
| C4 first control against Clarabel, landing | PASS, at most 0.94 % | PASS, at most 0.03 % |
| C5 memory of the Teensy program | PASS | PASS (same numbers) |

## Summary

Partial. The paper adds second-order cones and code generation to TinyMPC and compares it with OSQP, SCS and
ECOS on two microcontrollers. We have neither board nor a Crazyflie, so no time was measured on hardware.

What we could confirm:

- The solver gives correct solutions on the paper's rocket-landing problem. With tolerance 1e-4 the first control
  is within 0.03 % of Clarabel on main (0.94 % at 023f36b) in all 301 states, for both weightings that the authors' programs use.
- The authors' Teensy 4.1 program has the static memory in their spreadsheet, for all nine horizons, and its solve
  function never allocates memory.
- The authors' raw board measurements give the per-iteration speed-ups of Fig. 3b: 13.5x over SCS and 139.6x over
  ECOS (paper 13.8x and 142.7x).

What we could not confirm:

- **Table II.** The authors' own program lands with an error of 1.37, not 0.87, at every time budget. Run on
  an emulated Cortex-M7, it needs exactly the iterations recorded on the authors' board in all 301 steps, and it
  ends at 1.38. ECOS and SCS do slightly better than TinyMPC when they have time (1.18 and 1.20).
  TinyMPC does violate the constraints far less than SCS and ECOS at 20 ms and 10 ms, which is the table's main point.
- **Safety-filter speed-ups (20.4x, 7.2x).** The released raw data give at most 3.2x and 2.0x. They fit the first
  arXiv version, which claimed 2.5x. Data for the final Fig. 3a are not released.

Code generation did not work at 023f36b (the generated code did not compile). It works on main (PR 85 and 89).

Two remarks on the library, both checked on main:

- The cone projection is a Euclidean projection only for mu = 1. When the cone alone decides the control, the first
  control is off by about 10 % (median) and up to 45 % in our own test. A small optional patch corrects it. The landing
  problem of the paper is not affected.
- `tiny_set_cone_constraints` is declared with the input cones first and defined with the state cones first, so
  callers that follow the header get the two sets of cones exchanged.

## Repository

- C++ core of TinyMPC, version 0.2.0, with bundled Eigen. No Dockerfile. No tests at 023f36b; two tests on main.
- The benchmark programs of the paper are in `RoboticExplorationLab/mcu-solver-benchmarks` (dfa77a5): Teensy and
  STM32 programs for TinyMPC, OSQP, SCS and ECOS, problem data, and spreadsheets with raw measurements.
- The library in this repository differs from the program in the benchmark repository. The library uses
  dynamic Eigen matrices of `double`; the benchmark program uses fixed-size matrices of `float`.
- Three papers share the repository: TinyMPC (ICRA 2024), adaptive rho (IROS 2025) and this one. Only this one was
  replicated.

### Claims of the paper

Text and tables were read from arXiv 2403.18149v3 (8 May 2026), as text and as page images.

| Claim | Paper | Here |
|---|---|---|
| Rocket landing, time per iteration, SCS / TinyMPC (Fig. 3b) | 13.8x average | 13.5x from the authors' raw data |
| Rocket landing, time per iteration, ECOS / TinyMPC (Fig. 3b) | 142.7x average | 139.6x from the authors' raw data |
| Iterations possible in 20 ms, N=16 (ECOS / SCS / TinyMPC) | 3 / 33 / 444 | 2.9 / 32.6 / 445 from the raw data |
| Safety filter, OSQP / TinyMPC, states 2 to 32 (Fig. 3a) | up to 20.4x | released data: up to 3.2x |
| Safety filter, OSQP / TinyMPC, horizon 4 to 100 (Fig. 3a) | up to 7.2x | released data: up to 2.0x |
| No dynamic allocation in the generated code | yes | yes in the benchmark program; no in this library |
| Table II, landing error and violation | see below | not reproduced |
| N=256 landing problem would fit on the 128 kB Feather | yes | very tight, see Limitations |
| Crazyflie experiments | figures | not testable |

## Steps

1. **Pass criterion.** Written before the first build and not changed afterwards, also not for main:
   - C1: the README build works, the 8 examples exit with 0 (9 on main), and the generated code builds and runs.
   - C2: Table II with the authors' program and iteration caps. TinyMPC landing error within 10 % of 0.87 and violation
     at most 0.05 (1000, 20, 10 ms); SCS within 15 % of 1.35/1.36/1.37/2.11; ECOS at 1000 ms within 10 % of 1.33;
     TinyMPC below SCS in every budget. Mean of noise seeds 1 to 5.
   - C4: same problem for all solvers, tolerance 1e-4. Error of the first control against Clarabel: median at most
     1 %, largest at most 5 %. (There is no C3.)
   - C5: static RAM of the Teensy program within 10 % of the authors' spreadsheet for every horizon, and no heap
     allocation in the solve function.
   - All four must pass. Emulated instruction counts and the raw-data analysis are indications only; we had looked at
     the raw data before writing the criterion.
2. **Build and examples, 023f36b.** `cmake .. && cmake --build .` works and all 8 examples run. The README of that commit then says to follow
   "the same building steps" in the generated directory. That fails:

   ```
   CMake Error: The source directory ".../tinympc_generated_code_cartpole_example" does not appear to contain CMakeLists.txt.
   ```

   Compiled by hand, the generated `tiny_data.cpp` fails too, because its initialisers no longer match the structs:

   ```
   error: cannot convert 'Eigen::Matrix<double, -1, -1>' to 'int' in initialization
   ```

   **On main (7adecb8)** the README has new targets, `generated_cartpole` and `generated_random`. Both build, run and print
   `Hooray! Solved with no error!`. All 9 examples run and `ctest` passes. The `examples` part of the demo now follows
   the README of main.
3. **Table II, TinyMPC.** `table2_tinympc.cpp` runs the authors' solver code and settings on the host with the paper's iteration caps
   (444 in 20 ms, scaled for the other budgets).
4. **Table II, ECOS and SCS.** The authors' programs are single problems generated by CVXPYgen, and the ECOS one solves
   only one step per build. We wrote the closed loop in Python (`table2_baselines.py`) with the same weights,
   tolerances (0.01 absolute, 0.001 relative) and caps. Our first run had a wrong column offset for ECOS; its ECOS
   numbers were discarded.
5. **Check of our loop.** With the authors' cap of 500, mean iteration counts agree with their board data: TinyMPC N=16
   96.5 (board 97.0), N=32 140.7 (141.5); SCS N=16 29.7 (29.73).
6. **Solution quality.** `quality.py` gives the same problem to TinyMPC, ECOS, SCS and Clarabel. In the landing problem the
   cone never decides the first control on its own, so we added our own near-hover test with 200 random states.
   It was added after seeing the first results and is not part of the criterion. For the second run (main) we added a
   variant with low thrust ("rising") for mu = 0.5, 1 and 2, where wide cones are active too.
7. **Memory.** `memory.sh` builds the authors' Teensy programs with PlatformIO (teensy 4.18.0).
8. **Emulation.** `qemu_count.sh` links the authors' Teensy programs with our own start-up code and runs them on QEMU's
   mps2-an500 board (Cortex-M7), where one timer unit is one instruction. This needed `mode_t`, the exception-table
   symbols and `_init`/`_fini` to be defined, and the vendored libraries to be linked as archives.
9. **Why 1.37 and not 0.87?** See "Table II" below. This analysis (`posthoc`) was done after the results.

Builds used at most 3 parallel jobs (the image build itself is mostly downloads). Containers had 2 CPUs and no GPU, on
a shared computer.

## Result

At 023f36b the full demo was run three times with identical numbers. On main it was run once. Output on main:

```
[demo] C1 README build, examples and generated code: PASS
[demo] C2 Table II: FAIL
[demo] C4 same problem, HEAD against Clarabel: PASS
[demo] C5 memory of the Teensy program: PASS
[demo] RESULT: FAIL
```

At 023f36b C1 was FAIL too.

### Table II (rocket landing, N=16)

This table does not depend on the version of the library: it uses the authors' benchmark programs.

Mean of five noise seeds. The paper does not define "total violation" in detail; ours is the sum over the steps
of the cone and box excess of the applied control, so only its order of magnitude can be compared.

| Solver | Budget | Landing error, paper | Landing error, here | Violation, paper | Violation, here |
|---|---|---|---|---|---|
| TinyMPC | 1000 ms | 0.87 | 1.37 | 0.01 | 0.18 |
| TinyMPC | 20 ms | 0.87 | 1.37 | 0.01 | 0.18 |
| TinyMPC | 10 ms | 0.87 | 1.37 | 0.01 | 0.18 |
| TinyMPC | 2 ms | 0.87 | 1.37 | 4.43 | 0.99 |
| SCS | 1000 ms | 1.35 | 1.20 | 2.04 | 0.54 |
| SCS | 20 ms | 1.36 | 2.02 | 5.48 | 149.5 |
| SCS | 10 ms | 1.37 | 4.03 | 10.59 | 78.5 |
| SCS | 2 ms | 2.11 | diverges | 22.84 | diverges |
| ECOS | 1000 ms | 1.33 | 1.18 | 0.00 | 12.2 (0 in four of five seeds) |
| ECOS | 20 ms | 629 | 785 | 132.6 | 19605 |
| ECOS | 10 ms | 939 | 43965 | 1757 | 1.4e7 |

- SCS starts cold here, as in the authors' program. With warm start its landing error is 1.16 to 1.19 in every budget,
  but the violation is still 21 at 20 ms and 188 at 2 ms.
- The TinyMPC number does not depend on our loop. The authors' unmodified solver and loop, with their noise seed, run on
  the emulated Cortex-M7, match the board's iteration count in 301 of 301 steps and end at 1.3812.
- The solvers in Table II do not solve the same problem. The released TinyMPC program uses Q=100 with the Riccati terminal cost;
  the ECOS and SCS programs use Q=1000 with the terminal cost equal to Q.
- The TinyMPC program also solves a different problem from the one stated. It has two penalty terms on the control (box and
  cone) but only one rho in its cached matrices, so the converged solution belongs to R - rho = 0 instead of R = 1.
  Exact solutions of that problem give the program's result:

| Problem solved exactly with Clarabel, no noise | Landing error | TinyMPC program |
|---|---|---|
| Q=100, R=1, as stated | 0.962 | - |
| Q=100, R=0, linear term 2 u_ref | 1.3602 | 1.3655 (1.3602 with tolerance 1e-4) |
| Q=1000, R=0, linear term u_ref | 1.0148 | 1.0151 |
| Q=100, R=1, cache with R + 2 rho (the weighting of PR 85) | 1.0909 | 1.0909 with tolerance 1e-4 |

- The last row is our change of the weights in the released program. The exact solution there differs from 0.962
  because the terminal cost comes from the cache. PR 85 made the same correction in this repository's library.
- So the landing error is set by the weights and not by the solver. No set-up that we tried gave 0.87. Table II is the same
  in all three arXiv versions, so it may come from an older program.

### Solution quality at tolerance 1e-4

Error of the first control against Clarabel (tolerance 1e-9), median / largest.

| Test | 023f36b | 023f36b + patch | main 7adecb8 | main + patch |
|---|---|---|---|---|
| Landing, Q=100 (301 states) | 0.035 / 0.67 % | same | 0.004 / 0.03 % | same |
| Landing, Q=1000 (301 states) | 0.023 / 0.94 % | same | 0.002 / 0.01 % | 0.002 / 0.01 % |
| Near hover, cone active (36 states, our test) | 10.3 / 46.2 % | 0.69 / 0.91 % | 9.8 / 45.5 % | 0.0002 / 0.001 % |
| Near hover, cone inactive (164 states, our test) | 0.69 / 1.05 % | same | 0.0002 / 0.001 % | same |

At the same tolerance ECOS and SCS have medians of 0.6 to 6.0 % and largest errors of 4 to 22 %. A tolerance does not
mean the same thing in every solver, so this is no ranking.

This branch only builds the two "main" columns. The two others are from the fork branch below.

**The projection.** `project_soc` computes `0.5 (1 + mu t/|v|) (v, |v|/mu)`. For mu = 1 this is equation (21) of the paper. For
other mu it lands on the cone, but not at the nearest point, so ADMM converges to a wrong answer. The nearest point has
`t' = (mu |v| + t) / (1 + mu^2)` and `v' = mu t' v/|v|`. The paper's landing problem has mu = 0.25. The landing results
hide the fault because the box limits also bind whenever the cone is active. The authors' benchmark program has the same function.

**Is it only a different convention?** We looked for one and found none:

- The cone is `|v| <= mu t` everywhere: in the code (`a <= mu * t` returns the point unchanged), in the feasibility
  checks of the Python and Julia landing examples, and in the authors' `gen_rocket.py` (`norm([u1,u2]) <= alpha_max * u3`,
  with 0.25). The paper only gives the cone and projection for mu = 1 (equations 20 and 21).
- The released formula is the exact projection in scaled coordinates `(v, mu t)`, mapped back. It would be right if ADMM
  also worked in those coordinates. But the slack, the dual and the penalty rho are applied to the unscaled control, so the
  projection must be the nearest point in the unscaled space.
- For mu = 1 the released function agrees with Clarabel. In our low-thrust test on main (200 states, cone active in 199,
  186 and 164), the median error of the first control for mu = 0.5 / 1 / 2 is 240 / 0.007 / 49 % as released and
  0.01 / 0.007 / 0.003 % with the patch. The large percentages come from controls that are close to zero.
- It is not a question of tolerance. In the near-hover test with tolerance 1e-8 the error stays at 45 % (rho = 1) and 40 %
  (rho = 5), and with the patch it is below 0.001 %. In three states that we looked at, the released control is feasible but
  its cost, in the problem given to both solvers, is higher than the optimum.
- The Clarabel problem is the one that TinyMPC solves: same dynamics, horizon, weights, bounds and cone, zero state
  reference, and the terminal cost taken from TinyMPC's own cache (Pinf - rho I). With the cone inactive both agree within 0.001 %.
- With the patched function in the authors' Table II program the landing error does not change (1.3657 against 1.3655
  without noise). The sum of violations at tolerance 0.01 goes from 0.17 to 0.45 at 1000 ms and from 1.10 to 0.52 at 2 ms.

### Order of the cone arguments

Read on main (7adecb8); the same at 023f36b.

- `tiny_api.hpp`, lines 16-18: `Acu, qcu, cu, Acx, qcx, cx` (input cones first).
- `tiny_api.cpp`, lines 181-183: `Acx, qcx, cx, Acu, qcu, cu` (state cones first). The types are the same, so it compiles.
- `examples/rocket_landing_mpc.cpp` (line 94) and the Python, Julia and MATLAB bindings call it with the input cones first.
- A small test: asking for cu = 0.25 and cx = 0.5 in the header's order stores cu = 0.5 and cx = 0.25. Asking for one input
  cone only gives 0 input cones and 1 state cone.
- We tested this only in C++. The bindings were read, not run.

### Time per iteration

From the authors' raw measurements on the Teensy 4.1:

| N | 2 | 4 | 8 | 16 | 32 | mean | paper |
|---|---|---|---|---|---|---|---|
| SCS / TinyMPC, per iteration | 14.1 | 12.3 | 12.0 | 13.7 | 15.3 | 13.5 | 13.8 |
| ECOS / TinyMPC, per iteration | 112 | 107 | 130 | 156 | 193 | 139.6 | 142.7 |
| SCS / TinyMPC, per complete solve | 9.2 | 9.5 | 13.5 | 4.2 | 3.6 | 8.0 | - |
| ECOS / TinyMPC, per complete solve | 77 | 78 | 64 | 55 | 48 | 64 | - |

TinyMPC needs more iterations than the others, so its advantage over a complete solve is smaller than the per-iteration number.
It is still clear.

Emulated Cortex-M7, N=32 (indication only: QEMU counts instructions and models neither caches, slow memory nor
dual issue):

| | Instructions per iteration | Board, cycles per iteration | Same iteration count as the board |
|---|---|---|---|
| TinyMPC | 43015 | 54954 | 10 of 10 solves |
| SCS | 293856 | 830359 | 10 of 10 solves |
| ECOS | 4013558 | 10574045 | 1 of 1 solve |
| SCS / TinyMPC | 6.8x | 15.1x | |
| ECOS / TinyMPC | 93.3x | 192.4x | |

About half of the measured advantage is fewer instructions. The rest is fewer cycles per instruction (1.3 against 2.6 to 2.8),
which would fit the slower heap memory and sparse data access of SCS and ECOS; we did not test that.

### Memory (Teensy 4.1 program)

- Static RAM (RAM1 variables): 67424 bytes for N = 2 to 256, equal to the authors' spreadsheet. SCS (90976) and ECOS
  (76832) at N=32 are equal too.
- The number does not grow with N because the TinyMPC workspace is a local variable of `main` and so lives on the
  stack: 1960 bytes at N=2, 8040 at N=16, 14944 at N=32 and 111728 at N=256. The size report does not show it.
- SCS and ECOS take 467 kB and 437 kB from the heap at N=32 in the emulated run.
- The library in this repository makes heap allocations in every ADMM iteration (about 75 at 023f36b; 94 to 177 on main,
  depending on the problem), so "no dynamic allocation" holds
  for the benchmark program and not for this code (the open PR 90 removes them).

## How to reproduce

This branch (main 7adecb8):

```bash
docker build -t tinympc:demo .
docker run --rm tinympc:demo                             # everything, about 5 min
docker run --rm tinympc:demo docker/run_demo.sh posthoc  # why the landing error is 1.37
```

The replicated commit 023f36b, with the comparison of both versions:

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/TinyMPC__TinyMPC.git
cd TinyMPC__TinyMPC
docker build -t tinympc:replication .
docker run --rm tinympc:replication
```

Single parts: `examples`, `rawdata`, `memory`, `qemu`, `quality`, `table2`, `posthoc`. To keep the text output, add
`-e OUT_DIR=/out -v <folder>:/out` (the folder must be writable by the container's user).
The demo ends with `RESULT: FAIL`; that is the expected output, since C2 (Table II) is not met.

## Limitations / notes

- **No hardware.** All board times are the authors' measurements. The Crazyflie experiments were not attempted.
- **Written by us, not by the authors:** everything in `docker/`, that is the ECOS and SCS loops of Table II, the
  violation measure, the Clarabel comparison, the near-hover test, and the start-up code and Arduino substitute for QEMU.
- ECOS and SCS ran in double precision from Python; TinyMPC in single precision, as in the authors' programs.
- The caps for 1000, 10 and 2 ms are scaled from the paper's caps for 20 ms.
- **Feather claim (N=256 in 128 kB).** The stack frame alone takes 111728 of 131072 bytes, which leaves 19 kB for everything
  else. We did not build that program for the Feather, so we cannot say if it fits.
- The rocket spreadsheets are named "STM32", but their times and memory layout are those of the Teensy 4.1.
- `rocket_landing_mpc.cpp` in this repository does not use the cones: it never sets `en_state_soc` or `en_input_soc`, which are
  0 by default (`tiny_setup` leaves them off, and `tiny_set_cone_constraints` does not switch them on; the Python and Julia
  interfaces do). Unchanged on main. There, the thrust cone is exceeded by up to 0.69 in the example. With both flags set and
  the cone arguments in the order of the definition, the thrust cone holds in every step.
- **Fixed on main:** at 023f36b rho was added twice to Q and R (issue 83, PR 85), which explains the 0.69 % offset above.
  It is gone on main. Issue 79 reports a mismatch with Clarabel.
- **Other papers in this repository.** ICRA 2024 (TinyMPC): not tested. IROS 2025 (adaptive rho): at 023f36b the
  sensitivities are hard-coded for one quadrotor; PR 86 fixed that on main.
- **Optional, not applied:** the Euclidean cone projection
  (`docker/patches/euclidean_soc_projection.patch`, applies to 023f36b and 7adecb8).

## Reviewer note (2026-12-23)

- Result `partial` confirmed: no time was measured on a board, Table II does not come out, and the generated code does not compile at 023f36b (it does on main).
- **The fault in `project_soc` was confirmed separately**, with 1500 random points for each slope against a numerical search for the nearest point: exact for mu = 1; for mu = 0.25, 0.5 and 2 the released function is off by 2.06, 0.70 and 0.34 on average, and the patched one agrees within 1e-7. Its test for the lower cone (`a <= -mu t`) is also right only for mu = 1. The function is the same on main (7adecb8).
- In the paper's landing problem (mu = 0.25) the fault does not change the result, because the box limits bind at the same time. The 10 % and 46 % (023f36b; 45 % on main) come from our own near-hover test, which was added after the first results.
- The per-iteration speed-ups were computed again from the authors' spreadsheets, as total time over total iterations: 13.4x over SCS and 139.5x over ECOS (ECOS has only 6 to 13 measured solves per horizon). These are the authors' measurements, so this checks their arithmetic and not the speed itself.
- Table II was compared with ECOS and SCS loops and a violation measure written by us. For the TinyMPC rows only the authors' code was used, and the landing error is 1.37 in the paper's own set-up as released. The criterion file is older than the first build.
