"""Compare the emulated runs with the authors' measurements on the Teensy 4.1."""
import re
import sys

import openpyxl

bench, work = sys.argv[1:3]
FOLDER = f"{bench}/Results/TinyMPC CDC benchmarks/Rocket Landing/Rocket Landing STM32 "


def board(solver, horizon):
    sheet = openpyxl.load_workbook(FOLDER + solver + ".xlsx", data_only=True)[f"horizon {horizon}"]
    rows = [r[:2] for r in sheet.iter_rows(min_row=3, values_only=True)]
    return [(int(i), t) for i, t in rows if isinstance(i, (int, float)) and isinstance(t, (int, float))]


def emulated(name):
    with open(f"{work}/{name}.txt", encoding="utf-8", errors="replace") as file:
        text = file.read()
    rows = [(int(a), int(b)) for a, b in re.findall(r"^\s*(\d+)\s+(\d+)\s*$", text, re.M)]
    extra = re.findall(r"^(?:HEAP|LANDING|FAULT).*$", text, re.M)
    return rows, extra


per_iter = {}
for solver, name, horizon in (("TinyMPC", "TinyMPC_N32", 32), ("SCS", "SCS_N32", 32), ("ECOS", "ECOS_N32", 32),
                              ("TinyMPC", "TinyMPC_N16_full", 16)):
    ours, extra = emulated(name)
    theirs = board(solver, horizon)
    if not ours:
        print(f"QEMU {name}: no output {extra}")
        continue
    same = sum(a[0] == b[0] for a, b in zip(ours, theirs))
    count = sum(n for _, n in ours) / sum(i for i, _ in ours)
    micros = sum(t for _, t in theirs) / sum(i for i, _ in theirs)
    if horizon == 32:
        per_iter[solver] = (count, micros)
    print(f"QEMU {name}: {len(ours)} solves, iterations equal to the board's in {same} of "
          f"{min(len(ours), len(theirs))}; {count:.0f} instructions per iteration (board {micros:.1f} us = "
          f"{micros * 600:.0f} cycles); {'; '.join(extra)}")
for solver in ("SCS", "ECOS"):
    if solver in per_iter and "TinyMPC" in per_iter:
        a, b = per_iter[solver], per_iter["TinyMPC"]
        print(f"QEMU {solver}/TinyMPC per iteration at N=32: instructions {a[0] / b[0]:.1f}x, board time {a[1] / b[1]:.1f}x")
