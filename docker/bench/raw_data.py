"""Speed-ups from the authors' raw board measurements (paper Fig. 3).

The spreadsheets are in mcu-solver-benchmarks/Results. The files are named
STM32, but those of the rocket landing were taken on the Teensy 4.1.
"""
import re
import statistics as st
import sys

import openpyxl

ROOT = sys.argv[1] + "/Results/TinyMPC CDC benchmarks/"


def pairs(rows, col):
    num = (int, float)
    return [(r[col], r[col + 1]) for r in rows
            if isinstance(r[col], num) and isinstance(r[col + 1], num) and r[col] > 0]


def summary(data):
    """Mean time per iteration, mean time per solve, mean and largest iteration count."""
    return (st.mean(t / i for i, t in data), st.mean(t for _, t in data),
            st.mean(i for i, _ in data), max(i for i, _ in data))


def rocket():
    res = {}
    for solver in ("TinyMPC", "SCS", "ECOS"):
        book = openpyxl.load_workbook(f"{ROOT}Rocket Landing/Rocket Landing STM32 {solver}.xlsx", data_only=True)
        for sheet in book:
            data = pairs(list(sheet.iter_rows(min_row=3, values_only=True)), 0)
            if len(data) > 2:
                res[solver, int(sheet.title.split()[1])] = summary(data)
    print("RAW rocket landing: us per iteration, iterations, ms per solve")
    for (solver, n), (it, solve, count, _) in res.items():
        print(f"RAW   {solver:8s} N={n:<4d} {it:9.2f} {count:7.1f} {solve / 1000:9.2f}")
    for solver, paper in (("SCS", 13.8), ("ECOS", 142.7)):
        ns = [n for n in (2, 4, 8, 16, 32) if (solver, n) in res]
        it = [res[solver, n][0] / res["TinyMPC", n][0] for n in ns]
        full = [res[solver, n][1] / res["TinyMPC", n][1] for n in ns]
        print(f"RAW {solver}/TinyMPC, N={ns}: per iteration {[round(v, 1) for v in it]} mean {st.mean(it):.1f} "
              f"(paper {paper}); per complete solve {[round(v, 1) for v in full]} mean {st.mean(full):.1f}")


def safety():
    res = {}
    for solver in ("OSQP", "TinyMPC"):
        book = openpyxl.load_workbook(f"{ROOT}Safety Filter/Safety Filter STM32 {solver}.xlsx", data_only=True)
        for axis, sheet in zip("nN", book):
            rows = list(sheet.iter_rows(values_only=True))
            for col, head in enumerate(rows[1]):
                size = re.match(r"n (?:states|horizon) = (\d+)", str(head))
                data = pairs(rows[2:], col) if size else []
                if len(data) > 2:
                    res[solver, axis, int(size[1])] = summary(data)
    for axis, paper in (("n", 20.4), ("N", 7.2)):
        sizes = sorted(s for (solver, a, s) in res if solver == "OSQP" and a == axis)
        it = [res["OSQP", axis, s][0] / res["TinyMPC", axis, s][0] for s in sizes]
        full = [res["OSQP", axis, s][1] / res["TinyMPC", axis, s][1] for s in sizes]
        print(f"RAW OSQP/TinyMPC, {axis}={sizes}: per iteration {[round(v, 1) for v in it]} max {max(it):.1f} "
              f"(paper: up to {paper}); per complete solve {[round(v, 1) for v in full]}")


rocket()
safety()
