"""Apply the pass criterion that was fixed before the first run (see the replication log)."""
import re
import statistics as st
import sys

out = sys.argv[1]
SHEET = {"TinyMPC": {n: 67424 for n in (2, 4, 8, 16, 32, 64, 128, 192, 256)}}  # authors' spreadsheet, bytes
PAPER = {"TinyMPC": {1000: 0.87, 20: 0.87, 10: 0.87, 2: 0.87}, "SCS": {1000: 1.35, 20: 1.36, 10: 1.37, 2: 2.11},
         "ECOS": {1000: 1.33}}
CAPS = {22200: 1000, 444: 20, 222: 10, 44: 2}


def read(name):
    with open(f"{out}/{name}.txt", encoding="utf-8") as file:
        return file.read()


def table2(text):
    data = {}
    for line in text.splitlines():
        m = re.match(r"T2 (\w+)", line)
        if not m:
            continue
        val = dict(re.findall(r"(\w+)=(\S+)", line))
        ms = CAPS[int(val["cap"])] if m[1] == "TinyMPC" else int(val["ms"])
        name = m[1] + (" warm" if val.get("warm") == "1" else "")
        if val["seed"] != "0":
            data.setdefault((name, ms), []).append((float(val["viol"]), float(val["err"])))
    mean = {k: (st.mean(v[0] for v in d), st.mean(v[1] for v in d)) for k, d in data.items()}
    for (name, ms), (viol, err) in mean.items():
        print(f"  {name:9s} {ms:5d} ms  violation {viol:12.2f}  landing error {err:9.2f}")
    ok = all(abs(mean["TinyMPC", ms][1] / ref - 1) <= 0.10 for ms, ref in PAPER["TinyMPC"].items())
    ok &= all(mean["TinyMPC", ms][0] <= 0.05 for ms in (1000, 20, 10))
    ok &= all(abs(mean["SCS", ms][1] / ref - 1) <= 0.15 for ms, ref in PAPER["SCS"].items())
    ok &= abs(mean["ECOS", 1000][1] / 1.33 - 1) <= 0.10
    ok &= all(mean["TinyMPC", ms][1] < mean["SCS", ms][1] for ms in PAPER["SCS"])
    return bool(ok)


def quality(text):
    landing = text.split("near hover")[0]
    rows = re.findall(r"QUAL HEAD +error of u0, all: median (\S+) % max (\S+) %", landing)
    return len(rows) == 2 and all(float(a) <= 1.0 and float(b) <= 5.0 for a, b in rows)


def memory(text, t2):
    ram = {int(n): int(v) for n, v in re.findall(r"MEM TinyMPC N=(\d+) .*ram1_variables=(\d+)", text)}
    ok = all(n in ram and abs(ram[n] / v - 1) <= 0.10 for n, v in SHEET["TinyMPC"].items())
    return ok and set(re.findall(r"mallocs=(\d+)", t2)) == {"0"}


def main():
    t2 = read("table2")
    checks = {
        "C1 README build, examples and generated code": "C1 ok" in read("examples"),
        "C2 Table II": table2(t2),
        "C4 same problem, HEAD against Clarabel": quality(read("quality")),
        "C5 memory of the Teensy program": memory(read("memory"), t2),
    }
    for name, ok in checks.items():
        print(f"[demo] {name}: {'PASS' if ok else 'FAIL'}")
    print(f"[demo] RESULT: {'PASS' if all(checks.values()) else 'FAIL'}")


main()
