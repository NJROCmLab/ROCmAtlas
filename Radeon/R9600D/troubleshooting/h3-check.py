"""Check the published R9600D case-study tables. No GPU or packages needed."""
import csv
from collections import Counter
from pathlib import Path
from statistics import median


def require(flag, label):
    if not flag:
        raise ValueError(label)


def read(name, count):
    folder = Path(__file__).resolve().parent
    if name in {"serving", "scenes", "shots", "sla"}:
        folder = folder.parent / "minimax-h3" / "benchmarks"
    with (folder / f"h3-{name}-results.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    require(len(rows) == count, name)
    require(all(None not in r and None not in r.values() for r in rows), name)
    return rows


def values(rows, key):
    return [float(r[key]) for r in rows]


def check_med(rows, key, expected):
    require(len(rows) == 3, key)
    require(round(median(values(rows, key)), 3) == expected, (key, expected))


def main():
    conv = read("conv", 56)
    cases = Counter()
    for r in conv:
        env = r["gemm"], r["direct"], r["find_mode"]
        cases[env] += 1
        bad = env[:2] == ("0", "0") and r["op"] == "conv3d" and r["backend_enabled"] == "1"
        require(r["status"] == ("miopenStatusUnknownError" if bad else "ok"), env)
    require(len(cases) == 7 and set(cases.values()) == {8}, "solver matrix")
    require(sum(r["status"] != "ok" for r in conv) == 8, "negative controls")

    serving = read("serving", 36)
    for gpus, expected in [(2, (258.453, 142.399, 86.508)),
                           (4, (168.176, 91.023, 58.891)),
                           (8, (116.199, 65.019, 44.365)),
                           (16, (92.560, 71.138, 36.627))]:
        for name, target in zip(("control", "cache10", "tuned"), expected):
            group = [r for r in serving if r["gpus"] == str(gpus) and r["profile"] == name]
            check_med(group, "first_request_s", target)
            for r in group:
                require(int(r["tp"]) * int(r["ulysses"]) * int(r["ring"]) == gpus, name)

    p2p = read("p2p", 6)
    for policy, request, launch in [("default", 107.414, 277.825), ("off", 99.976, 280.177)]:
        group = [r for r in p2p if r["p2p"] == policy]
        check_med(group, "first_request_s", request)
        check_med(group, "launch_to_mp4_s", launch)

    sla = read("sla", 12)
    for campaign, affinity, load, expected in [
        ("affinity", "all", "masked", 88.069), ("affinity", "local", "masked", 81.137),
        ("loads", "local", "masked", 81.191), ("loads", "local", "full-only", 79.509),
    ]:
        group = [r for r in sla if (r["campaign"], r["cpu_affinity"], r["k_load"])
                 == (campaign, affinity, load)]
        check_med(group, "generation_s", expected)

    scenes = read("scenes", 90)
    for profile, budget, count in [("base20", 40, 30), ("flash8", 30, 27), ("pika4", 20, 30)]:
        group = [r for r in scenes if r["profile"] == profile]
        require(len({(r["scene"], r["run"]) for r in group}) == 30, profile)
        require(set(Counter(r["scene"] for r in group).values()) == {3}, profile)
        require(sum(x < budget for x in values(group, "first_request_s")) == count, profile)
    require(sum(r["screen"] == "review" for r in scenes if r["profile"] == "pika4") == 20,
            "review flags")

    shots = read("shots", 18)
    for clip, dit, total in [("studio", 355.645, 422.566), ("boat", 353.789, 428.477)]:
        group = [r for r in shots if r["clip"] == clip]
        require(values(group, "start_s") == list(range(0, 45, 5)), clip)
        require(round(sum(values(group, "dit_s")), 3) == dit, clip)
        require(round(sum(values(group, "request_s")), 3) == total, clip)
    print("OK: 6 tables, 218 records. Timing and probe checks only.")


if __name__ == "__main__":
    main()
