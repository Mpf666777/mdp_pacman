"""
tune_params.py - one-at-a-time parameter study for the 6CCSARDM coursework agent.

Varies ONE parameter at a time, keeping the others at the baseline (your current code):
  1. ghost direction:  BFS blocks the cell the ghost just came from (on) vs plain BFS (off)
  2. ghost penalty:    maximum ghost penalty at the ghost cell (100 ... 2000)
  3. range fraction:   ghostRange = max(2, int(avgDist * fraction)), fraction 1/2 ... 4/5
gamma is fixed (0.9). Every configuration uses the same seeds, on smallGrid and
mediumClassic (25 games per seed) and mediumMaze (1 game per seed, --maxMoves 300).

Your agent file is NOT modified: the script imports it and overrides the attributes
after your own __init__ / registerInitialState run.

Results are appended to a CSV as each run finishes, so you can stop (Ctrl+C) and
re-run the same command later: finished runs are skipped.

Modes:
    one-at-a-time (default): vary one parameter, others at BASELINE
    --grid:                  every combination of the three parameters
    --refine N:              re-test only the N best combinations already in the CSV

Usage (from the pacman-cw folder, pacman conda env active):
    python tune_params.py                          # one-at-a-time, 30 seeds
    python tune_params.py --grid --nseeds 5        # stage 1: all combinations, 5 seeds
    python tune_params.py --refine 8 --nseeds 30   # stage 2: best 8 combinations, 30 seeds
    python tune_params.py --grid --penalties 250 500 1000 2000 --fractions 0.5 0.65 0.8
    python tune_params.py --summary-only [--grid]  # just print tables from the CSV
Keep this file out of your submission zip.
"""

import argparse
import contextlib
import csv
import importlib
import io
import os
import statistics
import sys
import time
from multiprocessing import Pool

# ---------------- study settings ----------------
GAMMA = 0.9
BASELINE = {"direction": True, "penalty": 500, "fraction": 0.75}    # your current code
STUDIES = {
    "direction": [True, False],
    "penalty": [100, 250, 500, 750, 1000, 1100, 1250, 1500, 1750, 2000],
    "fraction": [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8],
}
LAYOUTS = {
    # layout: (games per seed, extra pacman.py args, time limit in seconds)
    "smallGrid": (25, [], 5 * 60),
    "mediumClassic": (25, [], 25 * 60),
    "mediumMaze": (1, ["--maxMoves", "300"], 2 * 60),
}
# Attribute names used in your agent (change here if you rename them)
ATTR_GAMMA = "gamma"
ATTR_PENALTY = "ghostMaxReward"     # stored as a negative number in your code
ATTR_AVGDIST = "avgDist"
ATTR_RANGE = "ghostRange"
ATTR_PREVGHOST = "prevGhost"

FIELDS = ["direction", "penalty", "fraction", "layout", "seed", "games", "wins",
          "ghostRange", "seconds", "error"]


def marks_for(layout, wins):
    """Functionality marks for one run (marksheet formulas)."""
    if layout == "smallGrid":
        return min(35, 5 + 30 * wins / 20)
    if layout == "mediumClassic":
        return min(35, 5 + 30 * wins / 10)
    return 20 if wins >= 1 else 0


class NoGhostMemory(dict):
    """Replaces prevGhost so the BFS never blocks the ghost's previous cell."""
    def get(self, key, default=None):
        return None


def patch_agent(cls, direction, penalty, fraction):
    """Make every new agent instance use this configuration."""
    if not hasattr(cls, "_orig_init"):
        cls._orig_init = cls.__init__
        cls._orig_register = cls.registerInitialState

    def patched_init(self, *args, **kwargs):
        cls._orig_init(self, *args, **kwargs)
        setattr(self, ATTR_GAMMA, GAMMA)
        setattr(self, ATTR_PENALTY, -abs(penalty))

    def patched_register(self, state):
        cls._orig_register(self, state)
        avg = getattr(self, ATTR_AVGDIST)
        setattr(self, ATTR_RANGE, max(2, int(avg * fraction)))
        if not direction:
            setattr(self, ATTR_PREVGHOST, NoGhostMemory())

    cls.__init__ = patched_init
    cls.registerInitialState = patched_register


def run_one(job):
    """One evaluation: one configuration, one layout, one seed."""
    pacman_dir, module_name, agent_name, direction, penalty, fraction, layout, seed = job
    n_games, extra, _ = LAYOUTS[layout]
    os.chdir(pacman_dir)
    if pacman_dir not in sys.path:
        sys.path.insert(0, pacman_dir)

    result = {"direction": direction, "penalty": penalty, "fraction": fraction,
              "layout": layout, "seed": seed, "games": n_games, "wins": 0,
              "ghostRange": "", "seconds": 0.0, "error": ""}
    try:
        cls = getattr(importlib.import_module(module_name), agent_name)
        patch_agent(cls, direction, penalty, fraction)
        import pacman
        argv = ["-q", "-n", str(n_games), "-p", agent_name, "-l", layout,
                "--seed", str(seed)] + extra
        start = time.time()
        with contextlib.redirect_stdout(io.StringIO()):
            games = pacman.runGames(**pacman.readCommand(argv))
        result["seconds"] = round(time.time() - start, 1)
        result["wins"] = sum(1 for g in games if g.state.isWin())
        agents = getattr(games[0], "agents", None) if games else None
        if agents:
            result["ghostRange"] = getattr(agents[0], ATTR_RANGE, "")
    except BaseException as e:
        result["error"] = f"{type(e).__name__}: {e}"
    return result


def config_key(direction, penalty, fraction):
    return (str(direction), str(penalty), str(fraction))


def load_done(path):
    """Results already in the CSV (for resuming)."""
    done = {}
    if os.path.exists(path):
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                done[config_key(r["direction"], r["penalty"], r["fraction"]) + (r["layout"], r["seed"])] = r
    return done


def build_configs(studies):
    """Baseline plus one-at-a-time variations, without duplicates."""
    configs = []
    for name in studies:
        for value in STUDIES[name]:
            c = dict(BASELINE)
            c[name] = value
            t = (c["direction"], c["penalty"], c["fraction"])
            if t not in configs:
                configs.append(t)
    return configs


def build_grid():
    """Every combination of the values in STUDIES."""
    return [(d, p, f) for d in STUDIES["direction"] for p in STUDIES["penalty"]
            for f in STUDIES["fraction"]]


def config_scores(rows, seeds):
    """Per configuration: total marks per seed (only configurations complete on all layouts and seeds)."""
    by_cfg = {}
    for r in rows:
        if int(r["seed"]) not in seeds or r["layout"] not in LAYOUTS:
            continue
        cfg = config_key(r["direction"], r["penalty"], r["fraction"])
        mark = 0 if r["error"] else marks_for(r["layout"], int(r["wins"]))
        by_cfg.setdefault(cfg, {}).setdefault(int(r["seed"]), {})[r["layout"]] = (mark, r)
    scores = {}
    for cfg, per_seed in by_cfg.items():
        if len(per_seed) != len(seeds) or any(len(v) != len(LAYOUTS) for v in per_seed.values()):
            continue
        totals = [sum(m for m, _ in per_seed[sd].values()) for sd in sorted(per_seed)]
        layout_wins = {l: statistics.mean(0 if per_seed[sd][l][1]["error"] else int(per_seed[sd][l][1]["wins"])
                                          for sd in per_seed) for l in LAYOUTS}
        crash = any(per_seed[sd][l][1]["error"] for sd in per_seed for l in LAYOUTS)
        slow = any(float(per_seed[sd][l][1]["seconds"]) > LAYOUTS[l][2] for sd in per_seed for l in LAYOUTS)
        scores[cfg] = {"totals": totals, "mean": statistics.mean(totals),
                       "se": statistics.stdev(totals) / len(totals) ** 0.5 if len(totals) > 1 else 0.0,
                       "median": statistics.median(totals), "wins": layout_wins,
                       "crash": crash, "slow": slow}
    return scores


def summarise_ranking(path, seeds, top=20):
    """Rank every complete configuration by mean total marks."""
    rows = list(csv.DictReader(open(path, newline=""))) if os.path.exists(path) else []
    scores = config_scores(rows, set(seeds))
    if not scores:
        print("No configuration has finished all layouts and seeds yet.")
        return []
    ranked = sorted(scores.items(), key=lambda kv: kv[1]["mean"], reverse=True)
    base = config_key(BASELINE["direction"], BASELINE["penalty"], BASELINE["fraction"])
    print(f"\n=== RANKING of {len(ranked)} complete configurations "
          f"({len(seeds)} seeds, gamma={GAMMA}) ===")
    head = f"{'rank':>4} {'direction':>9} {'penalty':>7} {'fraction':>8}"
    for layout, (n, _, _) in LAYOUTS.items():
        head += f" | {layout + ' /' + str(n):>18}"
    head += f" | {'marks /90 mean ± se (median)':>30}"
    print(head)
    print("-" * len(head))
    for i, (cfg, sc) in enumerate(ranked, 1):
        if i > top and cfg != base:
            continue
        line = f"{i:>4} {cfg[0]:>9} {cfg[1]:>7} {cfg[2]:>8}"
        for layout in LAYOUTS:
            line += f" | {sc['wins'][layout]:>18.2f}"
        line += f" | {sc['mean']:>9.1f} ± {sc['se']:<4.1f} ({sc['median']:.1f})"
        flags = (["baseline"] if cfg == base else []) + (["CRASH"] if sc["crash"] else []) + \
                (["SLOW"] if sc["slow"] else [])
        print(line + (f"   <- {', '.join(flags)}" if flags else ""))
    best = ranked[0]
    print(f"\nBest: direction={best[0][0]}, penalty={best[0][1]}, fraction={best[0][2]} "
          f"(mean {best[1]['mean']:.1f} ± {best[1]['se']:.1f}). Configurations within ~2 × se of it are ties.")
    return ranked


def summarise(path, seeds, studies):
    rows = [r for r in csv.DictReader(open(path, newline=""))] if os.path.exists(path) else []
    seeds = {str(s) for s in seeds}
    rows = [r for r in rows if r["seed"] in seeds]

    def cell_stats(direction, penalty, fraction, layout):
        runs = [r for r in rows if config_key(direction, penalty, fraction) ==
                config_key(r["direction"], r["penalty"], r["fraction"]) and r["layout"] == layout]
        if not runs:
            return None
        runs.sort(key=lambda r: int(r["seed"]))          # align seeds across layouts
        wins = [0 if r["error"] else int(r["wins"]) for r in runs]
        marks = [0 if r["error"] else marks_for(layout, int(r["wins"])) for r in runs]
        ranges = sorted({r["ghostRange"] for r in runs if r["ghostRange"] != ""})
        return {"n": len(runs), "median": statistics.median(wins), "mean": statistics.mean(wins),
                "marks": marks, "crash": any(r["error"] for r in runs),
                "slow": any(float(r["seconds"]) > LAYOUTS[layout][2] for r in runs),
                "maxs": max(float(r["seconds"]) for r in runs), "range": "/".join(ranges)}

    for name in studies:
        print(f"\n=== {name.upper()} (others at baseline {BASELINE}, gamma={GAMMA}) ===")
        head = f"{name:>10}"
        for layout, (n, _, _) in LAYOUTS.items():
            head += f" | {layout + ' wins /' + str(n):^28}"
        head += f" | {'marks /90  mean ± se (median)':^30}"
        print(head)
        print("-" * len(head))
        best = None
        for value in STUDIES[name]:
            c = dict(BASELINE)
            c[name] = value
            line = f"{str(value):>10}"
            totals, complete, flags = None, True, []
            for layout in LAYOUTS:
                s = cell_stats(c["direction"], c["penalty"], c["fraction"], layout)
                if s is None:
                    line += f" | {'(not run yet)':^28}"
                    complete = False
                    continue
                rng = f" r={s['range']}" if s["range"] else ""
                line += f" | {s['mean']:>6.2f} ({s['median']:>4}) {s['maxs']:>5.0f}s{rng:<7}"
                if totals is None:
                    totals = [0.0] * len(s["marks"])
                if len(s["marks"]) == len(totals):
                    totals = [a + b for a, b in zip(totals, s["marks"])]
                else:
                    complete = False
                if s["n"] < len(seeds):
                    flags.append(f"{layout} {s['n']}/{len(seeds)} seeds")
                if s["crash"]:
                    flags.append(f"CRASH {layout}")
                if s["slow"]:
                    flags.append(f"SLOW {layout}")
            if totals and complete:
                mean = statistics.mean(totals)
                se = statistics.stdev(totals) / len(totals) ** 0.5 if len(totals) > 1 else 0.0
                line += f" | {mean:>6.1f} ± {se:<4.1f} ({statistics.median(totals):.1f})"
                if best is None or mean > best[1]:
                    best = (value, mean, se)
            else:
                line += f" | {'incomplete':^30}"
            if value == BASELINE[name]:
                flags.insert(0, "baseline")
            print(line + (f"   <- {', '.join(flags)}" if flags else ""))
        if best:
            print(f"Best {name}: {best[0]}  (mean {best[1]:.1f} ± {best[2]:.1f} marks). "
                  f"Differences smaller than ~2 × se are within noise.")
    print("\nwins: mean (median) per seed; time = slowest run; r = ghostRange used on that layout.")
    print("Times are from this machine with parallel runs; Gradescope's single core is slower.")


def main():
    p = argparse.ArgumentParser(description="One-at-a-time parameter study for the MDP agent.")
    p.add_argument("--study", nargs="+", default=list(STUDIES), choices=list(STUDIES))
    p.add_argument("--nseeds", type=int, default=30, help="use seeds 1..N (same for every config)")
    p.add_argument("--layouts", nargs="+", default=list(LAYOUTS), choices=list(LAYOUTS))
    p.add_argument("--agent", default="MikeyAgent")
    p.add_argument("--module", default="MPFAgents", help="file defining the agent, without .py")
    p.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    p.add_argument("--out", default="param_results.csv")
    p.add_argument("--summary-only", action="store_true")
    p.add_argument("--grid", action="store_true", help="test every combination of the values")
    p.add_argument("--refine", type=int, metavar="N",
                   help="re-test the N best complete combinations already in the CSV")
    p.add_argument("--refine-from-seeds", type=int, default=None, metavar="K",
                   help="rank combinations for --refine using seeds 1..K (default: all seeds found)")
    p.add_argument("--penalties", type=int, nargs="+", help="override the penalty values")
    p.add_argument("--fractions", type=float, nargs="+", help="override the fraction values")
    p.add_argument("--directions", nargs="+", choices=["on", "off"], help="override direction values")
    p.add_argument("--top", type=int, default=20, help="rows shown in the ranking")
    a = p.parse_args()

    if a.penalties:
        STUDIES["penalty"] = a.penalties
    if a.fractions:
        STUDIES["fraction"] = a.fractions
    if a.directions:
        STUDIES["direction"] = [d == "on" for d in a.directions]

    for layout in list(LAYOUTS):
        if layout not in a.layouts:
            del LAYOUTS[layout]
    seeds = list(range(1, a.nseeds + 1))

    if a.summary_only:
        if a.grid or a.refine:
            summarise_ranking(a.out, seeds, a.top)
        else:
            summarise(a.out, seeds, a.study)
        return

    pacman_dir = os.path.abspath(os.getcwd())
    if not os.path.exists(os.path.join(pacman_dir, "pacman.py")):
        sys.exit("Run this from the pacman-cw folder (pacman.py not found here).")

    done = load_done(a.out)
    if a.refine:
        rows = list(csv.DictReader(open(a.out, newline=""))) if os.path.exists(a.out) else []
        if a.refine_from_seeds:
            rank_seeds = set(range(1, a.refine_from_seeds + 1))
        else:
            rank_seeds = {int(r["seed"]) for r in rows}
            # use the largest set of seeds 1..K that some configuration has completed
            k = max(rank_seeds) if rank_seeds else 0
            while k > 0 and not config_scores(rows, set(range(1, k + 1))):
                k -= 1
            rank_seeds = set(range(1, k + 1))
        scores = config_scores(rows, rank_seeds)
        if not scores:
            sys.exit("Nothing to refine: run --grid first.")
        ranked = sorted(scores.items(), key=lambda kv: kv[1]["mean"], reverse=True)[:a.refine]
        configs = [(c[0] == "True", int(c[1]), float(c[2])) for c, _ in ranked]
        print(f"Refining the best {len(configs)} configurations (ranked on seeds 1..{len(rank_seeds)}):")
        for c in configs:
            print(f"   direction={c[0]}, penalty={c[1]}, fraction={c[2]}")
    elif a.grid:
        configs = build_grid()
    else:
        configs = build_configs(a.study)
    jobs = []
    for (direction, penalty, fraction) in configs:
        for layout in LAYOUTS:
            for s in seeds:
                if config_key(direction, penalty, fraction) + (layout, str(s)) not in done:
                    jobs.append((pacman_dir, a.module, a.agent, direction, penalty, fraction, layout, s))

    print(f"{len(configs)} configurations x {len(LAYOUTS)} layouts x {len(seeds)} seeds; "
          f"{len(jobs)} runs to do ({len(done)} already in {a.out}), {a.jobs} parallel process(es).")

    new_file = not os.path.exists(a.out)
    start = time.time()
    with open(a.out, "a", newline="") as f, Pool(a.jobs) as pool:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        try:
            for i, r in enumerate(pool.imap_unordered(run_one, jobs), 1):
                writer.writerow(r)
                f.flush()
                elapsed = time.time() - start
                eta = elapsed / i * (len(jobs) - i)
                status = r["error"] or f"{r['wins']}/{r['games']} wins, {r['seconds']}s"
                print(f"[{i}/{len(jobs)}  eta {eta / 3600:.1f}h] dir={r['direction']!s:<5} "
                      f"pen={r['penalty']:<5} frac={r['fraction']:<5} {r['layout']:<14} "
                      f"seed={r['seed']:<3} {status}")
        except KeyboardInterrupt:
            print("\nStopped. Finished runs are saved; run the same command again to continue.")
            pool.terminate()

    if a.grid or a.refine:
        summarise_ranking(a.out, seeds, a.top)
    else:
        summarise(a.out, seeds, a.study)


if __name__ == "__main__":
    main()