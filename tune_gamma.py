

"""
tune_gamma.py - find the best single discount factor (gamma) for the 6CCSARDM coursework.

Runs your agent on smallGrid, mediumClassic and mediumMaze for several gammas and
several seeds, then ranks the gammas by the coursework marks they would earn.
Gamma must be the same on every layout (module rule), so one gamma is chosen overall.

Your agent file is NOT modified: the script imports it and overrides `self.gamma`
after your __init__ runs.

Usage (run from the pacman-cw folder, with the pacman conda env active):
    python tune_gamma.py
    python tune_gamma.py --gammas 0.8 0.9 0.95 0.99 --seeds 1 2 3 4 5 --jobs 4
    python tune_gamma.py --agent MikAgent --module MPFAgents

Output: a summary table in the terminal and every run in gamma_results.csv.
Not part of the submission: keep this file out of your zip.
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

# Coursework settings (from cw-2026.pdf and the marksheet)
LAYOUTS = {
    # layout: (number of games, extra pacman.py args, time limit in seconds)
    "smallGrid": (25, [], 5 * 60),
    "mediumClassic": (25, [], 25 * 60),
    "mediumMaze": (1, ["--maxMoves", "300"], 2 * 60),
}


def marks_for(layout, wins):
    """Functionality marks for one run, using the marksheet formulas."""
    if layout == "smallGrid":
        return min(35, 5 + 30 * wins / 20)
    if layout == "mediumClassic":
        return min(35, 5 + 30 * wins / 10)
    return 20 if wins >= 1 else 0          # mediumMaze: all or nothing


def run_one(job):
    """Run one pacman.py evaluation (one gamma, layout, seed) in this process."""
    pacman_dir, module_name, agent_name, attr, gamma, layout, seed = job
    n_games, extra, limit = LAYOUTS[layout]

    os.chdir(pacman_dir)
    if pacman_dir not in sys.path:
        sys.path.insert(0, pacman_dir)

    result = {"gamma": gamma, "layout": layout, "seed": seed, "games": n_games,
              "wins": 0, "seconds": 0.0, "limit": limit, "error": ""}
    try:
        # Patch the agent class so every new instance uses this gamma
        module = importlib.import_module(module_name)
        cls = getattr(module, agent_name)
        original_init = cls.__init__

        def patched_init(self, *args, **kwargs):
            original_init(self, *args, **kwargs)
            setattr(self, attr, gamma)

        cls.__init__ = patched_init

        import pacman
        argv = ["-q", "-n", str(n_games), "-p", agent_name, "-l", layout,
                "--seed", str(seed)] + extra

        start = time.time()
        with contextlib.redirect_stdout(io.StringIO()):   # hide the agent's prints
            args = pacman.readCommand(argv)
            games = pacman.runGames(**args)
        result["seconds"] = round(time.time() - start, 1)
        result["wins"] = sum(1 for g in games if g.state.isWin())
    except BaseException as e:                              # a crash scores 0 on that layout
        result["error"] = f"{type(e).__name__}: {e}"
    return result


def summarise(results, gammas, seeds):
    """Print per-gamma medians/means and return gammas ranked by median total marks."""
    rows = []
    for g in gammas:
        row = {"gamma": g}
        total_median = total_mean = 0.0
        for layout, (n_games, _, limit) in LAYOUTS.items():
            runs = [r for r in results if r["gamma"] == g and r["layout"] == layout]
            wins = [r["wins"] if not r["error"] else 0 for r in runs]
            marks = [0 if r["error"] else marks_for(layout, r["wins"]) for r in runs]
            row[layout] = {
                "median_wins": statistics.median(wins),
                "mean_wins": statistics.mean(wins),
                "median_marks": statistics.median(marks),
                "mean_marks": statistics.mean(marks),
                "max_seconds": max(r["seconds"] for r in runs),
                "too_slow": any(r["seconds"] > limit for r in runs),
                "crashed": any(r["error"] for r in runs),
            }
            total_median += row[layout]["median_marks"]
            total_mean += row[layout]["mean_marks"]
        row["total_median"] = total_median
        row["total_mean"] = total_mean
        rows.append(row)

    print(f"\nSeeds: {seeds}  |  wins per run (median / mean)  |  marks are functionality marks\n")
    head = f"{'gamma':>6}"
    for layout, (n_games, _, _) in LAYOUTS.items():
        head += f" | {layout + ' (/' + str(n_games) + ')':^22}"
    head += f" | {'marks median / mean':^20}"
    print(head)
    print("-" * len(head))
    for row in rows:
        line = f"{row['gamma']:>6}"
        flags = []
        for layout in LAYOUTS:
            c = row[layout]
            line += f" | {c['median_wins']:>6} / {c['mean_wins']:<5.2f} {c['max_seconds']:>5.0f}s"
            if c["crashed"]:
                flags.append(f"CRASH {layout}")
            if c["too_slow"]:
                flags.append(f"SLOW {layout}")
        line += f" | {row['total_median']:>8.1f} / {row['total_mean']:<8.1f}"
        print(line + (f"  <- {', '.join(flags)}" if flags else ""))
    print("(time = slowest run of 25 games, or of the 1 maze game)")

    ranked = sorted(rows, key=lambda r: (r["total_median"], r["total_mean"]), reverse=True)
    best = ranked[0]
    max_marks = sum(35 if l != "mediumMaze" else 20 for l in LAYOUTS)
    print(f"\nBest single gamma: {best['gamma']}  "
          f"(median {best['total_median']:.1f}/{max_marks}, mean {best['total_mean']:.1f}/{max_marks} functionality marks)")
    print("Times are from this machine; Gradescope uses one slower core, so keep a wide margin "
          "under the limits (smallGrid 5 min, mediumClassic 25 min, maze 2 min).")
    return ranked


def main():
    p = argparse.ArgumentParser(description="Sweep gamma over the three coursework layouts.")
    p.add_argument("--gammas", type=float, nargs="+", default=[0.7, 0.8, 0.85, 0.9, 0.95, 0.99])
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 42, 123])
    p.add_argument("--layouts", nargs="+", default=list(LAYOUTS), choices=list(LAYOUTS))
    p.add_argument("--agent", default="MikeyAgent", help="agent class name (as in -p)")
    p.add_argument("--module", default="MPFAgents", help="file defining the agent, without .py")
    p.add_argument("--attr", default="gamma", help="attribute to override (default: gamma)")
    p.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1),
                   help="parallel processes (1 = sequential, closest to Gradescope timing)")
    p.add_argument("--out", default="gamma_results.csv")
    a = p.parse_args()

    for layout in list(LAYOUTS):
        if layout not in a.layouts:
            del LAYOUTS[layout]

    pacman_dir = os.path.abspath(os.getcwd())
    if not os.path.exists(os.path.join(pacman_dir, "pacman.py")):
        sys.exit("Run this from the pacman-cw folder (pacman.py not found here).")

    jobs = [(pacman_dir, a.module, a.agent, a.attr, g, layout, s)
            for g in a.gammas for layout in LAYOUTS for s in a.seeds]
    print(f"Running {len(jobs)} evaluations on {a.jobs} process(es)...")

    results = []
    start = time.time()
    with Pool(a.jobs) as pool:
        for i, r in enumerate(pool.imap_unordered(run_one, jobs), 1):
            results.append(r)
            status = r["error"] or f"{r['wins']}/{r['games']} wins in {r['seconds']}s"
            print(f"[{i:>3}/{len(jobs)}] gamma={r['gamma']:<5} {r['layout']:<14} seed={r['seed']:<4} {status}")
    print(f"Total time: {time.time() - start:.0f}s")

    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader()
        w.writerows(sorted(results, key=lambda r: (r["gamma"], r["layout"], r["seed"])))
    print(f"All runs saved to {a.out}")

    summarise(results, a.gammas, a.seeds)


if __name__ == "__main__":
    main()