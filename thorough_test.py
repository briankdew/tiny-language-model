"""Extra honesty check: is the result just one lucky choice of hidden problems?

Repeats the whole version 3 recipe (three models + vote) on several OTHER random sets of
20 hidden problems, and reports how each single model and the vote did on each set.
Takes roughly 15-20 minutes per hidden set.

Usage:  .venv/bin/python thorough_test.py            (3 extra hidden sets)
        .venv/bin/python thorough_test.py 5          (5 extra hidden sets)
Results are saved to outputs/thorough_test.txt.
"""
import os
import sys
import time

import torch

from tlm import training
from tlm.data import practice_problems, split_problems
from tlm.generate import evaluate
from tlm.model import TinyTransformer
from tlm.vote import combine

SEEDS = [0, 1, 2]
SPLIT_SEEDS = [101, 202, 303, 404, 505, 606, 707, 808, 909]
OUT = "outputs"
torch.set_num_threads(os.cpu_count() or 1)


def main():
    n_sets = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    os.makedirs(OUT, exist_ok=True)
    lines, t0 = [], time.time()

    def say(s=""):
        print(s, flush=True)
        lines.append(s)

    say(f"THOROUGH TEST: version 3 on {n_sets} other random sets of 20 hidden problems")
    totals = {"single": [0, 0], "vote": [0, 0]}
    for k, split_seed in enumerate(SPLIT_SEEDS[:n_sets], 1):
        train_set, hidden = split_problems(seed=split_seed)
        say()
        say(f"Hidden set {k}: " + ", ".join(p[:-1] for p, _ in hidden))
        per_hidden = []
        for n, seed in enumerate(SEEDS, 1):
            torch.manual_seed(seed)
            model = TinyTransformer()
            training.train(model, train_set + practice_problems(), hidden, log=lambda r: None, seed=seed)
            res = evaluate(model, hidden)
            per_hidden.append(res)
            got = sum(r["ok"] for r in res)
            totals["single"][0] += got
            totals["single"][1] += len(res)
            misses = ", ".join(f"{r['prompt']}{r['got']}" for r in res if not r["ok"]) or "none"
            say(f"  model {n}: {got}/{len(res)}   misses: {misses}   ({(time.time() - t0) / 60:.0f} min so far)")
        voted = combine(per_hidden)
        got = sum(r["ok"] for r in voted)
        totals["vote"][0] += got
        totals["vote"][1] += len(voted)
        misses = ", ".join(f"{r['prompt']}{r['got']}" for r in voted if not r["ok"]) or "none"
        say(f"  VOTE:    {got}/{len(voted)}   misses: {misses}")
    say()
    s, v = totals["single"], totals["vote"]
    say(f"OVERALL  single models: {s[0]}/{s[1]} ({s[0] / s[1]:.1%})   vote: {v[0]}/{v[1]} ({v[0] / v[1]:.1%})")
    say(f"Total time: {(time.time() - t0) / 60:.0f} minutes.")
    with open(f"{OUT}/thorough_test.txt", "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
