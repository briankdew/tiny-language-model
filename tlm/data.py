"""The dataset: all 200 single-digit problems, and the train / held-out split.

Every problem is a short line of text, e.g. "3+4=7" or "6*7=42".
A fixed random seed picks which problems are hidden from training, so the
split is identical on every run.
"""
import random

DIGITS = range(1, 10)
OPERATIONS = {"+": lambda a, b: a + b, "*": lambda a, b: a * b}
HELD_OUT_PER_OPERATION = 10
SPLIT_SEED = 1234


def all_problems():
    """Return all 200 problems as (prompt, answer) pairs, e.g. ("6*7=", "42")."""
    problems = []
    for op, fn in OPERATIONS.items():
        for a in DIGITS:
            for b in DIGITS:
                problems.append((f"{a}{op}{b}=", str(fn(a, b))))
    return problems


def split_problems(problems=None, held_out_per_op=HELD_OUT_PER_OPERATION, seed=SPLIT_SEED):
    """Split into (train, held_out). Hides `held_out_per_op` problems of each operation."""
    if problems is None:
        problems = all_problems()
    rng = random.Random(seed)
    train, held_out = [], []
    for op in OPERATIONS:
        group = [p for p in problems if p[0][1] == op]
        hidden = set(rng.sample(range(len(group)), held_out_per_op))
        for i, p in enumerate(group):
            (held_out if i in hidden else train).append(p)
    return train, held_out
