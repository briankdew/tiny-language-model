"""The lessons: problems, their worked solutions, and the train / hidden split.

Version 2 teaches the model to SHOW ITS WORK by counting, the way a child learns:
  * Addition is counting on:  3+4  ->  4, 5, 6, 7
  * Multiplication is counting in groups:  3*4  ->  three groups of four: 1-4, 5-8, 9-12

Every line of work is a 5-character "state":  g b c vv
  g  = groups left, including the current one (always 1 for addition)
  b  = size of each group (the second number in the question)
  c  = counts left in the current group
  vv = the running total, always written with two digits
The first state just copies the question. Every later state follows from the one before
by the same simple rule, and the answer is the running total in the last state.

    3*4=34400,34301,34202,34103,34004,24305,24206,24107,24008,14309,14210,14111,14012
    8+5=15508,15409,15310,15211,15112,15013
"""
import random

DIGITS = range(1, 10)
OPERATIONS = {"+": lambda a, b: a + b, "*": lambda a, b: a * b}
HELD_OUT_PER_OPERATION = 10
SPLIT_SEED = 1234
# Extra lesson: add one digit to a bigger number (10+1 ... 80+9). Lets the model practise
# counting past numbers like 72 without ever seeing a hidden problem.
PRACTICE_RANGE = range(10, 81)


def all_problems():
    """All 162 main problems as (prompt, answer) pairs, e.g. ("6*7=", "42")."""
    return [(f"{a}{op}{b}=", str(fn(a, b))) for op, fn in OPERATIONS.items()
            for a in DIGITS for b in DIGITS]


def split_problems(problems=None, held_out_per_op=HELD_OUT_PER_OPERATION, seed=SPLIT_SEED):
    """Split into (train, hidden). Hides `held_out_per_op` problems of each operation."""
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


def practice_problems():
    """The extra addition lesson: 10+1 ... 80+9 (639 problems)."""
    return [(f"{x}+{d}=", str(x + d)) for x in PRACTICE_RANGE for d in DIGITS]


def parse(prompt):
    q = prompt.rstrip("=")
    op = "+" if "+" in q else "*"
    a, b = (int(n) for n in q.split(op))
    return a, op, b


def worked_solution(prompt):
    """The model's target text after the '=': comma-separated counting states."""
    a, op, b = parse(prompt)
    g, c, v = (1, b, a) if op == "+" else (a, b, 0)
    states = [f"{g}{b}{c}{v:02d}"]
    while not (g == 1 and c == 0):
        if c == 0:                 # finished a group: start the next one
            g, c = g - 1, b
        c, v = c - 1, v + 1        # count one more
        states.append(f"{g}{b}{c}{v:02d}")
    return ",".join(states)


def answer_from_work(work):
    """The answer is the running total in the last complete state."""
    last = work.split(",")[-1]
    return str(int(last[3:5])) if len(last) == 5 and last.isdigit() else "?"


def describe_work(prompt, work):
    """Turn the states into readable text, e.g. 'group 1: 1 2 3 4 | group 2: 5 6 7 8'."""
    a, op, b = parse(prompt)
    states = [s for s in work.split(",") if len(s) == 5 and s.isdigit()]
    if not states:
        return "(no readable work)"
    counts = [int(s[3:5]) for s in states[1:]]
    if op == "+":
        return f"start at {int(states[0][3:5])}, count on {b}: " + " ".join(map(str, counts))
    groups, cur, cur_g = [], [], None
    for s in states[1:]:
        g = s[0]
        if g != cur_g and cur:
            groups.append(cur); cur = []
        cur_g = g
        cur.append(s[3:5].lstrip("0") or "0")
    if cur:
        groups.append(cur)
    if sum(len(gr) for gr in groups) <= 20:
        return " | ".join(f"group {i}: {' '.join(gr)}" for i, gr in enumerate(groups, 1))
    ends = ", ".join(gr[-1] for gr in groups)
    return f"counted {len(groups)} groups one by one; the groups ended at {ends}"
