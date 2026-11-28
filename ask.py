"""Ask the trained models arithmetic questions: each works it out, then they vote.

Usage:
  .venv/bin/python ask.py 3+1=        (one question)
  .venv/bin/python ask.py             (keeps asking until you press Enter on an empty line)

Needs outputs/model_1.pt ... model_3.pt, which run.py creates.
"""
import glob
import os
import sys

import torch

from tlm.data import describe_work, split_problems, worked_solution
from tlm.vote import vote
from tlm.model import TinyTransformer

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")


def load():
    files = sorted(glob.glob(os.path.join(OUT, "model_*.pt")))
    if not files:
        sys.exit("No trained models yet. Run:  .venv/bin/python run.py")
    models = []
    for f in files:
        m = TinyTransformer()
        m.load_state_dict(torch.load(f))
        models.append(m.eval())
    return models


def answer(models, text, hidden):
    q = text.replace(" ", "").rstrip("=")
    if len(q) != 3 or q[0] not in "123456789" or q[1] not in "+*" or q[2] not in "123456789":
        return f'  "{text}": please type one digit 1-9, then + or *, then one digit 1-9 (e.g. 3+1=)'
    prompt = q + "="
    v = vote(models, prompt)
    got = v["answer"]
    a, b = int(q[0]), int(q[2])
    true = a + b if q[1] == "+" else a * b
    verdict = "correct" if got == str(true) else f"wrong, the real answer is {true}"
    seen = "a HIDDEN problem (never seen in training)" if prompt in hidden else "a problem they trained on"
    lines = [f"  {prompt}{got}   <- vote: {v['how']}; {verdict}; {seen}"]
    for n, (ans, work, lowest) in enumerate(v["each"], 1):
        slip = "" if work == worked_solution(prompt) else "  (slipped somewhere in its work)"
        lines.append(f"     model {n}: {ans:>2}  ({lowest:.0%} sure at its least-sure character){slip}")
    lines.append(f"     model 1's work: {describe_work(prompt, v['each'][0][1])}")
    return "\n".join(lines)


def main():
    models = load()
    hidden = {p for p, _ in split_problems()[1]}
    if len(sys.argv) > 1:
        for q in sys.argv[1:]:
            print(answer(models, q, hidden))
        return
    print("Type a problem like 3+1= and press Enter. Press Enter on an empty line to quit.")
    while True:
        try:
            q = input("> ").strip()
        except EOFError:
            break
        if not q:
            break
        print(answer(models, q, hidden))


if __name__ == "__main__":
    main()
