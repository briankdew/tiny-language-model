"""Ask the trained model arithmetic questions.

Usage:
  .venv/bin/python ask.py 3+1=        (one question)
  .venv/bin/python ask.py             (keeps asking until you press Enter on an empty line)

Needs outputs/model.pt, which run.py creates.
"""
import os
import sys

import torch

from tlm import tokenizer as tok
from tlm.data import split_problems
from tlm.generate import generate
from tlm.model import TinyTransformer

MODEL_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs", "model.pt")

def load():
    if not os.path.exists(MODEL_FILE):
        sys.exit("No trained model yet. Run:  .venv/bin/python run.py")
    model = TinyTransformer()
    model.load_state_dict(torch.load(MODEL_FILE))
    return model.eval()

def answer(model, text, hidden):
    q = text.replace(" ", "").rstrip("=")
    if len(q) != 3 or q[0] not in "123456789" or q[1] not in "+*" or q[2] not in "123456789":
        return f'  "{text}": please type one digit 1-9, then + or *, then one digit 1-9 (e.g. 3+1=)'
    prompt = q + "="
    got, steps = generate(model, prompt, return_steps=True)
    a, b = int(q[0]), int(q[2])
    true = a + b if q[1] == "+" else a * b
    verdict = "correct" if got == str(true) else f"wrong, the real answer is {true}"
    seen = "a HIDDEN problem (never seen in training)" if prompt in hidden else "a problem it trained on"
    sure = " then ".join(f"{'end' if c == tok.END else c} ({p:.0%})" for c, p, _, _ in steps)
    return f"  {prompt}{got or '(nothing)'}   <- {verdict}; {seen}\n     it wrote: {sure}"

def main():
    model = load()
    hidden = {p for p, _ in split_problems()[1]}
    if len(sys.argv) > 1:
        for q in sys.argv[1:]:
            print(answer(model, q, hidden))
        return
    print("Type a problem like 3+1= and press Enter. Press Enter on an empty line to quit.")
    while True:
        try:
            q = input("> ").strip()
        except EOFError:
            break
        if not q:
            break
        print(answer(model, q, hidden))

if __name__ == "__main__":
    main()
