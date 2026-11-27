"""Stage 5: Generation - writing the work one character at a time.

The model is shown the question, guesses the next character, adds its top guess,
and repeats until it writes the end marker. Because it is short-sighted, we only
ever need to show it the last CONTEXT characters, which keeps this fast even for
9*9 (about 490 characters of work).
"""
import torch
import torch.nn.functional as F

from . import tokenizer as tok
from .data import answer_from_work
from .model import CONTEXT

MAX_WORK = 600


@torch.no_grad()
def generate(model, prompt):
    """Return (answer, work, lowest confidence of any character it wrote)."""
    model.eval()
    ids = tok.encode(prompt)
    lowest = 1.0
    for _ in range(MAX_WORK):
        probs = F.softmax(model(torch.tensor([ids[-CONTEXT:]]))[0, -1], dim=-1)
        conf, nxt = probs.max(dim=-1)
        lowest = min(lowest, conf.item())
        if nxt.item() == tok.END_ID:
            break
        ids.append(nxt.item())
    work = tok.decode(ids[len(prompt):])
    return answer_from_work(work), work, lowest


def evaluate(model, problems):
    results = []
    for prompt, answer in problems:
        got, work, lowest = generate(model, prompt)
        results.append(dict(prompt=prompt, answer=answer, got=got, ok=(got == answer),
                            work=work, lowest_confidence=lowest))
    return results
