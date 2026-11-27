"""Stage 5: Text generation (next-token prediction, one symbol at a time).

Give the model a prompt such as "6*7=". It scores every possible next symbol,
we take its top choice, add it to the text, and ask again. Stop when it writes
the end marker (or runs out of room). This is exactly how chatbots write,
just with a much bigger vocabulary and model.
"""
import torch
import torch.nn.functional as F

from . import tokenizer as tok


@torch.no_grad()
def generate(model, prompt, return_steps=False):
    """Return the model's answer text (without end marker).

    With return_steps=True also returns a list of (chosen_symbol, confidence, runner_up, runner_up_conf).
    """
    model.eval()
    ids = tok.encode(prompt)
    steps = []
    while len(ids) < tok.MAX_LEN:
        probs = F.softmax(model(torch.tensor([ids]))[0, -1], dim=-1)
        top = probs.topk(2)
        nxt = top.indices[0].item()
        steps.append((tok.ID_TO_CHAR[nxt], top.values[0].item(),
                      tok.ID_TO_CHAR[top.indices[1].item()], top.values[1].item()))
        if nxt == tok.END_ID:
            break
        ids.append(nxt)
    answer = tok.decode(ids[len(prompt):])
    return (answer, steps) if return_steps else answer


def evaluate(model, problems):
    """Return a list of dicts: prompt, correct answer, model answer, ok."""
    results = []
    for prompt, answer in problems:
        got = generate(model, prompt)
        results.append(dict(prompt=prompt, answer=answer, got=got, ok=(got == answer)))
    return results
