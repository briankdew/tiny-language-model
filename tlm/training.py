"""Stage 4: The training loop.

Each step:
  1. Pick a batch of worked solutions (main problems + the extra addition lesson).
  2. Cut a random 64-character piece out of each. Because the model is short-sighted,
     a piece is enough to practise every rule; this makes training much faster.
  3. At each character, the model guesses the next one. Loss = how wrong it was.
     Only the work and the end marker are scored, never the question itself.
  4. Backpropagation works out how to nudge every number; the optimizer nudges them.
"""
import random
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import tokenizer as tok
from .data import worked_solution
from .model import CONTEXT

STEPS = 3000
BATCH = 128
PIECE = 64
LEARNING_RATE = 3e-3
WEIGHT_DECAY = 0.5
LOG_EVERY = 100
TRAIN_SEED = 0


def encode_examples(problems):
    """Each problem -> (input ids, target ids). Targets are -100 (ignored) on the question."""
    out = []
    for prompt, _ in problems:
        ids = tok.encode(tok.training_text(prompt, worked_solution(prompt)))
        x, y = ids[:-1], ids[1:]
        y = [t if i >= len(prompt) - 1 else -100 for i, t in enumerate(y)]
        out.append((torch.tensor(x), torch.tensor(y)))
    return out


def pad_batch(pairs, length):
    xs, ys = [], []
    for x, y in pairs:
        n = length - len(x)
        xs.append(torch.cat([x, torch.full((n,), tok.PAD_ID)]))
        ys.append(torch.cat([y, torch.full((n,), -100)]))
    return torch.stack(xs), torch.stack(ys)


def random_piece(x, y, rng):
    if len(x) <= PIECE or rng.random() < 0.2:
        return x[:PIECE], y[:PIECE]
    start = rng.randint(1, len(x) - PIECE)
    y = y[start:start + PIECE].clone()
    y[:CONTEXT] = -100            # these characters can't see their full context in a piece
    return x[start:start + PIECE], y


def loss_on(model, x, y):
    logits = model(x)
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1), ignore_index=-100)


def train(model, train_problems, hidden_problems, steps=None, log=print, seed=TRAIN_SEED):
    """Train in place; returns history. Hidden-problem loss is only watched, never trained on."""
    steps = steps or STEPS
    torch.manual_seed(seed)
    rng = random.Random(seed)
    examples = encode_examples(train_problems)
    hidden = encode_examples(hidden_problems)
    x_hid, y_hid = pad_batch(hidden, max(len(x) for x, _ in hidden))
    opt = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LEARNING_RATE, total_steps=steps, pct_start=0.1)
    history, start = [], time.time()
    model.train()
    for step in range(1, steps + 1):
        pieces = [random_piece(*examples[rng.randrange(len(examples))], rng) for _ in range(BATCH)]
        x, y = pad_batch(pieces, PIECE)
        loss = loss_on(model, x, y)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % LOG_EVERY == 0 or step == 1:
            model.eval()
            with torch.no_grad():
                hid = loss_on(model, x_hid, y_hid).item()
            model.train()
            rec = dict(step=step, train_loss=loss.item(), held_out_loss=hid, seconds=time.time() - start)
            history.append(rec)
            log(rec)
    model.eval()
    return history
