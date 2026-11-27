"""Stage 4: The training loop.

Each step:
  1. Show the model the training problems, e.g. "6*7=42$".
  2. At every position it guesses the next symbol (next-token prediction).
  3. Measure how wrong the guesses are ("loss"). Only the answer symbols
     (the digits after "=" and the end marker) count: the digits of the
     question itself are random, so there's nothing to learn from guessing them.
  4. Work out which direction to nudge each of the 7,199 numbers to reduce
     the loss (backpropagation), and nudge them a little (the optimizer).
Repeat a few thousand times.
"""
import time

import torch
import torch.nn.functional as F

from . import tokenizer as tok

STEPS = 10000
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1.0   # strong pull toward small numbers: discourages pure memorization
LOG_EVERY = 100     # record numbers this often
PRINT_EVERY = 500   # print a line this often
TRAIN_SEED = 0


def make_batch(problems):
    """Return (inputs, targets) tensors. Targets are -100 (ignored) except on answer symbols."""
    inputs, targets = [], []
    for prompt, answer in problems:
        ids = tok.encode_padded(tok.training_text(prompt, answer))
        x, y = ids[:-1], ids[1:]
        answer_start = len(prompt) - 1          # target index of first answer symbol
        answer_end = answer_start + len(answer) + 1  # include end marker
        y = [t if answer_start <= i < answer_end else -100 for i, t in enumerate(y)]
        inputs.append(x)
        targets.append(y)
    return torch.tensor(inputs), torch.tensor(targets)


def loss_on(model, inputs, targets):
    logits = model(inputs)
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), ignore_index=-100)


def answer_accuracy(model, inputs, targets):
    """Fraction of problems where every answer symbol is the model's top guess."""
    with torch.no_grad():
        pred = model(inputs).argmax(-1)
    ok = (pred == targets) | (targets == -100)
    return ok.all(dim=1).float().mean().item()


def train(model, train_problems, held_out_problems, steps=STEPS, log=print):
    """Train in place. Returns a history list of dicts (step, losses, accuracy).

    The held-out loss is only *watched*, never used to update the model.
    """
    torch.manual_seed(TRAIN_SEED)
    x_tr, y_tr = make_batch(train_problems)
    x_ho, y_ho = make_batch(held_out_problems)
    opt = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    # Learning rate starts at LEARNING_RATE and glides smoothly down to zero by the end.
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    history = []
    start = time.time()
    for step in range(steps + 1):
        model.train()
        loss = loss_on(model, x_tr, y_tr)
        if step % LOG_EVERY == 0:
            model.eval()
            with torch.no_grad():
                ho_loss = loss_on(model, x_ho, y_ho).item()
            rec = dict(step=step, train_loss=loss.item(), held_out_loss=ho_loss,
                       train_acc=answer_accuracy(model, x_tr, y_tr),
                       held_out_acc=answer_accuracy(model, x_ho, y_ho),
                       seconds=time.time() - start)
            history.append(rec)
            if step % PRINT_EVERY == 0:
                log(f"  step {step:5d}   training loss {rec['train_loss']:.3f}   "
                    f"hidden-problem loss {ho_loss:.3f}   ({rec['seconds']:.0f}s)")
        if step == steps:
            break
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    model.eval()
    return history
