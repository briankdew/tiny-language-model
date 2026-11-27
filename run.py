"""Run the whole Tiny Language Model project and print a plain-English report.

Usage:  .venv/bin/python run.py
The report is also saved to outputs/report.txt.
"""
import json
import os
import sys
import time

import torch
import torch.nn.functional as F

from tlm import tokenizer as tok
from tlm import training
from tlm.data import all_problems, split_problems
from tlm.embeddings import EMBED_DIM
from tlm.generate import evaluate, generate
from tlm.model import TinyTransformer, count_parameters
from tlm.pictures import save_attention_picture, save_embedding_picture, save_loss_picture

OUT = "outputs"
os.makedirs(OUT, exist_ok=True)
_report = []


def say(line=""):
    print(line, flush=True)
    _report.append(line)


def heading(title):
    say()
    say("=" * 70)
    say(title)
    say("=" * 70)


def pct(results):
    return sum(r["ok"] for r in results) / len(results) if results else 0.0


def by_op(results, op):
    return [r for r in results if r["prompt"][1] == op]


def main():
    t0 = time.time()
    say("TINY LANGUAGE MODEL: FULL RUN AND REPORT")
    say("A miniature transformer that learns single-digit addition and multiplication.")

    # ---------------- Stage 1 ----------------
    heading("STAGE 1: TOKENIZATION (turning text into numbers)")
    problems = all_problems()
    train_set, held_out = split_problems(problems)
    ex = tok.training_text("6*7=", "42")
    say("What it did: split each problem into single characters and gave each one an id.")
    say(f"  Vocabulary: {tok.VOCAB_SIZE} symbols = digits 0-9, + * =, an end marker, a blank filler.")
    say(f'  Example: "{ex}" -> {tok.encode(ex)}   (the $ is the end marker)')
    say(f"  Problems: {len(problems)} in total ({len(problems)//2} addition, {len(problems)//2} multiplication).")
    say(f"  {len(train_set)} are used for training. {len(held_out)} are hidden and never shown during training:")
    for op, name in [("+", "addition"), ("*", "multiplication")]:
        say(f"    hidden {name}: " + ", ".join(p[:-1] for p, _ in held_out if p[1] == op))
    say("What it means: the model never sees letters or digits, only these ids.")

    # ---------------- Stage 2 ----------------
    heading("STAGE 2: EMBEDDINGS (giving each symbol a list of learnable numbers)")
    torch.manual_seed(0)
    model = TinyTransformer()
    before_emb = model.embed.token.weight.detach().clone()
    n_emb = count_parameters(model.embed)
    say(f"What it did: each symbol gets {EMBED_DIM} numbers; each of the {tok.MAX_LEN} positions gets {EMBED_DIM} more.")
    say(f"  A problem becomes a grid: one row of {EMBED_DIM} numbers per character.")
    say(f"  Adjustable numbers in this stage: {n_emb}")
    say("What it means: these start random. Training will shape them so similar-acting symbols")
    say("  end up with similar numbers (see outputs/symbol_map.png afterward).")

    # ---------------- Stage 3 ----------------
    heading("STAGE 3: TRANSFORMER WITH ATTENTION (the model itself)")
    total = count_parameters(model)
    say(f"What it did: stacked {len(model.blocks)} layers, each with attention "
        f"({model.blocks[0].attn.heads} heads) and a small feed-forward 'thinking' step.")
    say(f"  Model size: {total:,} adjustable numbers (large chatbots have hundreds of billions).")
    with torch.no_grad():
        p = F.softmax(model(torch.tensor([tok.encode("6*7=")]))[0, -1], dim=-1)
    top = p.argmax().item()
    untrained_acc = pct(evaluate(model, problems))
    say(f'  Untrained, after "6*7=" it guesses "{tok.ID_TO_CHAR[top]}" ({p[top]:.0%} sure); '
        f'the right first digit "4" gets {p[tok.CHAR_TO_ID["4"]]:.1%}.')
    say(f"  Untrained accuracy on all {len(problems)} problems: {untrained_acc:.0%}")
    with torch.no_grad():
        model(torch.tensor([tok.encode("6*7=42")]))
    save_attention_picture([m[0] for m in model.attention_maps()], "6*7=42",
                           f"{OUT}/attention_before_training.png",
                           'Attention for "6*7=42" BEFORE training (random)')
    say("What it means: a working model that knows nothing yet. Attention lets each character")
    say("  look back at earlier characters, but never ahead (so it can't peek at the answer).")

    # ---------------- Stage 4 ----------------
    heading("STAGE 4: TRAINING LOOP (learning from examples)")
    say(f"What it did: {training.STEPS:,} rounds of: guess the answer symbols for all {len(train_set)}")
    say("  training problems, measure how wrong the guesses were (the 'loss'), nudge every")
    say("  number slightly to do better. Loss of about 2.7 = random guessing; 0 = perfect.")
    say("  Loss over time (hidden-problem loss is only watched, never trained on):")
    history = training.train(model, train_set, held_out, log=lambda s: None)
    for h in history:
        if h["step"] % 1000 == 0:
            say(f"    step {h['step']:6,}   training loss {h['train_loss']:6.3f}   "
                f"hidden-problem loss {h['held_out_loss']:6.3f}")
    best = min(history, key=lambda h: h["held_out_loss"])
    say(f"  Training took {history[-1]['seconds']:.0f} seconds on this computer's processor.")
    say(f"  Hidden-problem loss was lowest ({best['held_out_loss']:.2f}) around step {best['step']:,}, "
        f"and ended at {history[-1]['held_out_loss']:.2f}.")
    torch.save(model.state_dict(), f"{OUT}/model.pt")
    with open(f"{OUT}/training_history.json", "w") as f:
        json.dump(history, f, indent=1)
    save_loss_picture(history, f"{OUT}/loss_curve.png")
    with torch.no_grad():
        model(torch.tensor([tok.encode("6*7=42")]))
    save_attention_picture([m[0] for m in model.attention_maps()], "6*7=42",
                           f"{OUT}/attention_after_training.png", 'Attention for "6*7=42" AFTER training')
    save_embedding_picture(before_emb, model.embed.token.weight.detach(),
                           ["blank" if c == "_" else "end" if c == "$" else c for c in tok.VOCAB],
                           f"{OUT}/symbol_map.png")
    gap = history[-1]["held_out_loss"] / max(history[-1]["train_loss"], 1e-6)
    say("What it means: training loss fell close to zero, so it fits the problems it practised.")
    if gap > 5:
        say(f"  The hidden-problem loss stayed about {gap:.0f}x higher: a sign of memorizing more than")
        say("  generalizing. See outputs/loss_curve.png.")

    # ---------------- Stage 5 ----------------
    heading("STAGE 5: GENERATION AND TESTING (writing answers one symbol at a time)")
    say("What it did: gave the model each question, e.g. '6*7=', let it pick the most likely")
    say("  next symbol, add it, and repeat until it wrote the end marker.")
    ans, steps = generate(model, "6*7=", return_steps=True)
    say('  Example, step by step for "6*7=":')
    for ch, conf, ru, ruc in steps:
        shown = "end marker" if ch == tok.END else f'"{ch}"'
        say(f"    writes {shown:<12} ({conf:.0%} sure; runner-up \"{ru}\" at {ruc:.0%})")
    train_res, held_res = evaluate(model, train_set), evaluate(model, held_out)
    say()
    say("  ACCURACY (exact answer written correctly)")
    say(f"  {'':<16}{'addition':>12}{'multiplication':>17}{'overall':>10}")
    for label, res in [("Trained on", train_res), ("Hidden", held_res)]:
        a, m = by_op(res, "+"), by_op(res, "*")
        say(f"  {label:<16}{sum(r['ok'] for r in a):>5}/{len(a):<3} {pct(a):>4.0%}"
            f"{sum(r['ok'] for r in m):>8}/{len(m):<3} {pct(m):>4.0%}{pct(res):>9.0%}")
    say()
    say("  Every hidden problem (mirror = the same problem with the numbers swapped):")
    train_prompts = {p for p, _ in train_set}
    mirror_stats = {True: [0, 0], False: [0, 0]}
    for r in held_res:
        a, op, b = r["prompt"][0], r["prompt"][1], r["prompt"][2]
        mirror = f"{b}{op}{a}="
        has_mirror = mirror in train_prompts and a != b
        mirror_stats[has_mirror][0] += r["ok"]
        mirror_stats[has_mirror][1] += 1
        note = f"mirror {mirror[:-1]} was trained" if has_mirror else "no mirror in training"
        mark = "RIGHT" if r["ok"] else "wrong"
        say(f"    {r['prompt']}{r['answer']:<3}  model wrote {r['got'] or '(nothing)':<4} {mark:<6} ({note})")
    with open(f"{OUT}/results.json", "w") as f:
        json.dump({"trained": train_res, "hidden": held_res}, f, indent=1)

    # ---------------- Meaning ----------------
    heading("WHAT THE RESULTS MEAN")
    tr, ho = pct(train_res), pct(held_res)
    ha, hm = pct(by_op(held_res, "+")), pct(by_op(held_res, "*"))
    say(f"- On problems it practised, it is {tr:.0%} correct. On hidden problems, {ho:.0%}.")
    if tr - ho > 0.3:
        say("- That large gap means the model mostly MEMORIZED its training problems rather than")
        say("  learning the rules of arithmetic. With only 142 examples, memorizing is the easiest")
        say("  way for it to get the training loss down.")
    elif ho >= 0.8:
        say("- Hidden accuracy is close to training accuracy: the model appears to have learned")
        say("  general rules, not just memorized answers.")
    else:
        say("- There is a moderate gap: some genuine learning, plus a lot of memorization.")
    ym, nm = mirror_stats[True], mirror_stats[False]
    if ym[1] and nm[1]:
        say(f"- Hidden problems whose mirror was trained: {ym[0]}/{ym[1]} right. Without a trained mirror: "
            f"{nm[0]}/{nm[1]}.")
        if ym[0] / ym[1] > nm[0] / nm[1]:
            say("  So some of its success comes from noticing that order doesn't matter (3+4 = 4+3),")
            say("  a shortcut, not real calculation.")
    say(f"- Hidden addition {ha:.0%} vs. hidden multiplication {hm:.0%}. Addition follows a smooth")
    say("  pattern a model can in principle learn from few examples; a times table mostly has to")
    say("  be memorized (e.g. no training problem has the answer 81, so 9*9 is nearly impossible).")
    say("- Big picture: this is the same recipe as a real large language model (tokens,")
    say("  embeddings, attention, next-token training, generation), just tens of millions of")
    say("  times smaller. Real models learn arithmetic from millions of examples, not 142.")
    say()
    say(f"Pictures and files are in {os.path.abspath(OUT)}:")
    say("  loss_curve.png, attention_before_training.png, attention_after_training.png,")
    say("  symbol_map.png, results.json, model.pt, report.txt")
    say(f"Total run time: {time.time() - t0:.0f} seconds.")
    with open(f"{OUT}/report.txt", "w") as f:
        f.write("\n".join(_report) + "\n")


if __name__ == "__main__":
    sys.exit(main())
