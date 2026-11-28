"""Run the whole Tiny Language Model project (version 2) and print a plain-English report.

Usage:  .venv/bin/python run.py
The report is also saved to outputs/report.txt.
"""
import json
import os
import sys
import time

import torch

from tlm import tokenizer as tok
from tlm import training
from tlm.data import (all_problems, describe_work, practice_problems, split_problems,
                      worked_solution)
from tlm.embeddings import EMBED_DIM
from tlm.generate import evaluate, generate
from tlm.vote import combine
from tlm.model import CONTEXT, WINDOW, TinyTransformer, count_parameters
from tlm.pictures import save_attention_picture, save_embedding_picture, save_loss_picture

OUT = "outputs"
os.makedirs(OUT, exist_ok=True)
torch.set_num_threads(os.cpu_count() or 1)
_report = []
VERSION1_HIDDEN = "7 of 20 (35%)"
SEEDS = [0, 1, 2]          # one per model: different starting numbers and lesson order


def say(line=""):
    print(line, flush=True)
    _report.append(line)


def heading(title):
    say()
    say("=" * 74)
    say(title)
    say("=" * 74)


def pct(results):
    return sum(r["ok"] for r in results) / len(results) if results else 0.0


def by_op(results, op):
    return [r for r in results if r["prompt"][1] == op]


def first_difference(got, want):
    for i, (a, b) in enumerate(zip(got, want)):
        if a != b:
            return i
    return min(len(got), len(want))


def attention_snapshot(model, text, path, title):
    model.record_attention(True)
    with torch.no_grad():
        model(torch.tensor([tok.encode(text)]))
    model.record_attention(False)
    save_attention_picture([m[0] for m in model.attention_maps()], text, path, title)


def main():
    t0 = time.time()
    say("TINY LANGUAGE MODEL, VERSION 3: SHOW YOUR WORK, THEN VOTE")
    say("Three miniature transformers each learn single-digit addition and multiplication")
    say("by counting, writing out every step. Then they vote on every answer.")

    # ---------------- Stage 1 ----------------
    heading("STAGE 1: TOKENIZATION AND LESSONS (turning text into numbers)")
    problems = all_problems()
    train_set, hidden = split_problems(problems)
    practice = practice_problems()
    ex = "3*4="
    say(f"Vocabulary: {tok.VOCAB_SIZE} symbols = digits 0-9, + * = , an end marker, a blank filler.")
    say("Each problem is paired with its WORKED SOLUTION: counting, one step at a time.")
    say("Each step is 5 digits: groups left, group size, counts left in this group, running total.")
    say(f'  Example "{ex}"  ->  {worked_solution(ex)}')
    say(f"  In words: {describe_work(ex, worked_solution(ex))}. Answer = last running total (12).")
    say(f"  Addition is the same with one group: 8+5= -> {describe_work('8+5=', worked_solution('8+5='))}")
    say(f"Main problems: {len(problems)}. Training on {len(train_set)}; {len(hidden)} hidden, never shown:")
    for op, name in [("+", "addition"), ("*", "multiplication")]:
        say(f"    hidden {name}: " + ", ".join(p[:-1] for p, _ in hidden if p[1] == op))
    say(f"Extra lesson: {len(practice)} problems adding one digit to a bigger number (10+1 ... 80+9),")
    say("  so the model can practise counting past numbers like 72. None of these are hidden problems.")
    say("What it means: the model never memorizes '3*4 -> 12'. It learns to write the counting steps.")

    # ---------------- Stage 2 ----------------
    heading("STAGE 2: EMBEDDINGS (a list of learnable numbers for each symbol)")
    torch.manual_seed(0)
    model = TinyTransformer()
    before_emb = model.embed.token.weight.detach().clone()
    say(f"Each of the {tok.VOCAB_SIZE} symbols gets {EMBED_DIM} numbers (a point in {EMBED_DIM}-dimensional space).")
    say(f"  Adjustable numbers in this stage: {count_parameters(model.embed)}")
    say("  There is no separate position table any more: attention (Stage 3) measures how far")
    say("  apart two characters are, which is all the counting rules need.")

    # ---------------- Stage 3 ----------------
    heading("STAGE 3: TRANSFORMER WITH SHORT-SIGHTED ATTENTION (the model itself)")
    rows = [("Embeddings (Stage 2)", count_parameters(model.embed))]
    for i, b in enumerate(model.blocks, 1):
        rows.append((f"Layer {i}: attention ({b.attn.heads} heads)", count_parameters(b.attn) + count_parameters(b.norm1)))
        rows.append((f"Layer {i}: feed-forward", count_parameters(b.ff) + count_parameters(b.norm2)))
    rows.append((f"Output: scores for {tok.VOCAB_SIZE} symbols", count_parameters(model.head) + count_parameters(model.norm)))
    rows.append(("TOTAL", count_parameters(model)))
    for label, n in rows:
        say(f"  {label:<36}{n:>8,}")
    say(f"Key design: each character can only look back {WINDOW} characters (about two steps of work).")
    say("  After the first few steps the model cannot even see the question, so it cannot recall")
    say("  a memorized answer. The only way to succeed is to follow the counting rules.")
    _, raw, _ = generate(model, ex)
    say(f'  Untrained, for "{ex}" it writes: {raw[:40]}{"..." if len(raw) > 40 else ""}  (nonsense, as expected)')
    snippet = (ex + worked_solution(ex))[:24]
    attention_snapshot(model, snippet, f"{OUT}/attention_before_training.png",
                       f'Attention on "{snippet}" BEFORE training')

    # ---------------- Stage 4 ----------------
    heading(f"STAGE 4: TRAINING LOOP ({len(SEEDS)} separate models)")
    lessons = train_set + practice
    say(f"{training.STEPS:,} rounds per model. Each round: {training.BATCH} random {training.PIECE}-character pieces of")
    say(f"  worked solutions (from {len(lessons)} lessons), guess each next character, measure how")
    say("  wrong (the 'loss'), and nudge every number slightly. About 2.8 = random guessing; 0 = perfect.")
    say(f"  The {len(SEEDS)} models are identical in design, but each starts from different random numbers")
    say("  and sees the lessons in a different random order.")
    say("  Progress (hidden-problem loss is only watched, never trained on):")
    for old in ["model.pt"]:
        if os.path.exists(f"{OUT}/{old}"):
            os.remove(f"{OUT}/{old}")
    models, histories = [], []
    for n, seed in enumerate(SEEDS, 1):
        if n > 1:
            torch.manual_seed(seed)
            model = TinyTransformer()
        say(f"  Model {n}:")

        def log(rec):
            if rec["step"] % 1000 == 0 or rec["step"] == 1:
                say(f"    step {rec['step']:6,}   training loss {rec['train_loss']:6.3f}   "
                    f"hidden-problem loss {rec['held_out_loss']:6.3f}   ({rec['seconds'] / 60:.1f} min)")
        history = training.train(model, lessons, hidden, log=log, seed=seed)
        torch.save(model.state_dict(), f"{OUT}/model_{n}.pt")
        models.append(model)
        histories.append(history)
    say(f"  Training took {sum(h[-1]['seconds'] for h in histories) / 60:.1f} minutes in total.")
    with open(f"{OUT}/training_history.json", "w") as f:
        json.dump(histories, f, indent=1)
    save_loss_picture(histories[0], f"{OUT}/loss_curve.png")
    attention_snapshot(models[0], snippet, f"{OUT}/attention_after_training.png",
                       f'Attention on "{snippet}" AFTER training (model 1)')
    save_embedding_picture(before_emb, models[0].embed.token.weight.detach(),
                           ["blank" if c == "_" else "end" if c == "$" else c for c in tok.VOCAB],
                           f"{OUT}/symbol_map.png")
    say("What it means: the hidden-problem loss falls along with the training loss, because hidden")
    say("  problems use exactly the same counting steps. (Pictures are from model 1.)")

    # ---------------- Stage 5 ----------------
    heading("STAGE 5: GENERATION AND TESTING (each model writes its work on its own)")
    say("Each question is given to each model, which writes its work until it writes the end marker.")
    say("The answer is the last running total it wrote. Nothing is checked or corrected along the way.")
    say("Testing all problems with all three models (this takes a couple of minutes)...")
    per_train = [evaluate(m, train_set) for m in models]
    per_hidden = [evaluate(m, hidden) for m in models]
    example = max(by_op(per_hidden[0], "*"), key=lambda r: int(r["answer"]))
    say(f'  Example, a HIDDEN problem "{example["prompt"]}" in model 1\'s own words:')
    say(f"    {describe_work(example['prompt'], example['work'])}")
    say(f"    -> answer {example['got']} ({'correct' if example['ok'] else 'wrong, should be ' + example['answer']})")
    say()
    say(f"  {'':<10}{'trained-on problems':>22}{'hidden problems':>20}")
    for n, (tr_r, hi_r) in enumerate(zip(per_train, per_hidden), 1):
        say(f"  Model {n:<4}{sum(r['ok'] for r in tr_r):>15}/{len(tr_r):<3} {pct(tr_r):>4.0%}"
            f"{sum(r['ok'] for r in hi_r):>13}/{len(hi_r):<3} {pct(hi_r):>4.0%}")
    for n, rows in enumerate(per_train + per_hidden):
        for r in rows:
            if not r["ok"]:
                want = worked_solution(r["prompt"])
                i = first_difference(r["work"], want)
                say(f"  Model {n % len(models) + 1} slipped on {r['prompt']}: at character {i + 1} of its work it wrote "
                    f"'{r['work'][max(0, i - 6):i + 6]}' instead of '{want[max(0, i - 6):i + 6]}'.")

    # ---------------- Stage 6 ----------------
    heading("STAGE 6: VOTING (the three models decide together)")
    say("For every question, the answer most models reached wins. If all three disagree, the most")
    say("confident model's answer is used (and the report says so).")
    train_res, hidden_res = combine(per_train), combine(per_hidden)
    say()
    say("  ACCURACY OF THE VOTE")
    say(f"  {'':<16}{'addition':>14}{'multiplication':>18}{'overall':>10}")
    for label, res in [("Trained on", train_res), ("Hidden", hidden_res)]:
        a, m = by_op(res, "+"), by_op(res, "*")
        say(f"  {label:<16}{sum(r['ok'] for r in a):>6}/{len(a):<3}{pct(a):>5.0%}"
            f"{sum(r['ok'] for r in m):>9}/{len(m):<3}{pct(m):>5.0%}{pct(res):>9.0%}")
    say()
    say("  Every hidden problem: each model's answer (and its least-sure character), then the vote:")
    for r in hidden_res:
        each = "  ".join(f"{e['got']:>2} ({e['lowest_confidence']:>4.0%})" for e in r["each"])
        mark = "RIGHT" if r["ok"] else "WRONG"
        say(f"    {r['prompt']}{r['answer']:<3}  models: {each}   vote: {r['got']:<3}{mark}  ({r['how']})")
    split_votes = [r for r in train_res + hidden_res if r["how"] != "unanimous"]
    say(f"  The models disagreed on {len(split_votes)} of {len(train_res) + len(hidden_res)} problems.")
    with open(f"{OUT}/results.json", "w") as f:
        json.dump({"each_model": {"trained": per_train, "hidden": per_hidden},
                   "vote": {"trained": train_res, "hidden": hidden_res}}, f, indent=1)

    # ---------------- Meaning ----------------
    heading("WHAT THE RESULTS MEAN")
    tr, ho = pct(train_res), pct(hidden_res)
    n_ok = sum(r["ok"] for r in hidden_res)
    singles = [sum(r["ok"] for r in rows) for rows in per_hidden]
    say(f"- With the vote: practised problems {tr:.0%} correct; hidden problems {n_ok} of {len(hidden_res)} ({ho:.0%}).")
    say(f"  On their own, the models got {', '.join(map(str, singles))} of the {len(hidden_res)} hidden problems.")
    say(f"  Version 1, which answered directly, got {VERSION1_HIDDEN} of the same hidden problems.")
    if ho >= 0.95:
        say("- The models have learned the PROCEDURE: counting on for addition, counting in groups for")
        say("  multiplication. It solves multiplication problems it has never seen worked out,")
        say("  because every hidden problem is built from the same small counting steps.")
    elif ho >= 0.7:
        say("- The models have mostly learned the procedure, but still slip on some hidden problems.")
    else:
        say("- This run did not learn the procedure well. Training is partly random; try again or")
        say("  train for longer.")
    if split_votes:
        say("- When one model slips, the others usually don't slip in the same place, so the vote")
        say("  outvotes the mistake. That is the point of an ensemble.")
    else:
        say("- All three models agreed on every problem, so this time the vote didn't need to")
        say("  rescue anything. It is insurance against the occasional slip.")
    say(f"- It cannot cheat: it only sees the last {WINDOW} characters, so after the first steps the")
    say("  question is out of sight. Every answer comes from following the counting rules.")
    say("- Big picture: real AI models are also much more reliable when they write out their")
    say("  reasoning step by step ('chain of thought'). The price is more writing: this model")
    say("  writes about 490 characters to work out 9*9.")
    say()
    say(f"Pictures and files are in {os.path.abspath(OUT)}:")
    say("  loss_curve.png, attention_before_training.png, attention_after_training.png,")
    say("  symbol_map.png, results.json, model_1.pt, model_2.pt, model_3.pt, report.txt")
    say(f"Total run time: {(time.time() - t0) / 60:.1f} minutes.")
    with open(f"{OUT}/report.txt", "w") as f:
        f.write("\n".join(_report) + "\n")


if __name__ == "__main__":
    sys.exit(main())
