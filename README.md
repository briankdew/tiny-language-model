# Tiny Language Model

A learning project: a miniature transformer, trained from scratch on an ordinary laptop
processor, that answers single-digit addition and multiplication problems written as
text, e.g. `3+4=` → `7` and `6*7=` → `42`.

## Versions

| Version | Idea | Hidden problems right |
|---|---|---|
| **v1** (git tag `v1`) | Answer directly. 7,199 numbers. | 7 of 20 (35%): it mostly memorized |
| **v2** (git tag `v2`) | **Show your work**: count, step by step. 58,192 numbers. | 20 of 20 |
| **v3** (current) | Three v2-style models trained separately, then **vote**. | 20 of 20 (each model 20/20) |

Extra check (`thorough_test.py`) on three other random sets of 20 hidden problems: single
models got 179 of 180 (99.4%); the vote got 60 of 60.

### How versions 2 and 3 work

The model writes out its working by counting, the way a child learns:

* **Addition is counting on.** `8+5=` → start at 8, count on 5: 9 10 11 12 13
* **Multiplication is counting in groups.** `3*4=` → group 1: 1 2 3 4 | group 2: 5 6 7 8 | group 3: 9 10 11 12

Each step is written as 5 digits: groups left, group size, counts left in the group, running
total. The answer is the running total in the last step.

The model is **short-sighted on purpose**: each character can only look back 12 characters
(about two steps). After the first few steps it can't see the question, so it can't recall a
memorized answer; it has to follow the counting rules.

It learns from the 142 training problems plus an extra lesson of 639 problems adding one
digit to a bigger number (10+1 … 80+9). The 20 hidden problems are never shown.

| Stage | What it does | File |
|---|---|---|
| 1. Tokenization and lessons | Characters → numbers; problems and their worked solutions | `tlm/tokenizer.py`, `tlm/data.py` |
| 2. Embeddings | A learnable vector for each symbol | `tlm/embeddings.py` |
| 3. Transformer | Two layers of short-sighted attention + feed-forward | `tlm/model.py` |
| 4. Training | Next-character prediction on pieces of worked solutions | `tlm/training.py` |
| 5. Generation | Writes its work one character at a time; tests accuracy | `tlm/generate.py` |
| 6. Voting (v3) | Three separately trained models; the majority answer wins | `tlm/vote.py` |

Each model mostly slips (rarely) in different places, so the vote outvotes a slip.

## Run it

One-time setup (creates a private Python environment inside this folder):

    python3 -m venv .venv
    .venv/bin/pip install --upgrade pip
    .venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
    .venv/bin/pip install matplotlib

Then:

    .venv/bin/python run.py

It takes about 16 minutes (three models) and prints a plain-English report of every stage.
The report, the trained models and pictures are saved in `outputs/`.

Optional, slower honesty check (about 50 minutes): `.venv/bin/python thorough_test.py`

## Ask the model a question

    .venv/bin/python ask.py 9*9=

or just `.venv/bin/python ask.py` to type several problems one after another. It shows each
model's answer, the vote, model 1's work, and whether the problem was one of the hidden ones.

To see an earlier version: `git checkout v1` or `git checkout v2` (and `git checkout main` to come back).
