# Tiny Language Model

A learning project: a miniature transformer, trained from scratch on an ordinary laptop
processor, that answers single-digit addition and multiplication problems written as
text, e.g. `3+4=` → `7` and `6*7=` → `42`.

## Versions

| Version | Idea | Hidden problems right |
|---|---|---|
| **v1** (git tag `v1`) | Answer directly. 7,199 numbers. | 7 of 20 (35%): it mostly memorized |
| **v2** (current) | **Show your work**: count, step by step. 58,192 numbers. | 20 of 20 |

### How version 2 works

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

## Run it

One-time setup (creates a private Python environment inside this folder):

    python3 -m venv .venv
    .venv/bin/pip install --upgrade pip
    .venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
    .venv/bin/pip install matplotlib

Then:

    .venv/bin/python run.py

It takes about 6 minutes and prints a plain-English report of every stage. The report, the
trained model and pictures are saved in `outputs/`.

## Ask the model a question

    .venv/bin/python ask.py 9*9=

or just `.venv/bin/python ask.py` to type several problems one after another. It shows the
answer, the model's work, and whether the problem was one of the hidden ones.

To see version 1 again: `git checkout v1` (and `git checkout main` to come back).
