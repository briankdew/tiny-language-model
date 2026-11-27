# Tiny Language Model

A learning project: a miniature transformer (about 7,200 adjustable numbers), trained
from scratch on an ordinary laptop processor, that answers single-digit addition and
multiplication problems written as text, e.g. `3+4=` → `7` and `6*7=` → `42`.

It goes through the real stages of building a language model, each in its own file:

| Stage | What it does | File |
|---|---|---|
| 1. Tokenization | Turns each character into a number (15-symbol vocabulary) | `tlm/tokenizer.py`, `tlm/data.py` |
| 2. Embeddings | Gives each symbol and position a list of learnable numbers | `tlm/embeddings.py` |
| 3. Transformer | Two layers of attention + feed-forward | `tlm/model.py` |
| 4. Training | Next-token prediction loss, AdamW optimizer | `tlm/training.py` |
| 5. Generation | Writes answers one symbol at a time; tests accuracy | `tlm/generate.py` |

There are 162 problems (digits 1–9, two operations). 20 of them (10 per operation)
are hidden from training to test whether the model learns the rules or just
memorizes answers.

## Run it

One-time setup (creates a private Python environment inside this folder):

    python3 -m venv .venv
    .venv/bin/pip install --upgrade pip
    .venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
    .venv/bin/pip install matplotlib

Then, every time:

    .venv/bin/python run.py

It takes about two minutes and prints a plain-English report of every stage. The report,
the trained model and pictures (loss curve, attention before/after, symbol map) are
saved in `outputs/`.

The `stageN_demo.py` scripts show each stage on its own in more detail.

## Ask the model a question

After `run.py` has trained the model (saved as `outputs/model.pt`):

    .venv/bin/python ask.py 3+1=

or just `.venv/bin/python ask.py` to type several problems one after another.
