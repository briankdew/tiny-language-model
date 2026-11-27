"""Stage 1: Tokenization (character-level).

Every character is one token. Vocabulary (16 tokens):
  "_"  padding (blank filler), never predicted
  "$"  end: written by the model when its work is finished
  0-9, "+", "*", "=", and "," which separates one step of work from the next
"""
PAD = "_"
END = "$"
VOCAB = [PAD, END] + list("0123456789") + ["+", "*", "=", ","]

CHAR_TO_ID = {ch: i for i, ch in enumerate(VOCAB)}
ID_TO_CHAR = {i: ch for i, ch in enumerate(VOCAB)}
PAD_ID = CHAR_TO_ID[PAD]
END_ID = CHAR_TO_ID[END]
VOCAB_SIZE = len(VOCAB)


def encode(text):
    return [CHAR_TO_ID[ch] for ch in text]


def decode(ids):
    return "".join(ID_TO_CHAR[i] for i in ids)


def training_text(prompt, work):
    """Full sequence the model learns from: question, worked solution, end marker."""
    return prompt + work + END
