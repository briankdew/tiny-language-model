"""Stage 1: Tokenization (character-level).

A language model only works with numbers, so text has to be converted.
We use the simplest scheme: every character is one token.

Vocabulary (15 tokens):
  "_"   padding  - blank filler so every example in a batch has the same length.
                   The model is never trained to predict it and never writes it.
  "$"   end      - written by the model to say "my answer is finished".
  0-9, "+", "*", "="
"""
PAD = "_"
END = "$"
VOCAB = [PAD, END] + list("0123456789") + ["+", "*", "="]

CHAR_TO_ID = {ch: i for i, ch in enumerate(VOCAB)}
ID_TO_CHAR = {i: ch for i, ch in enumerate(VOCAB)}
PAD_ID = CHAR_TO_ID[PAD]
END_ID = CHAR_TO_ID[END]
VOCAB_SIZE = len(VOCAB)

# Longest full example is like "9*9=81$" -> 7 tokens.
MAX_LEN = 7


def encode(text):
    """Turn a string into a list of token ids."""
    return [CHAR_TO_ID[ch] for ch in text]


def decode(ids):
    """Turn a list of token ids back into a string."""
    return "".join(ID_TO_CHAR[i] for i in ids)


def training_text(prompt, answer):
    """The full sequence the model learns from: problem, answer, end marker."""
    return prompt + answer + END


def encode_padded(text, length=MAX_LEN):
    """Encode and pad on the right with the padding token up to `length`."""
    ids = encode(text)
    if len(ids) > length:
        raise ValueError(f"{text!r} is longer than {length} tokens")
    return ids + [PAD_ID] * (length - len(ids))
