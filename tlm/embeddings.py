"""Stage 2: Embeddings.

A token id like 9 (the character "7") is just a label. The model needs
something richer to compute with, so each token gets a learned list of
EMBED_DIM numbers (its "embedding"). Each position in the sequence also gets
its own learned list, so the model can tell "3+4" from "4+3".

The two are added together: input row = token embedding + position embedding.
Before training these numbers are random; training adjusts them to be useful.
"""
import torch
import torch.nn as nn

from .tokenizer import VOCAB_SIZE, MAX_LEN

EMBED_DIM = 16


class Embeddings(nn.Module):
    def __init__(self, vocab_size=VOCAB_SIZE, max_len=MAX_LEN, dim=EMBED_DIM):
        super().__init__()
        self.token = nn.Embedding(vocab_size, dim)     # one row per symbol
        self.position = nn.Embedding(max_len, dim)     # one row per slot

    def forward(self, ids):
        """ids: (batch, length) token ids -> (batch, length, dim) grid of numbers."""
        positions = torch.arange(ids.shape[1], device=ids.device)
        return self.token(ids) + self.position(positions)
