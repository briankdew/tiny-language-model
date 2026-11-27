"""Stage 2: Embeddings.

Each of the 16 symbols gets a learned list of EMBED_DIM numbers (a vector).
Version 2 has no separate position table: position is handled inside attention
(Stage 3) by rotating vectors according to how far apart two characters are.
That way the model only knows *relative* distance ("2 characters back"), which is
all it needs to follow the counting rules, and works the same at any length.
"""
import torch.nn as nn

from .tokenizer import VOCAB_SIZE

EMBED_DIM = 48


class Embeddings(nn.Module):
    def __init__(self, vocab_size=VOCAB_SIZE, dim=EMBED_DIM):
        super().__init__()
        self.token = nn.Embedding(vocab_size, dim)

    def forward(self, ids):
        """ids: (batch, length) -> (batch, length, dim)."""
        return self.token(ids)
