"""Stage 3: A small transformer with attention.

Structure (bottom to top):
  Embeddings (Stage 2)          ids -> grid of numbers
  N x TransformerBlock:
      self-attention            each position mixes in info from earlier positions
      feed-forward              each position "thinks" on its own
  Final layer norm + output     grid -> a score for each of the 15 symbols

The output at position i is the model's guess for the symbol at position i+1
("next-token prediction"). A causal mask stops any position from looking
ahead, so it can't cheat by reading the answer.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .embeddings import Embeddings, EMBED_DIM
from .tokenizer import VOCAB_SIZE, MAX_LEN

NUM_LAYERS = 2
NUM_HEADS = 2
FF_DIM = 4 * EMBED_DIM


class SelfAttention(nn.Module):
    def __init__(self, dim=EMBED_DIM, heads=NUM_HEADS, max_len=MAX_LEN):
        super().__init__()
        assert dim % heads == 0
        self.heads, self.head_dim = heads, dim // heads
        self.qkv = nn.Linear(dim, 3 * dim)   # query, key, value in one go
        self.out = nn.Linear(dim, dim)
        mask = torch.tril(torch.ones(max_len, max_len, dtype=torch.bool))
        self.register_buffer("mask", mask, persistent=False)
        self.last_weights = None              # saved for pictures

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(x).split(D, dim=-1)
        # (B, heads, T, head_dim)
        q, k, v = (t.view(B, T, self.heads, self.head_dim).transpose(1, 2) for t in (q, k, v))
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)
        scores = scores.masked_fill(~self.mask[:T, :T], float("-inf"))
        weights = F.softmax(scores, dim=-1)   # how much each position looks at each earlier one
        self.last_weights = weights.detach()
        y = (weights @ v).transpose(1, 2).reshape(B, T, D)
        return self.out(y)


class TransformerBlock(nn.Module):
    def __init__(self, dim=EMBED_DIM):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = SelfAttention(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ff = nn.Sequential(nn.Linear(dim, FF_DIM), nn.GELU(), nn.Linear(FF_DIM, dim))

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.ff(self.norm2(x))
        return x


class TinyTransformer(nn.Module):
    def __init__(self, num_layers=NUM_LAYERS):
        super().__init__()
        self.embed = Embeddings()
        self.blocks = nn.ModuleList(TransformerBlock() for _ in range(num_layers))
        self.norm = nn.LayerNorm(EMBED_DIM)
        self.head = nn.Linear(EMBED_DIM, VOCAB_SIZE)

    def forward(self, ids):
        """ids: (batch, length) -> scores (batch, length, vocab) for the next symbol."""
        x = self.embed(ids)
        for block in self.blocks:
            x = block(x)
        return self.head(self.norm(x))

    def attention_maps(self):
        """List (one per layer) of saved attention weights from the last forward pass."""
        return [b.attn.last_weights for b in self.blocks]


def count_parameters(module):
    return sum(p.numel() for p in module.parameters())
