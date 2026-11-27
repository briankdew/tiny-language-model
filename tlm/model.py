"""Stage 3: A small transformer with SHORT-SIGHTED attention.

  Embeddings (Stage 2)
  2 x TransformerBlock:  attention (4 heads) + feed-forward
  Final layer norm + output scores for each of the 16 symbols

Two changes from version 1:
  * Attention WINDOW: each character may only look back WINDOW characters
    (about two steps of work). After the first few steps the model cannot see
    the question any more, so it cannot recall a memorized answer; it has to
    follow the counting rules.
  * Rotary positions: vectors are rotated by their position, so attention
    depends only on how far apart two characters are.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .embeddings import Embeddings, EMBED_DIM
from .tokenizer import VOCAB_SIZE

NUM_LAYERS = 2
NUM_HEADS = 4
FF_DIM = 4 * EMBED_DIM
WINDOW = 12                      # characters each position can see (itself included)
CONTEXT = NUM_LAYERS * WINDOW    # furthest any prediction can reach back, through all layers


def rotate(x):
    """Rotary position encoding. x: (batch, heads, length, head_dim)."""
    T, d = x.shape[-2], x.shape[-1]
    half = d // 2
    freqs = 1.0 / (100 ** (torch.arange(half, dtype=torch.float) / half))
    angles = torch.arange(T, dtype=torch.float)[:, None] * freqs[None]
    cos, sin = angles.cos(), angles.sin()
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


def window_mask(T):
    i = torch.arange(T)
    back = i[:, None] - i[None, :]
    return (back >= 0) & (back < WINDOW)


class SelfAttention(nn.Module):
    def __init__(self, dim=EMBED_DIM, heads=NUM_HEADS):
        super().__init__()
        self.heads, self.head_dim = heads, dim // heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.out = nn.Linear(dim, dim)
        self.record = False          # set True to save attention weights for pictures
        self.last_weights = None

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(x).split(D, dim=-1)
        q, k, v = (t.view(B, T, self.heads, self.head_dim).transpose(1, 2) for t in (q, k, v))
        q, k = rotate(q), rotate(k)
        mask = window_mask(T)
        if self.record:
            scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
            weights = F.softmax(scores.masked_fill(~mask, float("-inf")), dim=-1)
            self.last_weights = weights.detach()
            y = weights @ v
        else:
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.out(y.transpose(1, 2).reshape(B, T, D))


class TransformerBlock(nn.Module):
    def __init__(self, dim=EMBED_DIM):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = SelfAttention(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ff = nn.Sequential(nn.Linear(dim, FF_DIM), nn.GELU(), nn.Linear(FF_DIM, dim))

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.ff(self.norm2(x))


class TinyTransformer(nn.Module):
    def __init__(self, num_layers=NUM_LAYERS):
        super().__init__()
        self.embed = Embeddings()
        self.blocks = nn.ModuleList(TransformerBlock() for _ in range(num_layers))
        self.norm = nn.LayerNorm(EMBED_DIM)
        self.head = nn.Linear(EMBED_DIM, VOCAB_SIZE)

    def forward(self, ids):
        x = self.embed(ids)
        for block in self.blocks:
            x = block(x)
        return self.head(self.norm(x))

    def record_attention(self, on=True):
        for b in self.blocks:
            b.attn.record = on

    def attention_maps(self):
        return [b.attn.last_weights for b in self.blocks]


def count_parameters(module):
    return sum(p.numel() for p in module.parameters())
