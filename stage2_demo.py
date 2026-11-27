"""Show what Stage 2 (embeddings) does, in plain English."""
import torch

from tlm import tokenizer as tok
from tlm.embeddings import Embeddings, EMBED_DIM

torch.manual_seed(0)
emb = Embeddings()


def fmt(row):
    return " ".join(f"{v:+.2f}" for v in row.tolist())


print("STAGE 2: EMBEDDINGS")
print("=" * 60)
n_tok = emb.token.weight.numel()
n_pos = emb.position.weight.numel()
print(f"Symbol lookup table:   {tok.VOCAB_SIZE} symbols x {EMBED_DIM} numbers = {n_tok}")
print(f"Position lookup table: {tok.MAX_LEN} slots   x {EMBED_DIM} numbers = {n_pos}")
print(f"Adjustable numbers added by this stage: {n_tok + n_pos}")

print('\nThe 16 numbers for the symbol "7" (random until training):')
print("  " + fmt(emb.token.weight[tok.CHAR_TO_ID["7"]]))
print("The 16 numbers for position slot 0 (the first character):")
print("  " + fmt(emb.position.weight[0]))

text = tok.training_text("6*7=", "42")
ids = torch.tensor([tok.encode_padded(text)])
with torch.no_grad():
    grid = emb(ids)[0]
print(f'\n"{text}" becomes a grid of {grid.shape[0]} rows x {grid.shape[1]} numbers')
print("(each row = symbol numbers + position numbers):")
for i, ch in enumerate(text):
    print(f"  slot {i}  {ch}  ->  {fmt(grid[i][:6])}  ... (+10 more)")

a = emb(torch.tensor([tok.encode("3+4=")]))[0, 0]
b = emb(torch.tensor([tok.encode("4+3=")]))[0, 2]
print('\nThe same symbol "3" in different slots gets different rows:')
print(f'  "3" in slot 0 of "3+4=": {fmt(a[:6])} ...')
print(f'  "3" in slot 2 of "4+3=": {fmt(b[:6])} ...')
print("That is how the model can tell the order of characters apart.")
