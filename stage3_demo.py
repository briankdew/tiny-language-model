"""Show what Stage 3 (the transformer) does, in plain English."""
import os

import torch
import torch.nn.functional as F

from tlm import tokenizer as tok
from tlm.model import TinyTransformer, count_parameters
from tlm.pictures import save_attention_picture

torch.manual_seed(0)
model = TinyTransformer().eval()

print("STAGE 3: TRANSFORMER WITH ATTENTION")
print("=" * 60)
print("The parts of the model, bottom to top:")
rows = [("Embeddings (Stage 2)", count_parameters(model.embed))]
for i, b in enumerate(model.blocks, 1):
    rows.append((f"Layer {i}: attention ({b.attn.heads} heads)", count_parameters(b.attn) + count_parameters(b.norm1)))
    rows.append((f"Layer {i}: feed-forward", count_parameters(b.ff) + count_parameters(b.norm2)))
rows.append((f"Output: scores for {tok.VOCAB_SIZE} symbols", count_parameters(model.head) + count_parameters(model.norm)))
rows.append(("TOTAL", count_parameters(model)))
for label, n in rows:
    print(f"  {label:<34}{n:>7,} numbers")

prompt = "6*7="
with torch.no_grad():
    probs = F.softmax(model(torch.tensor([tok.encode(prompt)]))[0, -1], dim=-1)
print(f'\nUntrained guesses for the symbol after "{prompt}":')
for i in probs.argsort(descending=True).tolist():
    print(f"  {tok.ID_TO_CHAR[i]:>2}  {probs[i].item():5.1%}  {'#' * round(probs[i].item() * 200)}")
print(f"(An even spread would be {1 / tok.VOCAB_SIZE:.1%} each. The correct first symbol, '4', gets {probs[tok.CHAR_TO_ID['4']].item():.1%}.)")

os.makedirs("outputs", exist_ok=True)
text = "6*7=42"
with torch.no_grad():
    model(torch.tensor([tok.encode(text)]))
maps = [m[0] for m in model.attention_maps()]
path = "outputs/attention_before_training.png"
save_attention_picture(maps, text, path, f'Attention for "{text}" BEFORE training (random)')
print(f"\nAttention picture saved to: {os.path.abspath(path)}")
print("Each row is a position; each square shows how much it looks at an earlier position.")
print("The top-right triangle is empty: no position may look ahead at later characters.")
