"""Stage 4: train the model and show what changed, in plain English."""
import json
import os

import torch

from tlm import tokenizer as tok
from tlm import training
from tlm.data import split_problems
from tlm.model import TinyTransformer
from tlm.pictures import save_attention_picture, save_embedding_picture, save_loss_picture

OUT = "outputs"
os.makedirs(OUT, exist_ok=True)
torch.manual_seed(0)
model = TinyTransformer()
train_set, held_out = split_problems()
labels = ["blank" if c == "_" else "end" if c == "$" else c for c in tok.VOCAB]
before = model.embed.token.weight.detach().clone()

print("STAGE 4: TRAINING")
print("=" * 60)
print(f"Training on {len(train_set)} problems for {training.STEPS:,} steps "
      f"(each step = look at all of them once, then nudge all 7,199 numbers).")
print("Loss = how wrong the guesses are. About 2.7 is random guessing; 0 is perfect.\n")
history = training.train(model, train_set, held_out)
last = history[-1]
print(f"\nDone in {last['seconds']:.0f} seconds.")
print(f"  Training problems with every answer symbol right: {last['train_acc']:.0%}")
print(f"  Hidden problems with every answer symbol right:   {last['held_out_acc']:.0%}")
print("  (A quick check. Stage 5 does the real test: writing answers from scratch.)")

torch.save(model.state_dict(), f"{OUT}/model.pt")
with open(f"{OUT}/training_history.json", "w") as f:
    json.dump(history, f, indent=1)

save_loss_picture(history, f"{OUT}/loss_curve.png")
with torch.no_grad():
    model(torch.tensor([tok.encode("6*7=42")]))
save_attention_picture([m[0] for m in model.attention_maps()], "6*7=42",
                       f"{OUT}/attention_after_training.png", 'Attention for "6*7=42" AFTER training')
save_embedding_picture(before, model.embed.token.weight.detach(), labels, f"{OUT}/symbol_map.png")
print(f"\nSaved the trained model and three pictures in {os.path.abspath(OUT)}:")
print("  loss_curve.png, attention_after_training.png, symbol_map.png")
