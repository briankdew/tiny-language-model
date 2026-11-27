"""Show what Stage 1 (tokenization) does, in plain English."""
from tlm import tokenizer as tok
from tlm.data import all_problems, split_problems

problems = all_problems()
train, held_out = split_problems(problems)

print("STAGE 1: TOKENIZATION")
print("=" * 60)
print(f"Vocabulary size: {tok.VOCAB_SIZE} tokens")
for i, ch in enumerate(tok.VOCAB):
    label = {"_": "  (padding / blank filler)", "$": "  (end of answer)"}.get(ch, "")
    print(f"  id {i:2d}  ->  {ch}{label}")

print("\nExamples (text -> token ids -> back to text):")
for prompt, answer in [("3+4=", "7"), ("6*7=", "42"), ("9*9=", "81")]:
    text = tok.training_text(prompt, answer)
    ids = tok.encode_padded(text)
    print(f"  {text:<8} -> {ids} -> {tok.decode(ids)}")
    assert tok.decode(tok.encode(text)) == text

print(f"\nTotal problems: {len(problems)}")
print(f"  Used for training: {len(train)}")
print(f"  Hidden (held out): {len(held_out)}")
for op, name in [("+", "addition"), ("*", "multiplication")]:
    hidden = [p + a for p, a in held_out if p[1] == op]
    print(f"  Hidden {name}: {', '.join(hidden)}")
