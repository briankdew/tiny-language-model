"""Stage 6: Voting (an "ensemble" of models).

Three models are trained separately, each starting from different random numbers and
seeing its lessons in a different random order. They learn the same counting rules, but
each one tends to slip in different, rare places. For every question, each model writes
its own work; the answer most of them reach wins.

If all three disagree, we go with the model that was most sure of itself (the one whose
least-sure character was highest), and say so.
"""
from collections import Counter

from .generate import generate


def vote(models, prompt):
    """Return dict: answer, how it was decided, and each model's (answer, work, lowest confidence)."""
    each = [generate(m, prompt) for m in models]
    counts = Counter(ans for ans, _, _ in each)
    best, n = counts.most_common(1)[0]
    if n > len(models) // 2:
        how = "unanimous" if n == len(models) else f"{n} of {len(models)} agreed"
    else:
        best = max(each, key=lambda e: e[2])[0]
        how = "no majority; went with the most confident model"
    return dict(answer=best, how=how, each=each)


def evaluate_vote(models, problems):
    results = []
    for prompt, answer in problems:
        v = vote(models, prompt)
        results.append(dict(prompt=prompt, answer=answer, got=v["answer"], ok=(v["answer"] == answer),
                            how=v["how"], each=[dict(got=a, ok=(a == answer), lowest_confidence=c)
                                                for a, _, c in v["each"]]))
    return results


def combine(per_model_results):
    """Vote using results already produced by generate.evaluate() for each model (same problem order)."""
    combined = []
    for rows in zip(*per_model_results):
        counts = Counter(r["got"] for r in rows)
        best, n = counts.most_common(1)[0]
        if n > len(rows) // 2:
            how = "unanimous" if n == len(rows) else f"{n} of {len(rows)} agreed"
        else:
            best = max(rows, key=lambda r: r["lowest_confidence"])["got"]
            how = "no majority; went with the most confident model"
        first = rows[0]
        combined.append(dict(prompt=first["prompt"], answer=first["answer"], got=best,
                             ok=(best == first["answer"]), how=how,
                             each=[dict(got=r["got"], ok=r["ok"], lowest_confidence=r["lowest_confidence"])
                                   for r in rows]))
    return combined
