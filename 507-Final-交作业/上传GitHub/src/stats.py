"""Fold check: authors/chunks/label balance per fold, no author overlap, every chunk held out once."""
import numpy as np
from common import data, folds

d = data()
print(f"all: {len(d)} chunks, {d.author_id.nunique()} authors, open={d.label_id.mean():.3f}")
seen = np.zeros(len(d), int)
for k, tr, dv, te in folds(d):
    A = [set(d.author_id.iloc[i]) for i in (tr, dv, te)]
    assert not (A[0] & A[1] or A[0] & A[2] or A[1] & A[2]), "author overlap"
    seen[te] += 1
    print(f"fold {k}: train {len(A[0])}a/{len(tr)}c  dev {len(A[1])}a/{len(dv)}c  "
          f"test {len(A[2])}a/{len(te)}c  open(test)={d.label_id.iloc[te].mean():.3f}")
assert (seen == 1).all(), "each chunk must be held out exactly once"
print("folds OK")
