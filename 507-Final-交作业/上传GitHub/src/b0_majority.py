"""Floor: always predict the larger training class."""
from common import data, folds, save

d = data()
for k, tr, dv, te in folds(d):
    t = d.iloc[te].copy()
    t["p"] = d.label_id.iloc[tr].mean()
    save("b0_majority", t, k)
