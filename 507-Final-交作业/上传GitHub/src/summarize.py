"""results/cv5/summary.tsv: mean, sd over 5 folds; plus pooled out-of-fold scores over all 294 authors."""
import glob, json, os
import pandas as pd
from common import OUT, both

rows, pool = [], []
for o in sorted(glob.glob(f"{OUT}/*/")):
    n = os.path.basename(o.rstrip("/"))
    for f in sorted(glob.glob(f"{o}fold[0-9].json")):
        rows += [dict(model=n, level=l, **v) for l, v in json.load(open(f)).items()]
    m = both(pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{o}fold*.csv"))]))
    pool += [dict(model=n, level=l, **v) for l, v in m.items()]
s = pd.DataFrame(rows).groupby(["level", "model"]).agg(["mean", "std", "count"]).round(4)
q = pd.DataFrame(pool).set_index(["level", "model"]).sort_index().round(4)
s.to_csv(f"{OUT}/summary.tsv", sep="\t")
q.to_csv(f"{OUT}/pooled.tsv", sep="\t")
print("== mean/sd over folds\n" + s.to_string() + "\n\n== pooled out-of-fold\n" + q.to_string())
