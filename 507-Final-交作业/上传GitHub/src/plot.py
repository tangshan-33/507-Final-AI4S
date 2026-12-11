"""Figures from results/cv5: benchmark (fold points + mean±sd), author Venn, within-author consistency."""
import json, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib_venn import venn3
from matplotlib_venn.layout.venn3 import DefaultLayoutAlgorithm
from common import OUT, R

F, T = f"{R}/figures", f"{R}/results/figure_data"
for o in (F, T):
    os.makedirs(o, exist_ok=True)
C = dict(floor="#666666", trad="#257de0", frozen="#f47230", ft="#00b894")  # reference palette slots 1-3
SET = [("frozen_lr", "Frozen + linear", "frozen"), ("frozen_mlp", "Frozen + MLP", "frozen"),
       ("ft_lr", "Fine-tuned + linear", "ft"), ("ft_mlp", "Fine-tuned + MLP", "ft")]
ROWS = [("Baselines",), ("b0_majority", "Majority class", "floor"),
        ("b1_tfidf_word", "Word TF-IDF + linear", "trad"), ("b2_tfidf_char", "Char TF-IDF + linear", "trad")]
for e, nm in (("b3_minilm_base", "MiniLM general"), ("b4_minilm_st", "MiniLM sentence"), ("b5_bert", "BERT-base")):
    ROWS += [(nm,)] + [(f"{e}_{s}", lab, g) for s, lab, g in SET]
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "svg.fonttype": "none", "axes.edgecolor": "#999999"})


def folds(m):
    return [json.load(open(f"{OUT}/{m}/fold{k}.json")) for k in range(5)]


def oof(m):
    return pd.concat([pd.read_csv(f"{OUT}/{m}/fold{k}.csv") for k in range(5)], ignore_index=True)


def out(fig, n):
    for e in ("png", "svg"):
        fig.savefig(f"{F}/{n}.{e}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def mk(m):
    return "D" if m.endswith("_mlp") else "o"


def frame(a, rows, y, labels=True):
    """Row labels (group headers bold), separators above headers, recessive grid."""
    a.set_yticks(y)
    a.set_yticklabels([r[1] if len(r) == 3 else r[0] for r in rows] if labels else [])
    if labels:
        for t, r in zip(a.get_yticklabels(), rows):
            if len(r) == 1:
                t.set_fontweight("bold")
    for yy, r in zip(y[1:], rows[1:]):
        if len(r) == 1:
            a.axhline(yy + .5, color="#e0e0e0", lw=1)
    a.set_ylim(y.min() - .6, y.max() + .6)
    a.tick_params(axis="y", length=0)
    a.grid(axis="x", color="#eeeeee", lw=.8)
    a.set_axisbelow(True)


# 1. benchmark: 5 fold points + mean ± sd
fig, ax = plt.subplots(2, 2, figsize=(11, 12))
y = np.arange(len(ROWS))[::-1].astype(float)
for i, lv in enumerate(("chunk", "author")):
    for j, (mt, nm, lo) in enumerate((("f1", "Macro-F1", .3), ("auc", "AUC", .4))):
        a = ax[i, j]
        for yy, r in zip(y, ROWS):
            if len(r) == 1:
                continue
            m, _, g = r
            v = np.array([f[lv][mt] for f in folds(m)])
            a.scatter(v, yy + np.linspace(-.15, .15, 5), s=14, color=C[g], alpha=.4, marker=mk(m), linewidths=0)
            a.errorbar(v.mean(), yy, xerr=v.std(ddof=1), fmt=mk(m), ms=8, color=C[g], mec="white", mew=1.5,
                       elinewidth=2, capsize=0, zorder=3)
        frame(a, ROWS, y, labels=j == 0)
        a.set_xlim(lo, 1)
        a.set_title(f"{nm}, {lv} level", fontsize=11)
h = [Line2D([], [], marker="o", ls="", color=C[k], ms=8, label=l) for k, l in
     (("trad", "Traditional"), ("frozen", "Frozen encoder"), ("ft", "Fine-tuned encoder"), ("floor", "Majority class"))]
h.append(Line2D([], [], marker="D", ls="", color="#666666", mfc="white", ms=7, label="MLP head"))
fig.legend(handles=h, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(.55, 1.02))
fig.tight_layout()
out(fig, "benchmark_cv5")

# 2. Venn of authors predicted correctly (pooled out-of-fold, author mean P(open) >= .5)
V = [("b2_tfidf_char", "Char TF-IDF"), ("b4_minilm_st_frozen_mlp", "MiniLM sentence + MLP"),
     ("b5_bert_ft_lr", "BERT fine-tuned")]
A, S = None, []
for m, _ in V:
    g = oof(m).groupby("author_id").agg(y=("label_id", "first"), p=("p", "mean"))
    A = set(g.index) if A is None else A
    S.append(set(g.index[(g.p >= .5).astype(int) == g.y]))
fig, a = plt.subplots(figsize=(6.5, 5.5))
venn3(S, set_labels=[l for _, l in V], set_colors=(C["trad"], C["frozen"], C["ft"]), alpha=.45, ax=a,
      layout_algorithm=DefaultLayoutAlgorithm(fixed_subset_sizes=(1,) * 7))  # equal-area regions for readability
a.set_title(f"Authors predicted correctly (n = {len(A)})", fontsize=11)
out(fig, "venn_authors")
r = dict(n_authors=len(A), all_three=len(S[0] & S[1] & S[2]), none=len(A - (S[0] | S[1] | S[2])),
         union=len(S[0] | S[1] | S[2]))
r.update({f"correct_{m}": len(s) for (m, _), s in zip(V, S)})
r.update({f"only_{m}": len(s - set().union(*[t for t in S if t is not s])) for (m, _), s in zip(V, S)})
pd.Series(r).to_csv(f"{T}/venn_counts.tsv", sep="\t", header=False)

# 3. within-author consistency: share of an author's chunks in the majority predicted class (authors with >= 2 chunks)
CR = [r for r in ROWS if r[0] not in ("Baselines", "b0_majority")]
rows, ts = [], {}
for r in CR:
    if len(r) == 1:
        continue
    m = r[0]
    d = oof(m)
    d["q"] = (d.p >= .5).astype(int)
    t = d.groupby("author_id").agg(n=("q", "size"), f=("q", "mean"), y=("label_id", "first"), p=("p", "mean"))
    t = t[t.n >= 2]
    t["cons"] = np.maximum(t.f, 1 - t.f)
    t["ok"] = (t.p >= .5).astype(int) == t.y
    rows.append(dict(model=m, authors=len(t), mean=t.cons.mean(), median=t.cons.median(),
                     all_same=(t.cons == 1).mean(), mean_correct=t.cons[t.ok].mean(), mean_wrong=t.cons[~t.ok].mean()))
    t.to_csv(f"{T}/consistency_{m}.tsv", sep="\t")
    ts[m] = t
pd.DataFrame(rows).round(4).to_csv(f"{T}/consistency_summary.tsv", sep="\t", index=False)
fig, a = plt.subplots(figsize=(8, 8.5))
yy = np.arange(len(CR))[::-1].astype(float)
rng = np.random.default_rng(0)
for k, r in zip(yy, CR):
    if len(r) == 1:
        continue
    m, _, g = r
    t = ts[m]
    a.scatter(t.cons, k + rng.uniform(-.22, .22, len(t)), s=5, color=C[g], alpha=.25, linewidths=0)
    b = a.boxplot([t.cons], positions=[k], orientation="horizontal", widths=.55, patch_artist=True,
                  showfliers=False, medianprops=dict(color="#191919", lw=1.5), whiskerprops=dict(color="#999999"),
                  capprops=dict(color="#999999"))
    b["boxes"][0].set(facecolor=C[g], alpha=.35, edgecolor=C[g])
frame(a, CR, yy)
a.set_xlim(.45, 1.02)
a.set_xlabel("Share of an author's chunks in the majority predicted class")
a.set_title("Within-author consistency", fontsize=11)
out(fig, "consistency")
print(pd.read_csv(f"{T}/consistency_summary.tsv", sep="\t").to_string())
print(open(f"{T}/venn_counts.tsv").read())
