"""Authors the models get wrong together: Openness score, other traits, demographics, style and words."""
import os, re
from collections import Counter
import numpy as np, pandas as pd
from nltk.tokenize import TweetTokenizer
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from common import R, OUT

O, F = f"{R}/results/hard", f"{R}/figures"
os.makedirs(O, exist_ok=True)
M = ["b1_tfidf_word", "b2_tfidf_char"] + [f"{e}_{s}_{h}" for e in ("b3_minilm_base", "b4_minilm_st", "b5_bert")
                                          for s in ("frozen", "ft") for h in ("lr", "mlp")]
V3 = ["b2_tfidf_char", "b4_minilm_st_frozen_mlp", "b5_bert_ft_lr"]  # the three models of the Venn figure
TR = dict(open="Openness score", extroverted="Extraversion", agreeable="Agreeableness",
          conscientious="Conscientiousness", stable="Emotional stability")
ES = {"pero", "con", "por", "que", "los", "las", "una", "para", "del", "el", "muy", "como", "esta", "está", "más"}
YOU = {"you", "your", "yours", "yourself", "you're", "you've", "you'll", "you'd"}
ME = {"i", "me", "my", "mine", "myself", "i'm", "i've", "i'll", "i'd"}

# 1. one row per author: label, traits, demographics, out-of-fold P(open) of the 14 models
d = pd.concat([pd.read_parquet(f"{R}/data/{s}.parquet") for s in ("train", "dev", "test")], ignore_index=True)
a = d.groupby("author_id").agg(y=("label_id", "first"), gender=("gender", "first"), age=("age_group", "first"),
                               chunks=("text", "size"), **{t: (t, "first") for t in TR})
P = pd.DataFrame({m: pd.concat([pd.read_csv(f"{OUT}/{m}/fold{k}.csv") for k in range(5)])
                 .groupby("author_id").p.mean() for m in M}).loc[a.index]
ok = (P >= .5).astype(int).eq(a.y, axis=0)
a["wrong14"], a["p14"] = (~ok).sum(1), P.mean(1)
a["grp"] = np.select([ok[V3].all(1), (~ok[V3]).all(1)], ["easy", "hard"], "mixed")
print(pd.crosstab([a.y, a.grp], a.wrong14).to_string())
print(pd.crosstab([a.y, a.open], a.grp, margins=True).to_string())

# 2. style per author (tweet tokenizer over all chunks); marker words = DLA features with FDR q < .05
L = pd.read_csv(f"{R}/results/language/dla.tsv", sep="\t")
HI, LO = set(L.feature[(L.q < .05) & (L.beta > 0)]), set(L.feature[(L.q < .05) & (L.beta < 0)])
tk = TweetTokenizer(reduce_len=True)
cnt, S = {}, []
for u in a.index:
    w = [x for t in d.text[d.author_id == u] for x in tk.tokenize(t)]
    lw = [x.lower() for x in w if re.search(r"[^\W\d_]", x)]  # tokens with a letter
    g = Counter(" ".join(lw[i:i + n]) for n in (1, 2, 3) for i in range(len(lw) - n + 1))
    cnt[u] = g
    al, n = [x for x in lw if x.isalpha()], max(len(lw), 1)
    S.append(dict(words_per_chunk=len(lw) / a.chunks[u], you=sum(x in YOU for x in lw) / n,
                  me=sum(x in ME for x in lw) / n, spanish=sum(x in ES for x in lw) / n,
                  long=np.mean([len(x) > 6 for x in al]), article=np.mean([x in ("a", "an", "the") for x in al]),
                  hi_words=sum(g[k] for k in HI) / n, lo_words=sum(g[k] for k in LO) / n,
                  hashtag=sum(x.startswith("#") for x in w) / n, rt=sum(x.lower() == "rt" for x in w) / n,
                  exclaim=sum(x == "!" for x in w) / n))
a = a.join(pd.DataFrame(S, index=a.index))
a.round(5).to_csv(f"{O}/authors.tsv", sep="\t")
print(a[a.grp == "hard"].sort_values(["y", "open"])[["y", "open", "gender", "age", "wrong14", "p14", "you", "hi_words",
                                                    "lo_words", "spanish", "long"]].round(3).to_string())

# 3. hard vs easy within each true class (Mann-Whitney U on authors; gender/age by Fisher / chi-square)
X = list(TR) + ["chunks", "words_per_chunk", "you", "me", "hi_words", "lo_words", "spanish", "long", "article",
                "hashtag", "rt", "exclaim", "p14"]
rows = []
for y, nm in ((0, "low"), (1, "high")):
    h, e = a[(a.y == y) & (a.grp == "hard")], a[(a.y == y) & (a.grp == "easy")]
    for x in X:
        rows.append(dict(cls=nm, var=x, n_hard=len(h), n_easy=len(e), med_hard=h[x].median(), med_easy=e[x].median(),
                         mean_hard=h[x].mean(), mean_easy=e[x].mean(), p=stats.mannwhitneyu(h[x], e[x]).pvalue))
    for c in ("gender", "age"):
        t = pd.crosstab(a[a.y == y].grp, a[a.y == y][c]).loc[["easy", "hard"]]
        t = t.loc[:, t.sum() > 0]
        p = stats.fisher_exact(t.values)[1] if t.shape == (2, 2) else stats.chi2_contingency(t.values)[1]
        rows.append(dict(cls=nm, var=c, n_hard=len(h), n_easy=len(e), med_hard=str(t.loc["hard"].to_dict()),
                         med_easy=str(t.loc["easy"].to_dict()), p=p))
    o = [[(g.age == "50-XX").sum(), (g.age != "50-XX").sum()] for g in (h, e)]
    rows.append(dict(cls=nm, var="age 50+ (Fisher)", n_hard=len(h), n_easy=len(e), med_hard=o[0][0], med_easy=o[1][0],
                     p=stats.fisher_exact(o)[1]))
C = pd.DataFrame(rows)
C.to_csv(f"{O}/compare.tsv", sep="\t", index=False)
print(C.round(4).to_string())

# 4. do predictions follow Openness or other traits? Spearman r and joint OLS (standardized) of mean P(open)
z = lambda v: (v - v.mean()) / v.std()
B = np.linalg.lstsq(np.column_stack([np.ones(len(a))] + [z(a[t]) for t in TR]), z(a.p14), rcond=None)[0][1:]
T = pd.DataFrame(dict(trait=list(TR), spearman=[stats.spearmanr(a.p14, a[t])[0] for t in TR],
                      p=[stats.spearmanr(a.p14, a[t])[1] for t in TR], ols_beta=B))
T.round(4).to_csv(f"{O}/traits.tsv", sep="\t", index=False)
print(T.round(4).to_string())
print("trait intercorrelations (spearman)\n", a[list(TR)].corr("spearman").round(3).to_string())

# 5. words that set hard low-Openness authors apart from easy ones (Anscombe rel. freq., Cohen's d, MWU, BH)
lo = a[(a.y == 0) & (a.grp != "mixed")]
df = Counter(k for u in lo.index for k in cnt[u])
V = [k for k, v in df.items() if v >= 5]
tot = np.array([sum(v for k, v in cnt[u].items() if " " not in k) for u in lo.index], float)
Z = 2 * np.sqrt(np.array([[cnt[u][k] for k in V] for u in lo.index], float) / tot[:, None] + 3 / 8)
hd = (lo.grp == "hard").values
m1, m0 = Z[hd].mean(0), Z[~hd].mean(0)
sd = np.sqrt(((hd.sum() - 1) * Z[hd].var(0, ddof=1) + ((~hd).sum() - 1) * Z[~hd].var(0, ddof=1)) / (len(hd) - 2))
pw = np.array([stats.mannwhitneyu(Z[hd, j], Z[~hd, j]).pvalue for j in range(len(V))])
W = pd.DataFrame(dict(feature=V, d=(m1 - m0) / np.where(sd > 0, sd, np.nan), p=pw, q=stats.false_discovery_control(pw),
                      hard_users=[(Z[hd, j] > 2 * np.sqrt(3 / 8) + 1e-12).sum() for j in range(len(V))],
                      easy_users=[(Z[~hd, j] > 2 * np.sqrt(3 / 8) + 1e-12).sum() for j in range(len(V))]))
W = W.sort_values("d", ascending=False)
W.round(5).to_csv(f"{O}/words_low.tsv", sep="\t", index=False)
print("low-Openness: %d hard vs %d easy authors, %d features, q<.05: %d" % (hd.sum(), (~hd).sum(), len(V),
                                                                           (W.q < .05).sum()))
print("over-used by hard (>=4 hard users)\n", W[W.hard_users >= 4].head(25).round(3).to_string())
print("over-used by easy (>=10 easy users)\n", W[W.easy_users >= 10].tail(25).round(3).to_string())

# 6. figure: A authors per Openness score by model agreement; B low-Openness hard vs easy (SD units)
C3 = dict(easy="#257de0", mixed="#9e9e9e", hard="#f47230")
LAB = dict(easy="Correct for all three models", mixed="Correct for one or two", hard="Wrong for all three models")
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "svg.fonttype": "none",
                     "axes.edgecolor": "#999999"})
fig, ax = plt.subplots(1, 2, figsize=(12, 5.2), gridspec_kw=dict(width_ratios=[1, 1.15]))
s = sorted(a.open.unique())
xs, bot = np.arange(len(s)), np.zeros(len(s))
for g in ("easy", "mixed", "hard"):
    v = np.array([((a.open == o) & (a.grp == g)).sum() for o in s])
    ax[0].bar(xs, v, .7, bottom=bot, color=C3[g], edgecolor="white", linewidth=2, label=LAB[g])
    bot += v
for x, n in zip(xs, bot):
    ax[0].text(x, n + 1.5, str(int(n)), ha="center", va="bottom", fontsize=9, color="#191919")
k = sum(o < a.open.median() for o in s) - .5
ax[0].axvline(k, color="#666666", ls="--", lw=1)
ax[0].set_ylim(0, bot.max() * 1.18)
ax[0].text(k - .1, bot.max() * 1.15, "low", ha="right", va="top", color="#666666")
ax[0].text(k + .1, bot.max() * 1.15, "high", ha="left", va="top", color="#666666")
ax[0].set_xticks(xs, [f"{o:g}" for o in s])
ax[0].set_xlabel("Self-reported Openness score (BFI-10)")
ax[0].set_ylabel("Authors")
ax[0].set_title("A   Errors by Openness score", loc="left", fontsize=11)
ax[0].grid(axis="y", color="#eeeeee", lw=.8)
ax[0].set_axisbelow(True)
ax[0].legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, -.12), ncol=2, fontsize=9)
ROWS = [("Self-reported traits",)] + [(t, n) for t, n in TR.items()] + [("Language",)] + [
    ("hi_words", "High-Openness marker words"), ("lo_words", "Low-Openness marker words"),
    ("you", "Second-person words"), ("me", "First-person words"), ("spanish", "Spanish function words"),
    ("long", "Long words (> 6 letters)"), ("hashtag", "Hashtags"), ("rt", "Retweet marks (RT)")]
yy = np.arange(len(ROWS))[::-1].astype(float)
G = dict(eh=a[(a.y == 1) & (a.grp == "easy")], el=a[(a.y == 0) & (a.grp == "easy")], hl=a[(a.y == 0) & (a.grp == "hard")])
for y0, r in zip(yy, ROWS):
    if len(r) == 1:
        ax[1].axhline(y0 + .5, color="#e0e0e0", lw=1) if y0 != yy[0] else None
        continue
    zz = z(a[r[0]])
    e, h, ref = zz[G["el"].index].mean(), zz[G["hl"].index].mean(), zz[G["eh"].index].mean()
    ax[1].plot([e, h], [y0, y0], color="#cccccc", lw=2, zorder=1)
    ax[1].plot(ref, y0, marker="|", ms=14, mew=2, color="#666666", ls="", zorder=2)
    ax[1].plot(e, y0, "o", ms=8, color=C3["easy"], mec="white", mew=1.5, zorder=3)
    ax[1].plot(h, y0, "o", ms=8, color=C3["hard"], mec="white", mew=1.5, zorder=3)
ax[1].axvline(0, color="#999999", lw=.8)
ax[1].set_yticks(yy, [r[1] if len(r) == 2 else r[0] for r in ROWS])
for t, r in zip(ax[1].get_yticklabels(), ROWS):
    t.set_fontweight("bold" if len(r) == 1 else "normal")
ax[1].tick_params(axis="y", length=0)
ax[1].set_ylim(yy.min() - .6, yy.max() + .6)
ax[1].set_xlabel("Mean, in standard deviations of all 294 authors")
ax[1].set_title("B   Low-Openness authors: misread vs. read correctly", loc="left", fontsize=11)
ax[1].grid(axis="x", color="#eeeeee", lw=.8)
ax[1].set_axisbelow(True)
h = [Line2D([], [], marker="o", ls="", ms=8, color=C3["hard"], label=f"Low, wrong for all three (n = {len(G['hl'])})"),
     Line2D([], [], marker="o", ls="", ms=8, color=C3["easy"], label=f"Low, correct for all three (n = {len(G['el'])})"),
     Line2D([], [], marker="|", ls="", ms=12, mew=2, color="#666666", label=f"High, correct for all three (n = {len(G['eh'])})")]
ax[1].legend(handles=h, frameon=False, loc="upper center", bbox_to_anchor=(.35, -.1), ncol=2, fontsize=9)
fig.tight_layout()
for e in ("png", "svg"):
    fig.savefig(f"{F}/hard_authors.{e}", dpi=200, bbox_inches="tight")
