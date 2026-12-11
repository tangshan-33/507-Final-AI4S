"""Openness language profile: differential language analysis of Schwartz et al. 2013 (PLOS ONE), on 294 authors.
1-3grams (Potts-style tweet tokenizer, PMI-filtered phrases), Anscombe relative frequency, OLS on the continuous
openness score adjusted for gender and age group; word clouds sized by |beta|, shaded by how many authors use it."""
import os, re
from collections import Counter
import numpy as np, pandas as pd
from nltk.tokenize import TweetTokenizer
from nltk.tokenize.casual import EMOTICON_RE
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from wordcloud import WordCloud

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repo root
O, F = f"{R}/results/language", f"{R}/figures"
os.makedirs(O, exist_ok=True)
MIN = .05  # feature used by >= 5% of authors (paper: 1% of ~75k users; too sparse for 294)
K = 40     # words per cloud

d = pd.concat([pd.read_parquet(f"{R}/data/{s}.parquet") for s in ("train", "dev", "test")], ignore_index=True)
a = d.groupby("author_id").agg(open=("open", "first"), gender=("gender", "first"), age=("age_group", "first"),
                               n=("text", "size"))
print(len(d), "chunks", len(a), "authors", a.gender.value_counts().to_dict(), a.age.value_counts().to_dict())
print("open: %d distinct, median %.3f, authors at median %d" % (a.open.nunique(), a.open.median(),
                                                                 (a.open == a.open.median()).sum()))
for t in d.text.iloc[:2]:
    print(repr(t[:300]))

# 1. n-gram counts per author; a phrase never spans dropped punctuation
tk = TweetTokenizer(preserve_case=False, reduce_len=True)
ok = lambda t: bool(re.search(r"\w", t) or EMOTICON_RE.fullmatch(t))
cnt = {u: Counter() for u in a.index}
for t, u in zip(d.text, d.author_id):
    w = tk.tokenize(t)
    g = [ok(x) for x in w]
    for n in (1, 2, 3):
        cnt[u].update(" ".join(w[i:i + n]) for i in range(len(w) - n + 1) if all(g[i:i + n]))
G = sum(cnt.values(), Counter())
N = Counter()
for k, v in G.items():
    N[k.count(" ") + 1] += v
print("top tokens", [k for k, _ in G.most_common(60) if " " not in k][:40])

# 2. keep phrases with pmi > 2 * length (natural log), features used by >= MIN of authors
def pmi(k):
    w = k.split(" ")
    return np.log(G[k] / N[len(w)]) - sum(np.log(G[x] / N[1]) for x in w)

df = Counter(k for c in cnt.values() for k in c)
V = [k for k, v in df.items() if v >= MIN * len(a) and (" " not in k or pmi(k) > 2 * (k.count(" ") + 1))]
tot = np.array([sum(cnt[u].values()) for u in a.index], float)
X = np.array([[cnt[u][k] for k in V] for u in a.index], float) / tot[:, None]
X = 2 * np.sqrt(X + 3 / 8)  # Anscombe
print(len(V), "features", Counter(k.count(" ") + 1 for k in V))

# 3. OLS beta of each standardized feature on standardized openness, adjusted for gender + age (Frisch-Waugh)
C = pd.get_dummies(a[["gender", "age"]], drop_first=True).astype(float).values
C = np.column_stack([np.ones(len(a)), C])
M = np.eye(len(a)) - C @ np.linalg.pinv(C)
z = lambda v: (v - v.mean(0)) / v.std(0)


def ols(X):
    rx, ry = M @ z(X), M @ z(a.open.values)
    ss = (rx ** 2).sum(0)
    b = rx.T @ ry / ss
    dfree = len(a) - C.shape[1] - 1
    se = np.sqrt(((ry[:, None] - rx * b) ** 2).sum(0) / dfree / ss)
    return b, 2 * stats.t.sf(np.abs(b / se), dfree)


b, p = ols(X)
r = pd.DataFrame(dict(feature=V, n=[k.count(" ") + 1 for k in V], authors=[df[k] for k in V],
                      share=[df[k] / len(a) for k in V], beta=b, p=p, q=stats.false_discovery_control(p)))
r = r.sort_values("beta", ascending=False).reset_index(drop=True)
r.round(5).to_csv(f"{O}/dla.tsv", sep="\t", index=False)
print("q<.05: %d  bonferroni p<.05: %d  p<.001: %d  of %d" % ((r.q < .05).sum(), (r.p < .05 / len(r)).sum(),
                                                               (r.p < .001).sum(), len(r)))
print(r.head(25).round(4).to_string(), "\n", r.tail(25).round(4).to_string())

# 4. cues reported by Schwartz 2013 (words) and Mairesse 2007 (long words, articles), same adjustment
L = ["music", "art", "writing", "dream", "universe", "soul", "2day", "ur", "every 1", "school", "work", "home",
     "you", "the", "a", "an", "i"]
print(r[r.feature.isin(L)].round(4).to_string())
wd = [[x for x in tk.tokenize(" ".join(d.text[d.author_id == u])) if x.isalpha()] for u in a.index]
S = np.array([[np.mean([len(x) > 6 for x in w]), np.mean([x in ("a", "an", "the") for x in w])] for w in wd])
b2, p2 = ols(S)
pd.DataFrame(dict(cue=["words > 6 letters", "articles"], beta=b2, p=p2)).round(5).to_csv(
    f"{O}/cues.tsv", sep="\t", index=False)
print("long words beta %.3f p %.4f; articles beta %.3f p %.4f" % (b2[0], p2[0], b2[1], p2[1]))

# 5. word clouds: size = |beta|, darker = used by more authors; display drops single letters and
#    punctuation-only tokens (e.g. "): via" left by anonymized links); dla.tsv keeps every feature
plt.rcParams.update({"font.size": 11, "svg.fonttype": "none"})
fig, ax = plt.subplots(1, 2, figsize=(14, 5.4))
rr = r[r.feature.map(lambda k: k.isascii() and all(len(w) > 1 and re.search("[a-z]", w) for w in k.split()))]
for i, (s, hue, title) in enumerate(((rr.head(K), "#257de0", "Higher openness"),
                                     (rr.tail(K), "#f47230", "Lower openness"))):
    lab = dict(zip(s.feature.str.replace(" ", "_"), s.share))
    rgb, lo, hi = np.array(to_rgb(hue)), s.share.min(), s.share.max()

    def col(w, **_):
        f = .45 + .55 * (np.log(lab[w]) - np.log(lo)) / (np.log(hi) - np.log(lo) + 1e-9)
        c = 1 - f * (1 - rgb * .85)
        return "rgb(%d,%d,%d)" % tuple((255 * c).astype(int))

    wc = WordCloud(width=900, height=640, background_color="white", relative_scaling=1, prefer_horizontal=1,
                   max_font_size=120, min_font_size=18, margin=4, random_state=0, color_func=col)
    wc.generate_from_frequencies(dict(zip(s.feature.str.replace(" ", "_"), s.beta.abs())))
    ax[i].imshow(wc, interpolation="bilinear")
    ax[i].set_axis_off()
    ax[i].set_title(title, fontsize=13, color=hue, fontweight="bold")
fig.tight_layout()
for e in ("png", "svg"):
    fig.savefig(f"{F}/openness_words.{e}", dpi=200, bbox_inches="tight")

# 6. real snippets: for top words on each side, a passage from an author at that end of the scale
ex = []
for s, sgn in ((r.head(8), 1), (r.tail(8), -1)):
    for k in s.feature:
        rx = re.compile(r"(?<!\w)" + re.escape(k) + r"(?!\w)", re.I)
        for u in (a.open * sgn).sort_values(ascending=False).index:
            m = next((m for t in d.text[d.author_id == u] for m in [rx.search(t)] if m), None)
            if m:
                t = m.string
                ex.append(dict(side="high" if sgn > 0 else "low", feature=k, open=a.open[u],
                               snippet=t[max(0, m.start() - 70):m.end() + 70].replace("\n", " ")))
                break
pd.DataFrame(ex).to_csv(f"{O}/examples.tsv", sep="\t", index=False)
print(pd.DataFrame(ex).to_string())
