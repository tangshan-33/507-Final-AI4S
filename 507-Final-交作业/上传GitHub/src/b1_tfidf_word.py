"""Word TF-IDF (vocabulary) + linear head.
Vectorizer as in Hofmann et al. 2025 rl-profiler model/baseline.py; Ridge swapped for dev-tuned balanced LR."""
from sklearn.feature_extraction.text import TfidfVectorizer
from common import data, folds, fit, save

d = data()
for k, tr, dv, te in folds(d):
    a, b, t = d.iloc[tr], d.iloc[dv], d.iloc[te].copy()
    v = TfidfVectorizer(analyzer="word", ngram_range=(1, 1))
    m = fit(v.fit_transform(a.text), a.label_id, v.transform(b.text), b.label_id)
    t["p"] = m.predict_proba(v.transform(t.text))[:, 1]
    save("b1_tfidf_word", t, k)
