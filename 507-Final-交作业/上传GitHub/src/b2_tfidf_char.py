"""Character 2-5gram TF-IDF (writing style: spelling, punctuation, emoji) + linear head."""
from sklearn.feature_extraction.text import TfidfVectorizer
from common import data, folds, fit, save

d = data()
for k, tr, dv, te in folds(d):
    a, b, t = d.iloc[tr], d.iloc[dv], d.iloc[te].copy()
    v = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True, lowercase=False)
    m = fit(v.fit_transform(a.text), a.label_id, v.transform(b.text), b.label_id)
    t["p"] = m.predict_proba(v.transform(t.text))[:, 1]
    save("b2_tfidf_char", t, k)
