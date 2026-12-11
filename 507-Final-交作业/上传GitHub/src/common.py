"""Shared data, author-grouped 5-fold CV, dev-tuned heads, frozen embeddings and scoring."""
import json, os
import numpy as np, pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.utils.class_weight import compute_sample_weight

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repo root
OUT = f"{R}/results/cv5"
MAXLEN = 256  # same truncation for every neural model
K = 5


def load(s):
    d = pd.read_parquet(f"{R}/data/{s}.parquet")
    return d[["text", "label_id", "author_id"]].reset_index(drop=True)


def data():
    """All 2736 chunks / 294 authors pooled; original splits ignored."""
    return pd.concat([load(s) for s in ("train", "dev", "test")], ignore_index=True)


def folds(d):
    """Yield (k, tr, dv, te): outer 5-fold by author, stratified by label; dev = 1/6 of training authors."""
    o = StratifiedGroupKFold(K, shuffle=True, random_state=0)
    for k, (a, t) in enumerate(o.split(d, d.label_id, d.author_id)):
        i = StratifiedGroupKFold(6, shuffle=True, random_state=k)
        x, v = next(i.split(a, d.label_id.iloc[a], d.author_id.iloc[a]))
        yield k, a[x], a[v], t


def score(y, p):
    q = (p >= .5).astype(int)
    return dict(acc=accuracy_score(y, q), f1=f1_score(y, q, average="macro"),
                auc=roc_auc_score(y, p))


def both(d):
    g = d.groupby("author_id").agg(y=("label_id", "first"), p=("p", "mean"))
    return dict(chunk=score(d.label_id.values, d.p.values), author=score(g.y.values, g.p.values))


def save(tag, d, k):
    """d: held-out fold frame with column p = P(open). Author level = mean p over chunks."""
    o = f"{OUT}/{tag}"
    os.makedirs(o, exist_ok=True)
    d.drop(columns="text").to_csv(f"{o}/fold{k}.csv", index=False)
    m = both(d)
    json.dump(m, open(f"{o}/fold{k}.json", "w"), indent=1)
    print(tag, k, json.dumps(m), flush=True)


def fit(Xa, ya, Xb, yb, head="lr", seed=0):
    """Class-balanced lr or one-hidden-layer mlp; regularization picked on dev macro-F1."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    w, best = compute_sample_weight("balanced", ya), None
    for c in [1e-3, 1e-2, 1e-1, 1, 10, 100]:
        if head == "lr":
            m = LogisticRegression(C=c, max_iter=5000, class_weight="balanced").fit(Xa, ya)
        else:
            m = MLPClassifier((256,), alpha=1 / c, max_iter=300, random_state=seed).fit(Xa, ya, sample_weight=w)
        f = f1_score(yb, m.predict(Xb), average="macro")
        if best is None or f > best[0]:
            best = (f, c, m)
    print("dev f1 %.4f C=%g" % best[:2], flush=True)
    return best[2]


def emb(name):
    """Attention-masked mean of last hidden states for all chunks, cached per model."""
    f = f"{R}/cache/{name}_all_{MAXLEN}.npy"
    if os.path.exists(f):
        return np.load(f)
    import torch
    from transformers import AutoTokenizer, AutoModel
    dv = "cuda" if torch.cuda.is_available() else "cpu"
    tk = AutoTokenizer.from_pretrained(f"{R}/models/{name}")
    m = AutoModel.from_pretrained(f"{R}/models/{name}").to(dv).eval()
    t, out = data().text.tolist(), []
    with torch.no_grad():
        for i in range(0, len(t), 64):
            b = tk(t[i:i + 64], padding=True, truncation=True, max_length=MAXLEN,
                   return_tensors="pt").to(dv)
            h, w = m(**b).last_hidden_state, b["attention_mask"].unsqueeze(-1).float()
            out.append(((h * w).sum(1) / w.sum(1)).cpu().numpy())
    x = np.concatenate(out)
    os.makedirs(f"{R}/cache", exist_ok=True)
    np.save(f, x)
    return x


def frozen(tag, name, head="lr"):
    """Frozen encoder -> standardized embedding -> head, per fold."""
    from sklearn.preprocessing import StandardScaler
    d, X = data(), emb(name)
    y = d.label_id.values
    for k, tr, dv, te in folds(d):
        z = StandardScaler().fit(X[tr])
        m = fit(z.transform(X[tr]), y[tr], z.transform(X[dv]), y[dv], head, k)
        t = d.iloc[te].copy()
        t["p"] = m.predict_proba(z.transform(X[te]))[:, 1]
        save(f"{tag}_{head}", t, k)


def finetune(tag, name, head, k, lrs=(2e-5, 5e-5), E=8, B=16):
    """Fine-tune encoder + head (lr: linear, mlp: 256 hidden) on fold k with mean pooling and class-weighted CE.
    Each learning rate trains E epochs from the same pretrained start; best (lr, epoch) by dev macro-F1."""
    import torch
    from torch import nn
    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup
    dv = "cuda"
    tk = AutoTokenizer.from_pretrained(f"{R}/models/{name}")
    d = data()
    _, tr, va, te = [f for f in folds(d) if f[0] == k][0]
    a, b, t = d.iloc[tr], d.iloc[va], d.iloc[te].copy()
    y = torch.tensor(a.label_id.values, device=dv)
    loss = nn.CrossEntropyLoss(weight=(len(y) / (2 * torch.bincount(y, minlength=2))).float())

    def build():
        enc = AutoModel.from_pretrained(f"{R}/models/{name}").to(dv)
        h = enc.config.hidden_size
        hd = (nn.Sequential(nn.Dropout(.1), nn.Linear(h, 2)) if head == "lr" else
              nn.Sequential(nn.Dropout(.1), nn.Linear(h, 256), nn.ReLU(), nn.Dropout(.1), nn.Linear(256, 2))).to(dv)
        return enc, hd

    def fwd(enc, hd, x, i):
        z = tk(x.text.iloc[i].tolist(), padding=True, truncation=True, max_length=MAXLEN,
               return_tensors="pt").to(dv)
        s, w = enc(**z).last_hidden_state, z["attention_mask"].unsqueeze(-1).float()
        return hd((s * w).sum(1) / w.sum(1))

    def prob(enc, hd, x):
        enc.eval(); hd.eval(); out = []
        with torch.no_grad():
            for i in DataLoader(range(len(x)), batch_size=64):
                out.append(fwd(enc, hd, x, i.tolist()).softmax(-1)[:, 1].float().cpu())
        return torch.cat(out).numpy()

    def cpu(m):
        return {n: v.detach().cpu().clone() for n, v in m.state_dict().items()}

    best = dict(f=-1)
    for lr in lrs:
        torch.manual_seed(k); np.random.seed(k)  # same init and batch order for every lr
        enc, hd = build()
        dl = DataLoader(range(len(a)), batch_size=B, shuffle=True)
        ps = list(enc.parameters()) + list(hd.parameters())
        opt = torch.optim.AdamW(ps, lr=lr, weight_decay=.01)
        n = E * len(dl)
        sch = get_linear_schedule_with_warmup(opt, int(.1 * n), n)
        for e in range(1, E + 1):
            enc.train(); hd.train()
            for i in dl:
                i = i.tolist()
                loss(fwd(enc, hd, a, i), y[i]).backward()
                torch.nn.utils.clip_grad_norm_(ps, 1.)
                opt.step(); sch.step(); opt.zero_grad()
            f = f1_score(b.label_id, (prob(enc, hd, b) >= .5).astype(int), average="macro")
            print(f"{tag} fold {k} lr {lr:g} epoch {e} dev f1 {f:.4f}", flush=True)
            if f > best["f"]:
                best = dict(f=f, lr=lr, epoch=e, enc=cpu(enc), hd=cpu(hd))
        del enc, hd, opt
        torch.cuda.empty_cache()
    enc, hd = build()
    enc.load_state_dict(best["enc"]); hd.load_state_dict(best["hd"])
    print(f"{tag} fold {k} best lr {best['lr']:g} epoch {best['epoch']} dev f1 {best['f']:.4f}", flush=True)
    t["p"] = prob(enc, hd, t)
    save(tag, t, k)
    json.dump(dict(lr=best["lr"], epoch=best["epoch"], dev_f1=best["f"], epochs=E, lrs=list(lrs)),
              open(f"{OUT}/{tag}/fold{k}_select.json", "w"), indent=1)


def run(tag, name, argv):
    """argv[1]: lr|mlp -> frozen, all folds; ft_lr|ft_mlp + argv[2]=fold -> fine-tune that fold."""
    h = argv[1] if len(argv) > 1 else "lr"
    if h.startswith("ft_"):
        finetune(f"{tag}_ft_{h[3:]}", name, h[3:], int(argv[2]))
    else:
        frozen(f"{tag}_frozen", name, h)
