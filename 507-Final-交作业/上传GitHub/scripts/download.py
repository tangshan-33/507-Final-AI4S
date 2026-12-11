"""Download the dataset and the three encoders (pinned revisions) into data/ and models/. Args: [data] [models]."""
import os, shutil, sys
from huggingface_hub import hf_hub_download, snapshot_download

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = ("shunshao/PANPersonality-open", "7ffd61a48b8c4b18fd4fc768b5dc29198db1add8")
MODELS = {  # local name: repo, revision, weights
    "bert-base-uncased": ("google-bert/bert-base-uncased", "86b5e0934494bd15c9632b12f734a8a67f723594", "model.safetensors"),
    "MiniLM-L6-H384-uncased": ("nreimers/MiniLM-L6-H384-uncased", "3276f0fac9d818781d7a1327b3ff818fc4e643c0", "pytorch_model.bin"),
    "all-MiniLM-L6-v2": ("sentence-transformers/all-MiniLM-L6-v2", "1110a243fdf4706b3f48f1d95db1a4f5529b4d41", "model.safetensors"),
}

what = sys.argv[1:] or ["data", "models"]
if "data" in what:
    os.makedirs(f"{R}/data", exist_ok=True)
    for s in ("train", "dev", "test"):
        f = hf_hub_download(DATA[0], f"data/{s}-00000-of-00001.parquet", repo_type="dataset", revision=DATA[1])
        shutil.copy(f, f"{R}/data/{s}.parquet")
if "models" in what:
    for n, (repo, rev, w) in MODELS.items():
        snapshot_download(repo, revision=rev, local_dir=f"{R}/models/{n}",
                          allow_patterns=["config.json", "tokenizer*", "special_tokens_map.json", "vocab.txt", w])
print("done:", " ".join(what))
