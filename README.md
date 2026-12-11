# Reading Openness to Experience from Tweets

**Author:** Tangshan Yue · **Course:** DATASCI 507, University of Michigan  
**Repository:** https://github.com/tangshan-33/507-Final-AI4S

The project is stored in [`507-Final-交作业/上传GitHub/`](507-Final-交作业/上传GitHub/).
All commands and file paths below refer to that project directory.

**Quick links:** [Python source](507-Final-交作业/上传GitHub/src/) ·
[Final report](507-Final-交作业/上传GitHub/report/openness_paper.pdf) ·
[Saved results](507-Final-交作业/上传GitHub/results.zip)

Code, results and report for a DATASCI 507 project that predicts high vs. low Openness to Experience from tweets.
We compare word and character TF-IDF with three encoders (a general MiniLM, the sentence-embedding model
all-MiniLM-L6-v2, and BERT-base), each frozen or fine-tuned with a linear or MLP head. Evaluation uses
author-grouped five-fold cross-validation. We also analyze which authors all models get wrong and which
words go with Openness (differential language analysis, Schwartz et al. 2013).

Report: [`report/openness_paper.pdf`](507-Final-交作业/上传GitHub/report/openness_paper.pdf) (LaTeX source in [`report/paper/`](507-Final-交作业/上传GitHub/report/paper/)).

## Data

[PANPersonality-open](https://huggingface.co/datasets/shunshao/PANPersonality-open): the English part of the
PAN 2015 author-profiling corpus. It has 294 Twitter users and 2,736 chunks of concatenated tweets, with
self-reported BFI-10 scores. We pool the provided splits and binarize Openness at the median: 197 high and 97 low authors.
`scripts/download.py` fetches the dataset and the three encoders at pinned revisions. The text is not stored in this repository.

## Results

Mean over five folds. At the author level, an author's score is the mean predicted P(high) over their chunks.
Full table with SDs and recalls: `results/cv5/summary.tsv`, `results/cv5/pooled.tsv` and Table I of the report.

| Representation | Head | Chunk macro-F1 | Author macro-F1 | Author AUC |
|---|---|---|---|---|
| Majority class | – | 0.401 | 0.401 | 0.500 |
| Word TF-IDF | linear | 0.732 | 0.816 | 0.902 |
| Character TF-IDF | linear | 0.758 | 0.777 | **0.921** |
| MiniLM general, frozen | MLP | 0.755 | 0.814 | 0.915 |
| MiniLM sentence, frozen | MLP | 0.711 | 0.805 | 0.895 |
| MiniLM sentence, fine-tuned | MLP | 0.746 | 0.799 | 0.900 |
| BERT-base, frozen | MLP | 0.771 | **0.843** | 0.911 |
| BERT-base, fine-tuned | linear | 0.770 | 0.822 | 0.914 |
| BERT-base, fine-tuned | MLP | **0.777** | 0.823 | 0.909 |

![benchmark](507-Final-交作业/上传GitHub/figures/benchmark_cv5.png)

## Setup

Use Python 3.12 and run commands from the project directory
(`507-Final-交作业/上传GitHub` inside this repository). Fine-tuning in the current
implementation requires an NVIDIA CUDA GPU; it does not support the Apple GPU (MPS).
Baselines, frozen feature extraction, and result analysis can run on CPU.

```bash
git clone https://github.com/tangshan-33/507-Final-AI4S.git
cd 507-Final-AI4S
cd "507-Final-交作业/上传GitHub"
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python scripts/unpack_results.py
mkdir -p logs
```

The commands above use a macOS/Linux shell. If you already downloaded the repository,
skip the clone step and enter `507-Final-交作业/上传GitHub` in your local copy. Model and dataset downloads
need internet access; training scripts then use the local copies.

Experiment outputs are bundled in `results.zip` to keep the repository easy to upload.
`python scripts/unpack_results.py` restores the full `results/` directory, including all
fold predictions and archived runs. It preserves existing result files.

## Inspect the saved results without training

The repository includes predictions for all 15 configurations. After installing the
dependencies, regenerate the summary tables and benchmark/error-overlap figures with:

```bash
python src/summarize.py
python src/plot.py
```

These two commands use the committed results and do not require the original dataset,
model downloads, or a GPU. They overwrite the corresponding generated tables and figures.

## Run the CPU baselines

```bash
python scripts/download.py data
python src/stats.py
python src/b0_majority.py
python src/b1_tfidf_word.py
python src/b2_tfidf_char.py
```

To run a frozen encoder, first download the models:

```bash
python scripts/download.py models
python src/b5_bert.py mlp
```

## Reproduce

For the full benchmark, download both the dataset and models, and verify CUDA is available:

```bash
python scripts/download.py
python -c "import torch; print('CUDA available:', torch.cuda.is_available())"
```

Run from the project directory. The Slurm scripts use the course account
(`-A bioinf504w26_class`), `class` QoS, and the `spgpu` / `standard` partitions;
adapt those settings to your cluster. Create `logs/` before submitting jobs.

```bash
sbatch scripts/run.sbatch                  # all 15 configurations -> results/cv5/, then summary + figures
sbatch scripts/run.sbatch ft               # fine-tuning only
sbatch scripts/plot.sbatch src/plot.py     # benchmark, Venn and consistency figures
sbatch scripts/plot.sbatch src/lang.py     # language analysis + word clouds
sbatch scripts/plot.sbatch src/hard.py     # authors missed by all three Venn models (run after lang.py)
```

Without Slurm, run the full benchmark on a CUDA machine with `bash scripts/run.sbatch`;
the `#SBATCH` lines are ignored, but the GPU requirement still applies. The default
Python executable is `.venv/bin/python`; set `PY` to override it.

For the additional language and hard-author analyses, use the following sequential commands
after data download (the provided predictions can be used):

```bash
python src/lang.py
python src/hard.py
```

Each model script can also be run alone. For example, `python src/b5_bert.py mlp` uses frozen BERT with an MLP head on all folds,
and `python src/b5_bert.py ft_lr 3` fine-tunes BERT with a linear head on fold 3.

Protocol (`src/common.py`): StratifiedGroupKFold by author (5 folds, seed 0). One sixth of each training split's authors
form a development set that selects the regularization strength, or the learning rate (2e-5, 5e-5) and epoch (≤ 8)
for fine-tuning. Training uses class-balanced weights, attention-masked mean pooling and at most 256 tokens. Each held-out fold is
scored once, and every chunk receives exactly one out-of-fold prediction (`results/cv5/<model>/fold*.csv`).

## Repository layout

```
├── src/
│   ├── common.py          data, author-grouped CV, heads, embeddings, fine-tuning, scoring
│   ├── stats.py           fold sanity check (no author overlap, each chunk held out once)
│   ├── b0_majority.py     majority class
│   ├── b1_tfidf_word.py   word TF-IDF + linear head
│   ├── b2_tfidf_char.py   character 2-5-gram TF-IDF + linear head
│   ├── b3_minilm_base.py  MiniLM-L6-H384-uncased   (frozen / fine-tuned, linear / MLP)
│   ├── b4_minilm_st.py    all-MiniLM-L6-v2         (same grid)
│   ├── b5_bert.py         bert-base-uncased         (same grid)
│   ├── summarize.py       results/cv5/summary.tsv, pooled.tsv
│   ├── plot.py            figures/benchmark_cv5, venn_authors, consistency
│   ├── lang.py            differential language analysis, figures/openness_words
│   └── hard.py            commonly misclassified authors, figures/hard_authors
├── scripts/
│   ├── download.py        dataset and encoders at pinned revisions
│   ├── run.sbatch         full benchmark (1 GPU)
│   └── plot.sbatch        CPU job for plot.py / lang.py / hard.py
├── results.zip            bundled experiment outputs (restore with scripts/unpack_results.py)
├── results/               created by the extraction step
│   ├── cv5/               out-of-fold predictions, per-fold metrics, fine-tuning choices, summaries
│   ├── figure_data/       tables behind the Venn and consistency figures
│   ├── language/          DLA coefficients (dla.tsv) and style cues (cues.tsv)
│   ├── hard/              per-author table, group comparisons, trait correlations, words
│   └── archive/           earlier runs, kept for reference only (not in the report)
├── figures/               PNG and SVG
├── report/                IEEE LaTeX source (paper/) and compiled PDF
├── requirements.txt
└── README.md
```

`data/`, `models/`, `cache/` (frozen embeddings) and `logs/` are created locally and not tracked.
`lang.py` also writes `results/language/examples.tsv` with tweet excerpts; it is not committed.

`results/archive/`: `fixed_split/` is the first run on the provided train/dev/test split without class weights.
`cv5_cls_pooler/` is BERT fine-tuned with the default [CLS] pooler. `cv5_ft_e4_lr2e-5/` is the first fine-tuning grid (lr 2e-5, 4 epochs).

## Build the report

The paper uses `\documentclass[conference]{IEEEtran}`. Its LaTeX source, bibliography,
template files, and figure assets are in `report/paper/`.
With a LaTeX distribution that includes `latexmk` and pdfLaTeX, run:

```bash
cd report/paper
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
cp main.pdf ../openness_paper.pdf
cd ../..
```

Alternatively, upload the contents of `report/paper/` to Overleaf and select `main.tex`
as the main document. The supplied PDF is five pages including references.

The compiled report includes the project repository URL and uses the IEEEtran default
figure and table spacing. Recheck the five-page limit after further edits.

## Data and interpretation

Raw tweet text and pretrained model weights are downloaded separately and are excluded
from Git. Dataset and model use remains subject to their upstream terms. Saved predictions
contain dataset author identifiers and labels; they are not anonymized aggregate metrics.
The reported results describe this corpus of 294 authors and should not be interpreted
as a validated assessment of individuals outside the study.
