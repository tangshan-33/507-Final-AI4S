#!/bin/bash
#SBATCH -J openness
#SBATCH -A bioinf504w26_class
#SBATCH --qos=class
#SBATCH -p spgpu
#SBATCH --gpus=1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 04:00:00
#SBATCH -o logs/%x_%j.out
# From the repo root: sbatch scripts/run.sbatch      full benchmark
#                     sbatch scripts/run.sbatch ft   fine-tuning only (frozen/TF-IDF results already in results/cv5)
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
py=${PY:-.venv/bin/python}
if [ "${1:-all}" = all ]; then
  $py src/stats.py
  $py src/b0_majority.py
  $py src/b1_tfidf_word.py
  $py src/b2_tfidf_char.py
  for s in b3_minilm_base b4_minilm_st b5_bert; do
    for h in lr mlp; do $py src/$s.py $h; done
  done
fi
for s in b3_minilm_base b4_minilm_st b5_bert; do
  for h in ft_lr ft_mlp; do
    for k in 0 1 2 3 4; do $py src/$s.py $h $k; done  # k = held-out fold (also the seed)
  done
done
$py src/summarize.py
$py src/plot.py
