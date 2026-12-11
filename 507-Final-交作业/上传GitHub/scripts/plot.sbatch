#!/bin/bash
#SBATCH -J openness_plot
#SBATCH -A bioinf504w26_class
#SBATCH --qos=class
#SBATCH -p standard
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH -t 00:20:00
#SBATCH -o logs/%x_%j.out
# From the repo root: sbatch scripts/plot.sbatch [src/plot.py | src/lang.py | src/hard.py]
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
${PY:-.venv/bin/python} ${1:-src/plot.py}
