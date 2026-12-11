"""General MiniLM-L6 (weights all-MiniLM started from, no sentence training). Args: lr|mlp, or ft_lr|ft_mlp <fold>."""
import sys
from common import run

run("b3_minilm_base", "MiniLM-L6-H384-uncased", sys.argv)
