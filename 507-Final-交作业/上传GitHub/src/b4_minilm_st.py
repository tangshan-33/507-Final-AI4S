"""all-MiniLM-L6-v2 (sentence-semantic training on 1B pairs). Args: lr|mlp, or ft_lr|ft_mlp <fold>."""
import sys
from common import run

run("b4_minilm_st", "all-MiniLM-L6-v2", sys.argv)
