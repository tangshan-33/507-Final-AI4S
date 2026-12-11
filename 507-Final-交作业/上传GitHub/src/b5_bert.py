"""bert-base-uncased, mean pooling. Args: lr|mlp (frozen), or ft_lr|ft_mlp <fold> (fine-tuned)."""
import sys
from common import run

run("b5_bert", "bert-base-uncased", sys.argv)
