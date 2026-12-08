"""Single entry point. Default: offline run on the bundled sample. --full: pinned full ESConv."""
import argparse
import os
import random
import time

# Set before numpy/sklearn imports; keep CPU and memory needs modest and results stable.
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np

import config
from src import analysis, human_eval, response_eval
from src.pipeline import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="use the locally downloaded, pinned ESConv")
    args = parser.parse_args()
    random.seed(config.SEED)
    np.random.seed(config.SEED)
    started = time.perf_counter()
    try:
        context = run("full" if args.full else "sample")
    except FileNotFoundError as error:
        parser.error(str(error))
    model, retriever = response_eval.run(context)
    split, final_name = analysis.run(context)
    human_eval.run(context, model, retriever)
    analysis.make_figures(context, split, final_name)
    print(f"\nSaved evidence under {context['out']} ({time.perf_counter() - started:.1f} s)")


if __name__ == "__main__":
    main()
