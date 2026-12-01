"""Run the whole study from the command line.

    python -m promptfirewall.train               # full run (about 40 minutes on 2 CPU cores)
    python -m promptfirewall.train --quick       # smoke run: 3 folds, one setting per model
    python -m promptfirewall.train --model-only  # refit only the deployed model (a few minutes)
    python -m promptfirewall.train --figures     # only redraw the figures from the saved results

The full and the quick run overwrite models/ and results/.  --model-only writes only
models/firewall.joblib: use it when the model file was saved by other library versions.

Outputs
-------
    models/firewall.joblib      the trained firewall (detector + type classifier + thresholds)
    results/metrics.json        every number reported in the project report
    results/tables/*.csv        cross-validation, test, robustness and importance tables
    results/figures/*.png       all figures
"""
from __future__ import annotations

import argparse
import sys
import time

from . import config
from .pipeline import Run


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train and evaluate the prompt-injection firewall.")
    parser.add_argument("--quick", action="store_true",
                        help="smoke run with 3 folds and one hyper-parameter setting per model")
    parser.add_argument("--jobs", type=int, default=2, help="parallel cross-validation folds (default 2)")
    parser.add_argument("--figures", action="store_true",
                        help="do not train: redraw all figures from results/metrics.json and results/tables/")
    parser.add_argument("--model-only", action="store_true",
                        help="refit only the deployed model with the hyper-parameters of the saved run and "
                             "write models/firewall.joblib (a few minutes); results/ is left untouched")
    args = parser.parse_args(argv)

    if args.figures:
        paths = Run.from_results().figures()
        print(f"{len(paths)} figures written to {config.FIGURES_DIR}")
        return 0

    if not config.CORPUS_FILE.exists():
        print(f"{config.CORPUS_FILE} is missing - building it from the raw files first.")
        from .build_dataset import build
        build()

    t0 = time.time()
    if args.model_only:
        try:
            Run(n_jobs=args.jobs).rebuild_model()
        except FileNotFoundError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 3
        print(f"Done in {(time.time() - t0) / 60:.1f} minutes.")
        return 0

    run = Run(quick=args.quick, n_jobs=args.jobs).run_all()
    cols = ["model", "accuracy", "precision", "recall", "f1", "fpr", "roc_auc", "pr_auc", "tpr_at_1pct_fpr"]
    print("\nTest-set results (threshold = validation max-F1):")
    print(run.test_table[cols].round(4).to_string(index=False))
    print(f"\nDone in {(time.time() - t0) / 60:.1f} minutes.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
