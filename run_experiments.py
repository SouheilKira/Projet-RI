"""Regenerate every ranking, table and figure from the MEDLINE files.

    python run_experiments.py              (about a minute)
    python run_experiments.py --no-ltr     (11 models only)
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from src import config, evaluation_runner as runner
from src.data_loader import DataError
from src.visualization import save_report_figures


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=config.DATA_DIR,
                        help="folder with MED.ALL, MED.QRY, MED.REL")
    parser.add_argument("--out", type=Path, default=config.RESULTS_DIR)
    parser.add_argument("--figures", type=Path, default=config.FIGURES_DIR)
    parser.add_argument("--no-ltr", action="store_true",
                        help="skip Learning to Rank")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):       # Windows consoles
        sys.stdout.reconfigure(errors="replace")

    started = time.time()
    try:
        experiment = runner.run_experiment(args.data, include_ltr=not args.no_ltr)
    except (DataError, FileNotFoundError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    runner.export(experiment, args.out)
    sensitivity = runner.tokenizer_sensitivity(experiment).rename(index=experiment.names)
    sensitivity.index.name = "Model"
    sensitivity.to_csv(args.out / "tokenizer_sensitivity.csv",
                       float_format="%.6f", lineterminator="\n")
    figures = save_report_figures(experiment, args.figures)

    print(experiment.table()[["MAP", "P@10", "R-Precision", "nDCG@20"]]
          .to_string(float_format=lambda v: f"{v:.4f}"))
    print(f"\nResults: {args.out}\nFigures: {len(figures)} in {args.figures}"
          f"\nDone in {time.time() - started:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
