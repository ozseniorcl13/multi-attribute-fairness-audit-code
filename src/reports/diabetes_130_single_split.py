"""Summarize the original repeated single-split Diabetes 130 experiment."""

from common.paths import run_results_dir
from reports.diabetes_130 import main as summarize_diabetes


def main() -> None:
    summarize_diabetes(output_dir=run_results_dir("diabetes_130_single_split"))


if __name__ == "__main__":
    main()
