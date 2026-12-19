#!/usr/bin/env python
"""Reproduce manuscript figures and summary tables from saved 500-COP results.

Usage:
    uv run python reproduce.py all       # Render all figures, print tables, verify headline numbers
    uv run python reproduce.py figures   # Render Figures 2, 3, 4, and Appendix Figure 6 (PDF + PNG)
    uv run python reproduce.py tables    # Print manuscript tables, dataset statistics, test metrics, and paired CIs
    uv run python reproduce.py verify    # Run headline-number verification assertions
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from experiments.paper_reproduction import (
    held_out_test_summary,
    load_paper_data,
    paired_clustered_ci_summary,
    render_all_figures,
    table_1_main_summary,
    table_7_resources,
    table_8_overlap_equal_layer,
    table_9_qaoa_budget_compliance,
    table_10_gate_budget_overlap,
    tables_dataset_and_search_space,
    verify_headline_numbers,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce PC-QAOA manuscript figures and tables.")
    parser.add_argument(
        "action",
        choices=["all", "figures", "tables", "verify"],
        default="all",
        nargs="?",
        help="What to reproduce (default: all).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("paper_outputs/figures"),
        help="Output directory for generated figure PDFs/PNGs (default: paper_outputs/figures).",
    )
    args = parser.parse_args()

    data = load_paper_data()
    verify_headline_numbers(data)
    print(f"Loaded and verified 500-COP dataset and results from {data.repo_root}")

    if args.action in ("all", "figures"):
        pdfs = render_all_figures(data, args.out)
        print(f"\nSaved {len(pdfs)} manuscript figures (PDF + PNG) to {args.out.resolve()}:")
        for pdf in pdfs:
            print(f"  - {pdf.name}")

    if args.action in ("all", "tables"):
        print("\n=== Table 1: Main Equal-Layer and Gate-Budget Summary (500 COPs) ===")
        print(table_1_main_summary(data).to_string(index=False))

        ds = tables_dataset_and_search_space(data)
        print("\n=== Appendix C: Dataset Composition by Problem Size ===")
        print(ds["by_size"].to_string())
        print("\n=== Appendix C: Search-Space Reduction (|F| vs |F_str|) ===")
        print(ds["search_space"].round(2).to_string(index=False))

        print("\n=== Circuit Resources and Optimization Time ===")
        print(table_7_resources(data).to_string(index=False))

        print("\n=== Equal-Layer p=5 Grouped by Overlap ===")
        print(table_8_overlap_equal_layer(data).to_string(index=False))

        print("\n=== One-Layer QAOA+ Budget by Compliance ===")
        print(table_9_qaoa_budget_compliance(data).to_string(index=False))

        print("\n=== Both Gate Budgets Grouped by Overlap ===")
        print(table_10_gate_budget_overlap(data).to_string(index=False))

        print("\n=== Appendix E: 100-COP Held-Out Test Split (10,000 shots) ===")
        print(held_out_test_summary(data).to_string(index=False))

        print("\n=== Appendix F: 50-Cluster Paired-Difference 95% Student-t CIs ===")
        print(paired_clustered_ci_summary(data).to_string(index=False))

    if args.action in ("all", "tables", "verify"):
        for module in ("circuit_resources", "partition_comparison"):
            subprocess.run([sys.executable, "-m", f"experiments.{module}.analysis", "--verify"], check=True)

    if args.action == "verify":
        print("All headline manuscript assertions passed.")


if __name__ == "__main__":
    main()
