#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
graph_stats.py

Basic graph-theoretic / statistical analysis for the 20-model pairwise-comparison subgraphs.

Main outputs:
- graph-level metrics jsonl
- category summary jsonl
- correlation summary jsonl
- paired comparison jsonl
- one merged full_report.jsonl
- several convenience plots

Implemented analysis includes:
- draw edges vs decisive edges
- total / draw / bad 3-cycles and 4-cycles
- SCC statistics
- triad motif statistics
- per-category aggregation
- graph-level correlation analysis
- perturb vs no-perturb paired differences
- GPT-5 vs Prometheus paired differences
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Optional, Sequence

from core import (
    BASIC_STATS_INPUT_DIR_GPT5,
    BASIC_STATS_INPUT_DIR_NO_PERTURB_GPT5,
    BASIC_STATS_INPUT_DIR_NO_PERTURB_PROMETHEUS,
    BASIC_STATS_INPUT_DIR_PROMETHEUS,
    DEFAULT_OUTPUT_ROOT,
    build_full_graph_stat_report_rows,
    ensure_output_dirs,
    load_default_bundles,
    paper_style,
    plot_category_metric_bars,
    plot_paired_delta_bars,
    write_dataset_audit_files,
    write_graph_stat_report_files,
    write_manifest,
)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Basic graph-statistics analysis for fixed 20-model subgraphs.")
    parser.add_argument("--gpt5-input-dir", default=BASIC_STATS_INPUT_DIR_GPT5)
    parser.add_argument("--prometheus-input-dir", default=BASIC_STATS_INPUT_DIR_PROMETHEUS)
    parser.add_argument("--gpt5-no-perturb-input-dir", default=BASIC_STATS_INPUT_DIR_NO_PERTURB_GPT5)
    parser.add_argument("--prometheus-no-perturb-input-dir", default=BASIC_STATS_INPUT_DIR_NO_PERTURB_PROMETHEUS)
    parser.add_argument("--output-root", default=os.path.join(DEFAULT_OUTPUT_ROOT, "basic_graph_stats"))
    parser.add_argument("--group-id-mode", choices=["legacy", "id_perturb", "id_sample", "graph_id"], default="legacy")
    parser.add_argument("--audit-examples", type=int, default=3)
    parser.add_argument("--skip-plots", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    paper_style()

    dirs = ensure_output_dirs(args.output_root, ["reports", "plots"])
    bundles = load_default_bundles(
        gpt5_input_dir=args.gpt5_input_dir,
        prometheus_input_dir=args.prometheus_input_dir,
        gpt5_no_perturb_input_dir=args.gpt5_no_perturb_input_dir,
        prometheus_no_perturb_input_dir=args.prometheus_no_perturb_input_dir,
        group_id_mode=args.group_id_mode,
        audit_examples=int(args.audit_examples),
    )
    write_dataset_audit_files(args.output_root, list(bundles.values()))

    report_rows = build_full_graph_stat_report_rows(bundles)
    if not report_rows["graph_rows"]:
        audit_dir = os.path.join(args.output_root, "reports", "data_audit")
        raise SystemExit(
            "No valid graphs were loaded for graph-statistics analysis. "
            f"Please check the audit JSON under {audit_dir}. "
            "If full_report.jsonl only contains paired_overview rows, it means graph_rows/category_summary_rows/correlation_rows are all empty. "
            "Common causes are: wrong input directory family, fixed-20 model-name mismatch, or wrong group-id-mode."
        )
    report_paths = write_graph_stat_report_files(args.output_root, report_rows)

    if not args.skip_plots:
        plot_category_metric_bars(
            report_rows["category_summary_rows"],
            metric="bad_tri_cycles",
            title=r"Mean $C_{3}^{\mathrm{bad}}$ by category",
            out_base=os.path.join(dirs["plots"], "category_mean_bad_tri_cycles"),
        )
        plot_category_metric_bars(
            report_rows["category_summary_rows"],
            metric="bad_quad_cycles",
            title=r"Mean $C_{4}^{\mathrm{bad}}$ by category",
            out_base=os.path.join(dirs["plots"], "category_mean_bad_quad_cycles"),
        )
        plot_category_metric_bars(
            report_rows["category_summary_rows"],
            metric="draw_rate",
            title="Mean draw rate by category",
            out_base=os.path.join(dirs["plots"], "category_mean_draw_rate"),
        )
        plot_category_metric_bars(
            report_rows["category_summary_rows"],
            metric="largest_scc_size",
            title="Mean largest SCC size by category",
            out_base=os.path.join(dirs["plots"], "category_mean_largest_scc_size"),
        )

        plot_paired_delta_bars(
            report_rows["paired_rows"],
            comparison_name="gpt5_perturb_vs_no_perturb",
            metric="bad_tri_cycles",
            title=r"GPT-5: perturbation $-$ sampling ($C_{3}^{\mathrm{bad}}$)",
            out_base=os.path.join(dirs["plots"], "gpt5_delta_bad_tri_cycles"),
        )
        plot_paired_delta_bars(
            report_rows["paired_rows"],
            comparison_name="gpt5_perturb_vs_no_perturb",
            metric="bad_quad_cycles",
            title=r"GPT-5: perturbation $-$ sampling ($C_{4}^{\mathrm{bad}}$)",
            out_base=os.path.join(dirs["plots"], "gpt5_delta_bad_quad_cycles"),
        )
        plot_paired_delta_bars(
            report_rows["paired_rows"],
            comparison_name="prometheus_perturb_vs_no_perturb",
            metric="bad_tri_cycles",
            title=r"Prometheus: perturbation $-$ sampling ($C_{3}^{\mathrm{bad}}$)",
            out_base=os.path.join(dirs["plots"], "prometheus_delta_bad_tri_cycles"),
        )
        plot_paired_delta_bars(
            report_rows["paired_rows"],
            comparison_name="prometheus_perturb_vs_no_perturb",
            metric="bad_quad_cycles",
            title=r"Prometheus: perturbation $-$ sampling ($C_{4}^{\mathrm{bad}}$)",
            out_base=os.path.join(dirs["plots"], "prometheus_delta_bad_quad_cycles"),
        )
        plot_paired_delta_bars(
            report_rows["paired_rows"],
            comparison_name="gpt5_vs_prometheus_perturb",
            metric="bad_tri_cycles",
            title=r"GPT-5 $-$ Prometheus under perturbation ($C_{3}^{\mathrm{bad}}$)",
            out_base=os.path.join(dirs["plots"], "judge_delta_bad_tri_cycles_perturb"),
        )
        plot_paired_delta_bars(
            report_rows["paired_rows"],
            comparison_name="gpt5_vs_prometheus_perturb",
            metric="draw_rate",
            title="GPT-5 $-$ Prometheus under perturbation (draw rate)",
            out_base=os.path.join(dirs["plots"], "judge_delta_draw_rate_perturb"),
        )

    manifest = {
        "analysis_type": "basic_graph_stats",
        "output_root": args.output_root,
        "input_dirs": {
            "gpt5": args.gpt5_input_dir,
            "prometheus": args.prometheus_input_dir,
            "gpt5_no_perturb": args.gpt5_no_perturb_input_dir,
            "prometheus_no_perturb": args.prometheus_no_perturb_input_dir,
        },
        "report_paths": report_paths,
        "plot_dir": dirs["plots"],
    }
    write_manifest(os.path.join(dirs["reports"], "run_manifest.json"), manifest)

    print(json.dumps({
        "status": "ok",
        "analysis_type": "basic_graph_stats",
        "output_root": args.output_root,
        "full_report_jsonl": report_paths["full_rows"],
        "category_summary_jsonl": report_paths["category_summary_rows"],
        "paired_comparison_jsonl": report_paths["paired_rows"],
        "manifest": os.path.join(dirs["reports"], "run_manifest.json"),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
