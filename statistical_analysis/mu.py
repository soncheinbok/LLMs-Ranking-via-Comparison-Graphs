#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
mu.py

Split μ analysis script.

Compared with the original mu-correlation curve, this script follows the requested
presentation style:
- keep-m is fixed (default m=25)
- evaluate a user-given list of μ values (default: 0.1,0.2,0.5,1,2,5,10)
- report distance values as json/jsonl tables
- optionally draw overall/category distance-vs-μ curves on a log μ axis

Adaptive CPU-aware parallelism is preserved.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from typing import Optional, Sequence

from core import (
    DEFAULT_ARENA_CACHE_JSON,
    DEFAULT_MU_VALUES,
    DEFAULT_OUTPUT_ROOT,
    MODELS,
    ParallelOptions,
    RAW_INPUT_DIR_GPT5,
    RAW_INPUT_DIR_NO_PERTURB_GPT5,
    RAW_INPUT_DIR_NO_PERTURB_PROMETHEUS,
    RAW_INPUT_DIR_PROMETHEUS,
    TASK_DISPLAY_LABELS,
    TASK_ORDER,
    benchmark_main_judges,
    build_default_runners,
    ensure_output_dirs,
    load_default_bundles,
    load_golden_sorts,
    paper_style,
    parallel_precompute_mu_samples,
    parse_mu_values,
    plot_mu_distance_category,
    plot_mu_distance_overall,
    rows_to_mu_distance_jsonl_rows,
    summarize_mu_distance_records,
    write_arena_mapping_files,
    write_dataset_audit_files,
    write_manifest,
    truncate_metric_paper_label,
)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fixed m=25 mu-distance table/bar analysis.")
    parser.add_argument("--gpt5-input-dir", default=RAW_INPUT_DIR_GPT5)
    parser.add_argument("--prometheus-input-dir", default=RAW_INPUT_DIR_PROMETHEUS)
    parser.add_argument("--gpt5-no-perturb-input-dir", default=RAW_INPUT_DIR_NO_PERTURB_GPT5)
    parser.add_argument("--prometheus-no-perturb-input-dir", default=RAW_INPUT_DIR_NO_PERTURB_PROMETHEUS)
    parser.add_argument("--output-root", default=os.path.join(DEFAULT_OUTPUT_ROOT, "mu_distance_table"))
    parser.add_argument("--golden-source-mode", choices=["official_auto", "local_json", "embedded"], default="embedded")
    parser.add_argument("--arena-local-json", default=None)
    parser.add_argument("--arena-cache-json", default=DEFAULT_ARENA_CACHE_JSON)
    parser.add_argument("--group-id-mode", choices=["legacy", "id_perturb", "id_sample", "graph_id"], default="legacy")

    parser.add_argument("--truncate-metric", choices=["bad_tri", "bad_quad", "bad_34"], default="bad_34")
    parser.add_argument("--keep-m", type=int, default=25)
    parser.add_argument("--mu-values", default=",".join(str(x) for x in DEFAULT_MU_VALUES))

    parser.add_argument("--ranker-choice", choices=["auto", "method_1", "method_2", "method_3", "method_4", "method_5"], default="auto")
    parser.add_argument("--benchmark-calibration-m", type=int, default=25)
    parser.add_argument("--benchmark-include-no-truncation", action="store_true")
    parser.add_argument("--maxiter", type=int, default=2000)
    parser.add_argument("--gtol", type=float, default=1e-8)
    parser.add_argument("--nu-floor", type=float, default=1e-12)
    parser.add_argument("--audit-examples", type=int, default=3)
    parser.add_argument("--skip-category-plots", action="store_true")

    parser.add_argument("--workers", type=int, default=0, help="0 means auto")
    parser.add_argument("--reserve-cpus", type=int, default=-1, help="-1 means auto")
    parser.add_argument("--worker-target-idle-frac", type=float, default=0.90)
    parser.add_argument("--cpu-sample-sec", type=float, default=0.20)
    parser.add_argument("--maxtasksperchild", type=int, default=128)
    return parser.parse_args(argv)


def _runner_mu_spec(runner, *, keep_m: int, truncate_metric: str, ranker_key: str, optimizer_name: str):
    return {
        "runner": runner,
        "categories": list(runner.task_order),
        "m_values_by_category": {
            cat: ([int(keep_m)] if len(runner.graphs_by_category.get(cat, [])) >= int(keep_m) else [])
            for cat in runner.task_order
        },
        "truncate_metric": truncate_metric,
        "ranker_key": ranker_key,
        "optimizer_name": optimizer_name,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    paper_style()

    mu_values = parse_mu_values(args.mu_values)
    if any(float(mu) <= 0 for mu in mu_values):
        raise SystemExit("all mu values must be > 0")
    if args.keep_m <= 0:
        raise SystemExit("--keep-m must be > 0")
    if args.nu_floor <= 0:
        raise SystemExit("--nu-floor must be > 0")

    dirs = ensure_output_dirs(args.output_root, ["reports", "mu_distance", "optimizer"])
    overall_dir = os.path.join(dirs["mu_distance"], "overall")
    by_category_perturb_dir = os.path.join(dirs["mu_distance"], "by_category", "perturb")
    by_category_np_dir = os.path.join(dirs["mu_distance"], "by_category", "no_perturb")
    os.makedirs(overall_dir, exist_ok=True)
    os.makedirs(by_category_perturb_dir, exist_ok=True)
    os.makedirs(by_category_np_dir, exist_ok=True)

    parallel_options = ParallelOptions(
        workers=int(args.workers),
        reserve_cpus=int(args.reserve_cpus),
        target_idle_frac=float(args.worker_target_idle_frac),
        sample_sec=float(args.cpu_sample_sec),
        maxtasksperchild=int(args.maxtasksperchild),
    )

    golden_sorts, mapping_report = load_golden_sorts(
        mode=args.golden_source_mode,
        local_json_path=args.arena_local_json,
        cache_path=args.arena_cache_json,
        models=MODELS,
    )
    write_arena_mapping_files(args.output_root, mapping_report)

    bundles = load_default_bundles(
        gpt5_input_dir=args.gpt5_input_dir,
        prometheus_input_dir=args.prometheus_input_dir,
        gpt5_no_perturb_input_dir=args.gpt5_no_perturb_input_dir,
        prometheus_no_perturb_input_dir=args.prometheus_no_perturb_input_dir,
        group_id_mode=args.group_id_mode,
        audit_examples=int(args.audit_examples),
    )
    write_dataset_audit_files(args.output_root, list(bundles.values()))

    runners = build_default_runners(
        bundles,
        golden_sorts,
        maxiter=int(args.maxiter),
        gtol=float(args.gtol),
        nu_floor=float(args.nu_floor),
    )
    if not runners["gpt5"].task_order or not runners["prometheus"].task_order:
        audit_dir = os.path.join(args.output_root, "reports", "data_audit")
        raise SystemExit(
            "No valid fixed-20 complete graphs were loaded for at least one main judge. "
            f"Please check the audit JSON under {audit_dir}. "
            "Common causes are: wrong input directory family, fixed-20 model-name mismatch, or wrong group-id-mode."
        )
    judge_infos = benchmark_main_judges(
        runners,
        ranker_choice=args.ranker_choice,
        benchmark_calibration_m=int(args.benchmark_calibration_m),
        baseline_mu=1.0,
        truncate_metric=args.truncate_metric,
        benchmark_include_no_truncation=bool(args.benchmark_include_no_truncation),
        optimizer_dir=dirs["optimizer"],
    )

    mu_specs = {
        "gpt5": _runner_mu_spec(
            runners["gpt5"],
            keep_m=int(args.keep_m),
            truncate_metric=args.truncate_metric,
            ranker_key=str(judge_infos["gpt5"]["report_ranker"]["selected_ranker"]),
            optimizer_name=str(judge_infos["gpt5"]["report_ranker"]["selected_optimizer"]),
        ),
        "prometheus": _runner_mu_spec(
            runners["prometheus"],
            keep_m=int(args.keep_m),
            truncate_metric=args.truncate_metric,
            ranker_key=str(judge_infos["prometheus"]["report_ranker"]["selected_ranker"]),
            optimizer_name=str(judge_infos["prometheus"]["report_ranker"]["selected_optimizer"]),
        ),
    }
    if runners["gpt5_no_perturb"] is not None:
        mu_specs["gpt5_no_perturb"] = _runner_mu_spec(
            runners["gpt5_no_perturb"],
            keep_m=int(args.keep_m),
            truncate_metric=args.truncate_metric,
            ranker_key=str(judge_infos["gpt5"]["report_ranker"]["selected_ranker"]),
            optimizer_name=str(judge_infos["gpt5"]["report_ranker"]["selected_optimizer"]),
        )
    if runners["prometheus_no_perturb"] is not None:
        mu_specs["prometheus_no_perturb"] = _runner_mu_spec(
            runners["prometheus_no_perturb"],
            keep_m=int(args.keep_m),
            truncate_metric=args.truncate_metric,
            ranker_key=str(judge_infos["prometheus"]["report_ranker"]["selected_ranker"]),
            optimizer_name=str(judge_infos["prometheus"]["report_ranker"]["selected_optimizer"]),
        )

    mu_samples = parallel_precompute_mu_samples(
        mu_specs,
        mu_values=mu_values,
        parallel_options=parallel_options,
    )

    raw_jsonl_rows = []
    overall_records = {}

    for judge_name in ("gpt5", "prometheus", "gpt5_no_perturb", "prometheus_no_perturb"):
        runner = runners[judge_name]
        if runner is None:
            overall_records[judge_name] = []
            continue
        sample_rows = [
            row for row in mu_samples.get(judge_name, [])
            if int(row["m"]) == int(args.keep_m)
        ]
        sample_rows.sort(key=lambda r: (float(r["mu"]), str(r["category"])))
        json_rows = []
        for row in sample_rows:
            json_rows.append({
                "judge_name": judge_name,
                "category": str(row["category"]),
                "mu": float(row["mu"]),
                "keep_m": int(row["m"]),
                "distance": float(row["distance"]),
                "selection_score_mean": float(row["proxy_score"]),
                "ranker_key": mu_specs[judge_name]["ranker_key"],
                "optimizer_name": mu_specs[judge_name]["optimizer_name"],
                "status": str(row["status"]),
            })
        raw_jsonl_rows.extend(rows_to_mu_distance_jsonl_rows(judge_name, json_rows, keep_m=int(args.keep_m)))

        summary = summarize_mu_distance_records(json_rows, categories=runner.task_order)
        overall_records[judge_name] = summary["records"]

        with open(os.path.join(dirs["reports"], f"{judge_name}_mu_distance_rows.json"), "w", encoding="utf-8") as f:
            json.dump(json_rows, f, ensure_ascii=False, indent=2)
        with open(os.path.join(overall_dir, f"{judge_name}_mu_distance_summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary["records"], f, ensure_ascii=False, indent=2)

    with open(os.path.join(dirs["reports"], "mu_distance_table.jsonl"), "w", encoding="utf-8") as f:
        for row in raw_jsonl_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    plot_mu_distance_overall(
        {
            "gpt5": overall_records.get("gpt5", []),
            "prometheus": overall_records.get("prometheus", []),
        },
        title=rf"Overall distance vs $\mu$ ($K={args.keep_m}$, score {truncate_metric_paper_label(args.truncate_metric)})",
        out_base=os.path.join(overall_dir, "perturb_mu_distance"),
    )
    plot_mu_distance_overall(
        {
            "gpt5_no_perturb": overall_records.get("gpt5_no_perturb", []),
            "prometheus_no_perturb": overall_records.get("prometheus_no_perturb", []),
        },
        title=rf"Sampling-only distance vs $\mu$ ($K={args.keep_m}$, score {truncate_metric_paper_label(args.truncate_metric)})",
        out_base=os.path.join(overall_dir, "no_perturb_mu_distance"),
    )

    if not args.skip_category_plots:
        for category in TASK_ORDER:
            perturb_by_judge = {}
            np_by_judge = {}
            for judge_name in ("gpt5", "prometheus", "gpt5_no_perturb", "prometheus_no_perturb"):
                runner = runners[judge_name]
                if runner is None:
                    if judge_name.endswith("no_perturb"):
                        np_by_judge[judge_name] = []
                    else:
                        perturb_by_judge[judge_name] = []
                    continue
                rows = [
                    {
                        "judge_name": judge_name,
                        "category": str(row["category"]),
                        "mu": float(row["mu"]),
                        "distance": float(row["distance"]),
                    }
                    for row in mu_samples.get(judge_name, [])
                    if int(row["m"]) == int(args.keep_m) and str(row["category"]) == category and str(row["status"]) == "ok"
                ]
                rows.sort(key=lambda r: float(r["mu"]))
                if judge_name.endswith("no_perturb"):
                    np_by_judge[judge_name] = rows
                else:
                    perturb_by_judge[judge_name] = rows

            plot_mu_distance_category(
                category,
                perturb_by_judge,
                title=rf"{TASK_DISPLAY_LABELS[category]}: distance vs $\mu$ ($K={args.keep_m}$)",
                out_base=os.path.join(by_category_perturb_dir, f"{category}_mu_distance"),
            )
            plot_mu_distance_category(
                category,
                np_by_judge,
                title=rf"{TASK_DISPLAY_LABELS[category]}: distance vs $\mu$ (sampling only, $K={args.keep_m}$)",
                out_base=os.path.join(by_category_np_dir, f"{category}_mu_distance"),
            )

    manifest = {
        "analysis_type": "mu_distance_table",
        "output_root": args.output_root,
        "active_models": list(MODELS),
        "truncate_metric": args.truncate_metric,
        "keep_m": int(args.keep_m),
        "mu_values": [float(x) for x in mu_values],
        "report_rankers": {
            judge_name: {
                "selected_ranker": judge_infos[judge_name]["report_ranker"]["selected_ranker"],
                "selected_optimizer": judge_infos[judge_name]["report_ranker"]["selected_optimizer"],
            }
            for judge_name in ("gpt5", "prometheus")
        },
        "paths": {
            "raw_jsonl": os.path.join(dirs["reports"], "mu_distance_table.jsonl"),
            "overall_dir": overall_dir,
            "optimizer_dir": dirs["optimizer"],
        },
    }
    write_manifest(os.path.join(dirs["reports"], "run_manifest.json"), manifest)

    print(json.dumps({
        "status": "ok",
        "analysis_type": "mu_distance_table",
        "output_root": args.output_root,
        "raw_jsonl": os.path.join(dirs["reports"], "mu_distance_table.jsonl"),
        "overall_plot": os.path.join(overall_dir, "perturb_mu_distance.png"),
        "manifest": os.path.join(dirs["reports"], "run_manifest.json"),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
