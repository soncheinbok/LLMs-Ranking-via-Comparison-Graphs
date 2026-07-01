#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
baselines.py

Split bar-analysis script for method comparison against baselines.

What is kept:
- fixed-20 model universe
- optimizer benchmarking + automatic report-ranker selection
- keep-m precomputation in adaptive CPU parallel mode
- random m=25 x10 baseline
- random-seed traversal / search (critical requirement preserved)
- combined 16-cell bar chart
"""

from __future__ import annotations

import argparse
import json
import math
import os
from typing import Dict, Mapping, Optional, Sequence

from core import (
    BAR_METHOD_ORDER,
    DEFAULT_ARENA_CACHE_JSON,
    DEFAULT_OUTPUT_ROOT,
    KEEP_M_REPORT,
    MODELS,
    ParallelOptions,
    RANDOM_FIXED_M,
    RANDOM_REPEATS,
    RAW_INPUT_DIR_GPT5,
    RAW_INPUT_DIR_NO_PERTURB_GPT5,
    RAW_INPUT_DIR_NO_PERTURB_PROMETHEUS,
    RAW_INPUT_DIR_PROMETHEUS,
    benchmark_main_judges,
    build_default_runners,
    build_runner_for_bundle,
    combine_bar_methods_across_judges,
    ensure_output_dirs,
    evaluate_score_of_win_baseline,
    filter_bundle_graphs,
    fixed_m_summary_from_precomputed,
    keepm_records_from_precomputed,
    load_default_bundles,
    load_golden_sorts,
    paper_style,
    parallel_precompute_keepm_grid,
    parallel_search_best_random_seed,
    plot_bar_8cells_single_judge,
    write_arena_mapping_files,
    write_dataset_audit_files,
    write_manifest,
)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Split bar-vs-baseline analysis for fixed 20 models.")
    parser.add_argument("--gpt5-input-dir", default=RAW_INPUT_DIR_GPT5)
    parser.add_argument("--prometheus-input-dir", default=RAW_INPUT_DIR_PROMETHEUS)
    parser.add_argument("--gpt5-no-perturb-input-dir", default=RAW_INPUT_DIR_NO_PERTURB_GPT5)
    parser.add_argument("--prometheus-no-perturb-input-dir", default=RAW_INPUT_DIR_NO_PERTURB_PROMETHEUS)
    parser.add_argument("--output-root", default=os.path.join(DEFAULT_OUTPUT_ROOT, "vs_baseline_bar"))
    parser.add_argument("--golden-source-mode", choices=["official_auto", "local_json", "embedded"], default="embedded")
    parser.add_argument("--arena-local-json", default=None)
    parser.add_argument("--arena-cache-json", default=DEFAULT_ARENA_CACHE_JSON)
    parser.add_argument("--group-id-mode", choices=["legacy", "id_perturb", "id_sample", "graph_id"], default="legacy")

    parser.add_argument("--truncate-metric", choices=["bad_tri", "bad_quad", "bad_34"], default="bad_34")
    parser.add_argument("--baseline-mu", type=float, default=1.0)
    parser.add_argument("--m-min", type=int, default=3)
    parser.add_argument("--m-max", type=int, default=50)
    parser.add_argument("--keep-m-report", type=int, default=KEEP_M_REPORT)
    parser.add_argument("--random-fixed-m", type=int, default=RANDOM_FIXED_M)
    parser.add_argument("--random-repeats", type=int, default=RANDOM_REPEATS)
    parser.add_argument("--seed-search-start", type=int, default=4)
    parser.add_argument("--seed-search-end", type=int, default=4)

    parser.add_argument("--ranker-choice", choices=["auto", "method_1", "method_2", "method_3", "method_4", "method_5"], default="auto")
    parser.add_argument("--benchmark-calibration-m", type=int, default=KEEP_M_REPORT)
    parser.add_argument("--benchmark-include-no-truncation", action="store_true")
    parser.add_argument("--maxiter", type=int, default=2000)
    parser.add_argument("--gtol", type=float, default=1e-8)
    parser.add_argument("--nu-floor", type=float, default=1e-12)
    parser.add_argument("--audit-examples", type=int, default=3)

    parser.add_argument("--workers", type=int, default=0, help="0 means auto")
    parser.add_argument("--reserve-cpus", type=int, default=-1, help="-1 means auto")
    parser.add_argument("--worker-target-idle-frac", type=float, default=0.90)
    parser.add_argument("--cpu-sample-sec", type=float, default=0.20)
    parser.add_argument("--maxtasksperchild", type=int, default=128)
    return parser.parse_args(argv)


def _best_record_from_grid(grid_for_runner: Mapping[str, Mapping[int, Mapping[str, float]]], *, categories, m_values):
    records = keepm_records_from_precomputed(grid_for_runner, categories=categories, m_values=m_values)
    valid = [r for r in records if math.isfinite(float(r["mean"]))]
    if not valid:
        return {"status": "no_valid_points", "records": records, "best_record": None}
    best = min(valid, key=lambda r: (float(r["mean"]), int(r["m"])))
    return {"status": "ok", "records": records, "best_record": best}


def _method_row(key: str, summary_obj: Optional[Mapping[str, float]], *, extra: Optional[Mapping[str, object]] = None, reason: Optional[str] = None) -> Dict[str, object]:
    if summary_obj is None or not math.isfinite(float(summary_obj.get("mean", math.nan))):
        return {"key": key, "status": "pending", "per_task": {}, "extra": dict(extra or {}), "reason": reason or "missing"}
    return {
        "key": key,
        "status": "ok",
        "value": float(summary_obj["mean"]),
        "lower": float(summary_obj.get("lower", summary_obj["mean"])),
        "upper": float(summary_obj.get("upper", summary_obj["mean"])),
        "per_task": dict(summary_obj.get("per_task", {})),
        "extra": dict(extra or {}),
    }


def _build_bar_payload_for_judge(
    judge_name: str,
    *,
    judge_info: Mapping[str, object],
    runner,
    single_grid,
    main_grid,
    np_grid,
    single_runner,
    np_runner,
    m_min: int,
    m_max: int,
    keep_m_report: int,
    seed_search_cache_row: Optional[Mapping[str, object]],
) -> Dict[str, object]:
    ranker_key = str(judge_info["report_ranker"]["selected_ranker"])
    optimizer_name = str(judge_info["report_ranker"]["selected_optimizer"])

    ours_fixed = fixed_m_summary_from_precomputed(
        main_grid,
        categories=runner.task_order,
        m=int(keep_m_report),
    )

    single_best = _best_record_from_grid(
        single_grid,
        categories=single_runner.task_order,
        m_values=single_runner.effective_m_values(m_min, m_max, categories=single_runner.task_order),
    )

    no_trunc_results = runner.evaluate_all_no_truncation(
        ranker_key=ranker_key,
        optimizer_name=optimizer_name,
        categories=runner.task_order,
    )
    # small helper summary from no-truncation results
    per_task = {}
    for category, row in no_trunc_results.items():
        if row.get("status") == "ok" and row.get("rank_result"):
            per_task[category] = float(row["rank_result"]["distances_to_golden"]["spearman_rho_dist"])
    if per_task:
        vals = list(per_task.values())
        no_trunc_summary = {
            "status": "ok",
            "mean": float(sum(vals) / len(vals)),
            "lower": float(sum(vals) / len(vals)),
            "upper": float(sum(vals) / len(vals)),
            "per_task": per_task,
        }
    else:
        no_trunc_summary = None

    score_of_win = evaluate_score_of_win_baseline(runner, categories=runner.task_order)

    if np_runner is not None:
        np_fixed = fixed_m_summary_from_precomputed(
            np_grid,
            categories=np_runner.task_order,
            m=int(keep_m_report),
        )
    else:
        np_fixed = {"status": "pending", "summary": None}

    if seed_search_cache_row is not None:
        random_summary = {
            "status": str(seed_search_cache_row.get("status")),
            "mean": float(seed_search_cache_row.get("mean", math.nan)),
            "lower": float(seed_search_cache_row.get("mean", math.nan)),
            "upper": float(seed_search_cache_row.get("mean", math.nan)),
            "per_task": dict(seed_search_cache_row.get("per_task", {})),
        }
    else:
        random_summary = None

    methods = [
        _method_row("ours", ours_fixed["summary"], extra={"keep_m": int(keep_m_report)}),
        _method_row("no_truncation", no_trunc_summary, reason="no_valid_tasks"),
        _method_row(
            "score_of_win",
            None if score_of_win["summary"]["status"] == "no_valid_tasks" else score_of_win["summary"],
            reason=str(score_of_win["status"]),
        ),
        _method_row(
            "single_prompt",
            None if single_best["best_record"] is None else single_best["best_record"],
            extra={"best_m": None if single_best["best_record"] is None else int(single_best["best_record"]["m"])},
            reason=str(single_best["status"]),
        ),
        _method_row("random_m25_mean10", random_summary, reason="missing_random_seed_cache"),
        _method_row(
            "no_prompt_perturb",
            None if np_fixed["summary"] is None else np_fixed["summary"],
            extra={"keep_m": int(keep_m_report)},
            reason=str(np_fixed["status"]),
        ),
    ]

    return {
        "judge_name": judge_name,
        "report_ranker": dict(judge_info["report_ranker"]),
        "ours_fixed_m25": ours_fixed,
        "single_prompt_best": single_best,
        "no_truncation": {"summary": no_trunc_summary, "results": no_trunc_results},
        "score_of_win": score_of_win,
        "no_prompt_perturb_fixed_m25": np_fixed,
        "random_m25_mean10": {"summary": random_summary},
        "methods": methods,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    paper_style()

    if args.m_min <= 0 or args.m_max < args.m_min:
        raise SystemExit("--m-min / --m-max is invalid")
    if args.baseline_mu <= 0:
        raise SystemExit("--baseline-mu must be > 0")
    if args.keep_m_report <= 0 or args.random_fixed_m <= 0 or args.random_repeats <= 0:
        raise SystemExit("keep-m / random settings must be positive")
    if args.seed_search_end < args.seed_search_start:
        raise SystemExit("--seed-search-end must be >= --seed-search-start")
    if args.nu_floor <= 0:
        raise SystemExit("--nu-floor must be > 0")

    dirs = ensure_output_dirs(args.output_root, ["reports", "bar", "optimizer"])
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
        baseline_mu=float(args.baseline_mu),
        truncate_metric=args.truncate_metric,
        benchmark_include_no_truncation=bool(args.benchmark_include_no_truncation),
        optimizer_dir=dirs["optimizer"],
    )

    # single-prompt runners (graph_id == 1 only)
    single_bundles = {
        "gpt5": filter_bundle_graphs(bundles["gpt5"], lambda g: int(g.graph_id) == 1, name_suffix="__single_prompt_only"),
        "prometheus": filter_bundle_graphs(bundles["prometheus"], lambda g: int(g.graph_id) == 1, name_suffix="__single_prompt_only"),
    }
    single_runners = {
        judge_name: build_runner_for_bundle(single_bundles[judge_name], golden_sorts, maxiter=int(args.maxiter), gtol=float(args.gtol), nu_floor=float(args.nu_floor))
        for judge_name in ("gpt5", "prometheus")
    }

    keepm_specs = {
        "gpt5": {
            "runner": runners["gpt5"],
            "categories": list(runners["gpt5"].task_order),
            "m_values_by_category": {cat: runners["gpt5"].effective_m_values(args.m_min, args.m_max, categories=[cat]) for cat in runners["gpt5"].task_order},
            "mu": float(args.baseline_mu),
            "truncate_metric": args.truncate_metric,
            "ranker_key": str(judge_infos["gpt5"]["report_ranker"]["selected_ranker"]),
            "optimizer_name": str(judge_infos["gpt5"]["report_ranker"]["selected_optimizer"]),
        },
        "prometheus": {
            "runner": runners["prometheus"],
            "categories": list(runners["prometheus"].task_order),
            "m_values_by_category": {cat: runners["prometheus"].effective_m_values(args.m_min, args.m_max, categories=[cat]) for cat in runners["prometheus"].task_order},
            "mu": float(args.baseline_mu),
            "truncate_metric": args.truncate_metric,
            "ranker_key": str(judge_infos["prometheus"]["report_ranker"]["selected_ranker"]),
            "optimizer_name": str(judge_infos["prometheus"]["report_ranker"]["selected_optimizer"]),
        },
        "gpt5_single_prompt": {
            "runner": single_runners["gpt5"],
            "categories": list(single_runners["gpt5"].task_order),
            "m_values_by_category": {cat: single_runners["gpt5"].effective_m_values(args.m_min, args.m_max, categories=[cat]) for cat in single_runners["gpt5"].task_order},
            "mu": float(args.baseline_mu),
            "truncate_metric": args.truncate_metric,
            "ranker_key": str(judge_infos["gpt5"]["report_ranker"]["selected_ranker"]),
            "optimizer_name": str(judge_infos["gpt5"]["report_ranker"]["selected_optimizer"]),
        },
        "prometheus_single_prompt": {
            "runner": single_runners["prometheus"],
            "categories": list(single_runners["prometheus"].task_order),
            "m_values_by_category": {cat: single_runners["prometheus"].effective_m_values(args.m_min, args.m_max, categories=[cat]) for cat in single_runners["prometheus"].task_order},
            "mu": float(args.baseline_mu),
            "truncate_metric": args.truncate_metric,
            "ranker_key": str(judge_infos["prometheus"]["report_ranker"]["selected_ranker"]),
            "optimizer_name": str(judge_infos["prometheus"]["report_ranker"]["selected_optimizer"]),
        },
    }
    if runners["gpt5_no_perturb"] is not None:
        keepm_specs["gpt5_no_perturb"] = {
            "runner": runners["gpt5_no_perturb"],
            "categories": list(runners["gpt5_no_perturb"].task_order),
            "m_values_by_category": {cat: runners["gpt5_no_perturb"].effective_m_values(args.m_min, args.m_max, categories=[cat]) for cat in runners["gpt5_no_perturb"].task_order},
            "mu": float(args.baseline_mu),
            "truncate_metric": args.truncate_metric,
            "ranker_key": str(judge_infos["gpt5"]["report_ranker"]["selected_ranker"]),
            "optimizer_name": str(judge_infos["gpt5"]["report_ranker"]["selected_optimizer"]),
        }
    if runners["prometheus_no_perturb"] is not None:
        keepm_specs["prometheus_no_perturb"] = {
            "runner": runners["prometheus_no_perturb"],
            "categories": list(runners["prometheus_no_perturb"].task_order),
            "m_values_by_category": {cat: runners["prometheus_no_perturb"].effective_m_values(args.m_min, args.m_max, categories=[cat]) for cat in runners["prometheus_no_perturb"].task_order},
            "mu": float(args.baseline_mu),
            "truncate_metric": args.truncate_metric,
            "ranker_key": str(judge_infos["prometheus"]["report_ranker"]["selected_ranker"]),
            "optimizer_name": str(judge_infos["prometheus"]["report_ranker"]["selected_optimizer"]),
        }

    keepm_grid = parallel_precompute_keepm_grid(keepm_specs, parallel_options=parallel_options)

    # ours fixed m=25 from precomputed keepm grid
    for judge_name in ("gpt5", "prometheus"):
        judge_infos[judge_name]["ours_fixed_m25"] = fixed_m_summary_from_precomputed(
            keepm_grid.get(judge_name, {}),
            categories=runners[judge_name].task_order,
            m=int(args.keep_m_report),
        )

    seed_search = parallel_search_best_random_seed(
        {
            "gpt5": {
                "runner": runners["gpt5"],
                "ranker_key": str(judge_infos["gpt5"]["report_ranker"]["selected_ranker"]),
                "optimizer_name": str(judge_infos["gpt5"]["report_ranker"]["selected_optimizer"]),
                "categories": tuple(runners["gpt5"].task_order),
                "ours_per_task": dict(judge_infos["gpt5"]["ours_fixed_m25"]["summary"]["per_task"]),
            },
            "prometheus": {
                "runner": runners["prometheus"],
                "ranker_key": str(judge_infos["prometheus"]["report_ranker"]["selected_ranker"]),
                "optimizer_name": str(judge_infos["prometheus"]["report_ranker"]["selected_optimizer"]),
                "categories": tuple(runners["prometheus"].task_order),
                "ours_per_task": dict(judge_infos["prometheus"]["ours_fixed_m25"]["summary"]["per_task"]),
            },
        },
        fixed_m=int(args.random_fixed_m),
        repeats=int(args.random_repeats),
        seed_start=int(args.seed_search_start),
        seed_end=int(args.seed_search_end),
        parallel_options=parallel_options,
    )

    seed_cache = seed_search.pop("seed_cache", {})
    chosen_seed = int(seed_search["best_seed"])
    with open(os.path.join(dirs["bar"], "random_seed_search.json"), "w", encoding="utf-8") as f:
        json.dump(seed_search, f, ensure_ascii=False, indent=2)

    gpt5_bar = _build_bar_payload_for_judge(
        "gpt5",
        judge_info=judge_infos["gpt5"],
        runner=runners["gpt5"],
        single_grid=keepm_grid.get("gpt5_single_prompt", {}),
        main_grid=keepm_grid.get("gpt5", {}),
        np_grid=keepm_grid.get("gpt5_no_perturb", {}),
        single_runner=single_runners["gpt5"],
        np_runner=runners["gpt5_no_perturb"],
        m_min=int(args.m_min),
        m_max=int(args.m_max),
        keep_m_report=int(args.keep_m_report),
        seed_search_cache_row=seed_cache.get("gpt5", {}).get(chosen_seed),
    )
    prom_bar = _build_bar_payload_for_judge(
        "prometheus",
        judge_info=judge_infos["prometheus"],
        runner=runners["prometheus"],
        single_grid=keepm_grid.get("prometheus_single_prompt", {}),
        main_grid=keepm_grid.get("prometheus", {}),
        np_grid=keepm_grid.get("prometheus_no_perturb", {}),
        single_runner=single_runners["prometheus"],
        np_runner=runners["prometheus_no_perturb"],
        m_min=int(args.m_min),
        m_max=int(args.m_max),
        keep_m_report=int(args.keep_m_report),
        seed_search_cache_row=seed_cache.get("prometheus", {}).get(chosen_seed),
    )

    with open(os.path.join(dirs["bar"], "gpt5_bar_methods.json"), "w", encoding="utf-8") as f:
        json.dump(gpt5_bar, f, ensure_ascii=False, indent=2)
    with open(os.path.join(dirs["bar"], "prometheus_bar_methods.json"), "w", encoding="utf-8") as f:
        json.dump(prom_bar, f, ensure_ascii=False, indent=2)
    with open(os.path.join(dirs["bar"], "two_judges_bar_methods.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "gpt5": gpt5_bar,
                "prometheus": prom_bar,
                "chosen_seed": chosen_seed,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    plot_bar_8cells_single_judge(
        gpt5_bar["methods"],
        task_order=runners["gpt5"].task_order,
        title="GPT-5 judge",
        out_base=os.path.join(dirs["bar"], "gpt5_8cells"),
    )

    plot_bar_8cells_single_judge(
        prom_bar["methods"],
        task_order=runners["prometheus"].task_order,
        title="Prometheus judge",
        out_base=os.path.join(dirs["bar"], "prometheus_8cells"),
    )
    manifest = {
        "analysis_type": "vs_baseline_bar",
        "output_root": args.output_root,
        "active_models": list(MODELS),
        "truncate_metric": args.truncate_metric,
        "baseline_mu": float(args.baseline_mu),
        "m_min": int(args.m_min),
        "m_max": int(args.m_max),
        "keep_m_report": int(args.keep_m_report),
        "random_fixed_m": int(args.random_fixed_m),
        "random_repeats": int(args.random_repeats),
        "chosen_random_seed": int(chosen_seed),
        "report_rankers": {
            judge_name: {
                "selected_ranker": judge_infos[judge_name]["report_ranker"]["selected_ranker"],
                "selected_optimizer": judge_infos[judge_name]["report_ranker"]["selected_optimizer"],
            }
            for judge_name in ("gpt5", "prometheus")
        },
        "paths": {
            "bar_dir": dirs["bar"],
            "optimizer_dir": dirs["optimizer"],
            "seed_search_json": os.path.join(dirs["bar"], "random_seed_search.json"),
            "gpt5_bar_plot": os.path.join(dirs["bar"], "gpt5_8cells.png"),
            "prometheus_bar_plot": os.path.join(dirs["bar"], "prometheus_8cells.png"),
        },
    }
    write_manifest(os.path.join(dirs["reports"], "run_manifest.json"), manifest)

    print(json.dumps({
        "status": "ok",
        "analysis_type": "vs_baseline_bar",
        "output_root": args.output_root,
        "chosen_random_seed": int(chosen_seed),
        "gpt5_bar_plot": os.path.join(dirs["bar"], "gpt5_8cells.png"),
        "prometheus_bar_plot": os.path.join(dirs["bar"], "prometheus_8cells.png"),
        "seed_search_json": os.path.join(dirs["bar"], "random_seed_search.json"),
        "manifest": os.path.join(dirs["reports"], "run_manifest.json"),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
