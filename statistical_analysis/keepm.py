#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
keepm.py

Only generate the keep-m truncation line charts and corresponding json reports.

What is kept:
- fixed-20 model universe
- optimizer benchmarking + automatic report-ranker selection
- adaptive CPU-aware parallel precomputation
- perturb / no-perturb overall curves
- category-wise curves
"""

from __future__ import annotations

import argparse
import json
import math
import os
from typing import Optional, Sequence

from core import (
    DEFAULT_ARENA_CACHE_JSON,
    DEFAULT_OUTPUT_ROOT,
    DISTANCE_SPECS,
    JUDGE_DISPLAY,
    KEEP_M_REPORT,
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
    keepm_records_from_precomputed,
    load_default_bundles,
    load_golden_sorts,
    paper_style,
    parallel_precompute_keepm_grid,
    plot_keepm_category,
    plot_keepm_overall,
    write_arena_mapping_files,
    write_dataset_audit_files,
    write_manifest,
    compute_requested_distances,
    select_graphs_for_task,
    judge_paper_label,
    legend_kwargs,
    pretty_distance_ylabel,
    truncate_metric_paper_label,
)
import matplotlib.pyplot as plt

def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Split keep-m line analysis for fixed 20 models.")
    parser.add_argument("--gpt5-input-dir", default=RAW_INPUT_DIR_GPT5)
    parser.add_argument("--prometheus-input-dir", default=RAW_INPUT_DIR_PROMETHEUS)
    parser.add_argument("--gpt5-no-perturb-input-dir", default=RAW_INPUT_DIR_NO_PERTURB_GPT5)
    parser.add_argument("--prometheus-no-perturb-input-dir", default=RAW_INPUT_DIR_NO_PERTURB_PROMETHEUS)
    parser.add_argument("--output-root", default=os.path.join(DEFAULT_OUTPUT_ROOT, "keepm_line"))
    parser.add_argument("--golden-source-mode", choices=["official_auto", "local_json", "embedded"], default="embedded")
    parser.add_argument("--arena-local-json", default=None)
    parser.add_argument("--arena-cache-json", default=DEFAULT_ARENA_CACHE_JSON)
    parser.add_argument("--group-id-mode", choices=["legacy", "id_perturb", "id_sample", "graph_id"], default="legacy")

    parser.add_argument("--truncate-metric", choices=["bad_tri", "bad_quad", "bad_34"], default="bad_34")
    parser.add_argument("--baseline-mu", type=float, default=1.0)
    parser.add_argument("--m-min", type=int, default=3)
    parser.add_argument("--m-max", type=int, default=50)
    parser.add_argument("--keep-m-report", type=int, default=KEEP_M_REPORT)

    parser.add_argument("--ranker-choice", choices=["auto", "method_1", "method_2", "method_3", "method_4", "method_5"], default="auto")
    parser.add_argument("--benchmark-calibration-m", type=int, default=KEEP_M_REPORT)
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

def _save_local_figure(fig, out_base: str) -> None:
    fig.savefig(out_base + ".png", bbox_inches="tight")
    fig.savefig(out_base + ".pdf", bbox_inches="tight")
    plt.close(fig)


def _adaptive_ylim(values, pad: float = 0.10, clamp_zero: bool = True):
    finite = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not finite:
        return (0.0, 1.0)
    lo = min(finite)
    hi = max(finite)
    span = max(1e-6, hi - lo)
    y0 = lo - pad * span
    y1 = hi + pad * span
    if clamp_zero:
        y0 = max(0.0, y0)
    if abs(y1 - y0) < 1e-6:
        y1 = y0 + 0.1
    return (y0, y1)



def _build_ranker_agreement_rows(
    runner,
    judge_info,
    *,
    keep_m: int,
    mu: float,
    truncate_metric: str,
):
    bt_optimizer = str(judge_info["optimizer_benchmarks"]["method_1"]["selected_optimizer"])
    davidson_optimizer = str(judge_info["optimizer_benchmarks"]["method_2"]["selected_optimizer"])

    rows = []
    for category in runner.task_order:
        graphs = runner.graphs_by_category.get(category, [])
        if len(graphs) < int(keep_m):
            continue

        selected_graphs, selection_info = select_graphs_for_task(
            graphs,
            metric=truncate_metric,
            rank_scope="global",
            keep_k_per_question=1,
            keep_m_global=int(keep_m),
            mu=float(mu),
        )

        bt_pack = runner.evaluate_selected_graphs(
            category,
            selected_graphs,
            ranker_key="method_1",
            optimizer_name=bt_optimizer,
            selection_info=selection_info,
        )
        davidson_pack = runner.evaluate_selected_graphs(
            category,
            selected_graphs,
            ranker_key="method_2",
            optimizer_name=davidson_optimizer,
            selection_info=selection_info,
        )

        if bt_pack.get("status") != "ok" or not bt_pack.get("rank_result"):
            continue
        if davidson_pack.get("status") != "ok" or not davidson_pack.get("rank_result"):
            continue

        bt_sort = list(bt_pack["rank_result"]["sort_vector"])
        davidson_sort = list(davidson_pack["rank_result"]["sort_vector"])
        ranker_gap = compute_requested_distances(bt_sort, davidson_sort)
        abs_rank_shift = [abs(int(a) - int(b)) for a, b in zip(bt_sort, davidson_sort)]

        bt_theta = list(bt_pack["rank_result"].get("score_vector", []))
        davidson_theta = list(davidson_pack["rank_result"].get("log_lambda_vector", []))
        if len(bt_theta) == len(davidson_theta) and len(bt_theta) > 0:
            gap = [float(a) - float(b) for a, b in zip(bt_theta, davidson_theta)]
            theta_l2_gap = math.sqrt(sum(g * g for g in gap))
            theta_mean_abs_gap = float(sum(abs(g) for g in gap) / len(gap))
            theta_max_abs_gap = float(max(abs(g) for g in gap))
        else:
            theta_l2_gap = math.nan
            theta_mean_abs_gap = math.nan
            theta_max_abs_gap = math.nan

        rows.append({
            "category": category,
            "selection": dict(selection_info),
            "bt_optimizer": bt_optimizer,
            "davidson_optimizer": davidson_optimizer,
            "bt_sort": bt_sort,
            "davidson_sort": davidson_sort,
            "bt_score_vector": bt_theta,
            "bt_theta_centered": bt_theta,
            "bt_theta_last_fixed_zero": list(
                bt_pack["rank_result"]
                .get("optimizer_reports", {})
                .get(bt_pack["rank_result"].get("selected_optimizer", ""), {})
                .get("scores_last_fixed_zero_raw", [])
            ),
            "bt_nll": float(bt_pack["rank_result"].get("negative_log_likelihood", math.nan)),
            "davidson_nll": float(davidson_pack["rank_result"].get("negative_log_likelihood", math.nan)),
            "nll_diff_bt_minus_davidson": float(
                bt_pack["rank_result"].get("negative_log_likelihood", math.nan)
                - davidson_pack["rank_result"].get("negative_log_likelihood", math.nan)
            ),
            "theta_l2_gap": float(theta_l2_gap),
            "theta_mean_abs_gap": float(theta_mean_abs_gap),
            "theta_max_abs_gap": float(theta_max_abs_gap),
            "davidson_lambda_vector": list(davidson_pack["rank_result"].get("lambda_vector", [])),
            "davidson_log_lambda_vector": davidson_theta,
            "davidson_theta_centered": davidson_theta,
            "davidson_theta_last_fixed_zero": list(
                davidson_pack["rank_result"]
                .get("optimizer_reports", {})
                .get(davidson_pack["rank_result"].get("selected_optimizer", ""), {})
                .get("raw_theta_last_fixed_zero", [])
            ),
            "davidson_nu": float(davidson_pack["rank_result"].get("nu", math.nan)),
            "davidson_log_nu": float(
                davidson_pack["rank_result"]
                .get("optimizer_reports", {})
                .get(davidson_pack["rank_result"].get("selected_optimizer", ""), {})
                .get("raw_log_nu", math.nan)
            ),
            "ranker_gap": ranker_gap,
            "mean_abs_rank_shift": float(sum(abs_rank_shift) / len(abs_rank_shift)) if abs_rank_shift else math.nan,
            "max_abs_rank_shift": int(max(abs_rank_shift)) if abs_rank_shift else 0,
        })
    return rows



def _plot_ranker_agreement(
    ranker_rows_by_judge,
    *,
    title: str,
    out_base: str,
    distance_key: str = "spearman_rho_dist",
):
    judge_order = ["gpt5", "prometheus"]
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.0), sharey=True)

    all_values = []
    for judge_name in judge_order:
        for row in ranker_rows_by_judge.get(judge_name, []):
            value = row.get("ranker_gap", {}).get(distance_key)
            if value is not None and math.isfinite(float(value)):
                all_values.append(float(value))

    y_lim = _adaptive_ylim(all_values, pad=0.12, clamp_zero=True)
    legend_handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor="#4E79A7", edgecolor="white", alpha=0.88, label=r"Ranking gap, $d_{\rho}$"),
        plt.Line2D([0], [0], color="#777777", linestyle="--", linewidth=0.9, label="Across-task mean"),
    ]


    for ax, judge_name in zip(axes, judge_order):
        rows = sorted(
            ranker_rows_by_judge.get(judge_name, []),
            key=lambda r: TASK_ORDER.index(str(r["category"])) if str(r["category"]) in TASK_ORDER else 999,
        )
        x = list(range(len(rows)))
        y = [float(r["ranker_gap"][distance_key]) for r in rows] if rows else []

        ax.bar(x, y, width=0.72, alpha=0.88)
        ax.axhline(0.0, color="#777777", linewidth=0.8)

        if y:
            mean_gap = float(sum(y) / len(y))
            mean_shift = float(sum(float(r["mean_abs_rank_shift"]) for r in rows) / len(rows))
            max_shift = int(max(int(r["max_abs_rank_shift"]) for r in rows))
            ax.axhline(mean_gap, color="#777777", linestyle="--", linewidth=0.9)
            ax.text(
                0.98,
                0.98,
                f"mean gap={mean_gap:.3f}\nmean |Δrank|={mean_shift:.2f}\nmax |Δrank|={max_shift}",


                transform=ax.transAxes,
                ha="right",
                va="top",
                fontsize=8.5,
                bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#BBBBBB", alpha=0.90),
            )

        ax.set_title(judge_paper_label(judge_name))
        ax.set_xticks(x)
        ax.set_xticklabels(
            [TASK_DISPLAY_LABELS.get(str(r["category"]), str(r["category"]).title()) for r in rows],
            rotation=35,
            ha="right",
        )
        ax.set_xlabel("Task")
        if judge_name == "gpt5":
            ax.set_ylabel(r"Ranking gap, $d_{\rho}$")

        ax.set_ylim(*y_lim)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True, axis="y", alpha=0.20)
        ax.set_axisbelow(True)

    fig.suptitle(title, y=0.985)
    fig.legend(handles=legend_handles, **legend_kwargs("wide", ncol=2))
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.90))
    _save_local_figure(fig, out_base)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    paper_style()

    if args.m_min <= 0 or args.m_max < args.m_min:
        raise SystemExit("--m-min / --m-max is invalid")
    if args.baseline_mu <= 0:
        raise SystemExit("--baseline-mu must be > 0")
    if args.nu_floor <= 0:
        raise SystemExit("--nu-floor must be > 0")

    dirs = ensure_output_dirs(args.output_root, ["reports", "line", "optimizer"])
    overall_dir = os.path.join(dirs["line"], "overall")
    by_category_perturb_dir = os.path.join(dirs["line"], "by_category", "perturb")
    by_category_np_dir = os.path.join(dirs["line"], "by_category", "no_perturb")
    judge_compare_dir = os.path.join(dirs["line"], "perturb_vs_no_perturb_by_judge")
    ranker_compare_dir = os.path.join(dirs["line"], "ranker_agreement")
    os.makedirs(overall_dir, exist_ok=True)
    os.makedirs(by_category_perturb_dir, exist_ok=True)
    os.makedirs(by_category_np_dir, exist_ok=True)
    os.makedirs(judge_compare_dir, exist_ok=True)
    os.makedirs(ranker_compare_dir, exist_ok=True)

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

    keepm_specs = {
        "gpt5": {
            "runner": runners["gpt5"],
            "categories": list(runners["gpt5"].task_order),
            "m_values_by_category": {
                cat: runners["gpt5"].effective_m_values(args.m_min, args.m_max, categories=[cat])
                for cat in runners["gpt5"].task_order
            },
            "mu": float(args.baseline_mu),
            "truncate_metric": args.truncate_metric,
            "ranker_key": str(judge_infos["gpt5"]["report_ranker"]["selected_ranker"]),
            "optimizer_name": str(judge_infos["gpt5"]["report_ranker"]["selected_optimizer"]),
        },
        "prometheus": {
            "runner": runners["prometheus"],
            "categories": list(runners["prometheus"].task_order),
            "m_values_by_category": {
                cat: runners["prometheus"].effective_m_values(args.m_min, args.m_max, categories=[cat])
                for cat in runners["prometheus"].task_order
            },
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
            "m_values_by_category": {
                cat: runners["gpt5_no_perturb"].effective_m_values(args.m_min, args.m_max, categories=[cat])
                for cat in runners["gpt5_no_perturb"].task_order
            },
            "mu": float(args.baseline_mu),
            "truncate_metric": args.truncate_metric,
            "ranker_key": str(judge_infos["gpt5"]["report_ranker"]["selected_ranker"]),
            "optimizer_name": str(judge_infos["gpt5"]["report_ranker"]["selected_optimizer"]),
        }
    if runners["prometheus_no_perturb"] is not None:
        keepm_specs["prometheus_no_perturb"] = {
            "runner": runners["prometheus_no_perturb"],
            "categories": list(runners["prometheus_no_perturb"].task_order),
            "m_values_by_category": {
                cat: runners["prometheus_no_perturb"].effective_m_values(args.m_min, args.m_max, categories=[cat])
                for cat in runners["prometheus_no_perturb"].task_order
            },
            "mu": float(args.baseline_mu),
            "truncate_metric": args.truncate_metric,
            "ranker_key": str(judge_infos["prometheus"]["report_ranker"]["selected_ranker"]),
            "optimizer_name": str(judge_infos["prometheus"]["report_ranker"]["selected_optimizer"]),
        }

    keepm_grid = parallel_precompute_keepm_grid(keepm_specs, parallel_options=parallel_options)

    perturb_keepm_records_by_metric = {}
    no_perturb_keepm_records_by_metric = {}

    for distance_key, distance_label in DISTANCE_SPECS:
        metric_overall_dir = os.path.join(overall_dir, distance_key)
        os.makedirs(metric_overall_dir, exist_ok=True)

        perturb_keepm_records = {}
        for judge_name in ("gpt5", "prometheus"):
            runner = runners[judge_name]
            m_values = runner.effective_m_values(args.m_min, args.m_max, categories=runner.task_order)
            records = keepm_records_from_precomputed(
                keepm_grid.get(judge_name, {}),
                categories=runner.task_order,
                m_values=m_values,
                distance_key=distance_key,
            )
            perturb_keepm_records[judge_name] = records
            with open(os.path.join(metric_overall_dir, f"{judge_name}_keepm_records.json"), "w", encoding="utf-8") as f:
                json.dump(records, f, ensure_ascii=False, indent=2)

        perturb_keepm_records_by_metric[distance_key] = perturb_keepm_records
        plot_keepm_overall(
            perturb_keepm_records,
            title=f"Overall keep-$K$ curves ({pretty_distance_ylabel(distance_label)}; {truncate_metric_paper_label(args.truncate_metric, args.baseline_mu)})",
            out_base=os.path.join(metric_overall_dir, "perturb_keepm_overall"),
            ylabel=distance_label,
        )

        no_perturb_keepm_records = {}
        for judge_name in ("gpt5_no_perturb", "prometheus_no_perturb"):
            runner = runners[judge_name]
            if runner is None or len(runner.task_order) == 0:
                no_perturb_keepm_records[judge_name] = []
                continue
            m_values = runner.effective_m_values(args.m_min, args.m_max, categories=runner.task_order)
            records = keepm_records_from_precomputed(
                keepm_grid.get(judge_name, {}),
                categories=runner.task_order,
                m_values=m_values,
                distance_key=distance_key,
            )
            no_perturb_keepm_records[judge_name] = records
            with open(os.path.join(metric_overall_dir, f"{judge_name}_keepm_records.json"), "w", encoding="utf-8") as f:
                json.dump(records, f, ensure_ascii=False, indent=2)

        no_perturb_keepm_records_by_metric[distance_key] = no_perturb_keepm_records
        plot_keepm_overall(
            no_perturb_keepm_records,
            title=f"Sampling-only keep-$K$ curves ({pretty_distance_ylabel(distance_label)}; {truncate_metric_paper_label(args.truncate_metric, args.baseline_mu)})",
            out_base=os.path.join(metric_overall_dir, "no_perturb_keepm_overall"),
            ylabel=distance_label,
        )
        
    # judge-wise: perturb vs sampling on the same plot (Spearman rho distance)
    perturb_compare_records = perturb_keepm_records_by_metric.get("spearman_rho_dist", {})
    sampling_compare_records = no_perturb_keepm_records_by_metric.get("spearman_rho_dist", {})
    spearman_distance_label = pretty_distance_ylabel("Spearman rho distance")

    if perturb_compare_records.get("gpt5") and sampling_compare_records.get("gpt5_no_perturb"):
        gpt5_compare_records = {
            "gpt5": perturb_compare_records["gpt5"],
            "gpt5_no_perturb": sampling_compare_records["gpt5_no_perturb"],
        }
        with open(os.path.join(judge_compare_dir, "gpt5_perturb_vs_no_perturb_records.json"), "w", encoding="utf-8") as f:
            json.dump(gpt5_compare_records, f, ensure_ascii=False, indent=2)
        plot_keepm_overall(
            gpt5_compare_records,
            title=f"GPT-5: perturbation vs sampling ({spearman_distance_label}; {truncate_metric_paper_label(args.truncate_metric, args.baseline_mu)})",
            out_base=os.path.join(judge_compare_dir, "gpt5_perturb_vs_no_perturb_spearman"),
            ylabel="Spearman rho distance",
        )

    if perturb_compare_records.get("prometheus") and sampling_compare_records.get("prometheus_no_perturb"):
        prom_compare_records = {
            "prometheus": perturb_compare_records["prometheus"],
            "prometheus_no_perturb": sampling_compare_records["prometheus_no_perturb"],
        }
        with open(os.path.join(judge_compare_dir, "prometheus_perturb_vs_no_perturb_records.json"), "w", encoding="utf-8") as f:
            json.dump(prom_compare_records, f, ensure_ascii=False, indent=2)
        plot_keepm_overall(
            prom_compare_records,
            title=f"Prometheus: perturbation vs sampling ({spearman_distance_label}; {truncate_metric_paper_label(args.truncate_metric, args.baseline_mu)})",
            out_base=os.path.join(judge_compare_dir, "prometheus_perturb_vs_no_perturb_spearman"),
            ylabel="Spearman rho distance",
        )

    # ranker agreement: Bradley-Terry vs Davidson tie model

    ranker_compare_rows = {
        "gpt5": _build_ranker_agreement_rows(
            runners["gpt5"],
            judge_infos["gpt5"],
            keep_m=int(args.keep_m_report),
            mu=float(args.baseline_mu),
            truncate_metric=args.truncate_metric,
        ),
        "prometheus": _build_ranker_agreement_rows(
            runners["prometheus"],
            judge_infos["prometheus"],
            keep_m=int(args.keep_m_report),
            mu=float(args.baseline_mu),
            truncate_metric=args.truncate_metric,
        ),
    }

    with open(os.path.join(ranker_compare_dir, "bt_vs_davidson_rows.json"), "w", encoding="utf-8") as f:
        json.dump(ranker_compare_rows, f, ensure_ascii=False, indent=2)

    _plot_ranker_agreement(
        ranker_compare_rows,
        title=f"Bradley-Terry vs Davidson ranking gap ($K={args.keep_m_report}$; {truncate_metric_paper_label(args.truncate_metric, args.baseline_mu)})",
        out_base=os.path.join(ranker_compare_dir, "bt_vs_davidson_rank_gap"),
        distance_key="spearman_rho_dist",
    )

    if not args.skip_category_plots:
        for distance_key, distance_label in DISTANCE_SPECS:
            metric_perturb_dir = os.path.join(by_category_perturb_dir, distance_key)
            metric_np_dir = os.path.join(by_category_np_dir, distance_key)
            os.makedirs(metric_perturb_dir, exist_ok=True)
            os.makedirs(metric_np_dir, exist_ok=True)

            for category in TASK_ORDER:
                per_judge_records = {}
                for judge_name in ("gpt5", "prometheus"):
                    runner = runners[judge_name]
                    m_values = runner.effective_m_values(args.m_min, args.m_max, categories=[category])
                    per_judge_records[judge_name] = keepm_records_from_precomputed(
                        keepm_grid.get(judge_name, {}),
                        categories=[category],
                        m_values=m_values,
                        distance_key=distance_key,
                    )
                plot_keepm_category(
                    category,
                    per_judge_records,
                    title=f"{TASK_DISPLAY_LABELS[category]} keep-$K$ curves ({pretty_distance_ylabel(distance_label)})",
                    out_base=os.path.join(metric_perturb_dir, f"{category}_keepm"),
                    ylabel=distance_label,
                )

                np_per_judge_records = {}
                for judge_name in ("gpt5_no_perturb", "prometheus_no_perturb"):
                    runner = runners[judge_name]
                    if runner is None or category not in runner.task_order:
                        np_per_judge_records[judge_name] = []
                        continue
                    m_values = runner.effective_m_values(args.m_min, args.m_max, categories=[category])
                    np_per_judge_records[judge_name] = keepm_records_from_precomputed(
                        keepm_grid.get(judge_name, {}),
                        categories=[category],
                        m_values=m_values,
                        distance_key=distance_key,
                    )
                plot_keepm_category(
                    category,
                    np_per_judge_records,
                    title=f"{TASK_DISPLAY_LABELS[category]} keep-$K$ curves (sampling only; {pretty_distance_ylabel(distance_label)})",
                    out_base=os.path.join(metric_np_dir, f"{category}_keepm"),
                    ylabel=distance_label,
                )

    manifest = {
        "analysis_type": "keepm_line",
        "output_root": args.output_root,
        "active_models": list(MODELS),
        "truncate_metric": args.truncate_metric,
        "baseline_mu": float(args.baseline_mu),
        "m_min": int(args.m_min),
        "m_max": int(args.m_max),
        "keep_m_report": int(args.keep_m_report),
        "distance_metrics": [
            {"key": key, "label": label}
            for key, label in DISTANCE_SPECS
        ],
        "report_rankers": {
            judge_name: {
                "selected_ranker": judge_infos[judge_name]["report_ranker"]["selected_ranker"],
                "selected_optimizer": judge_infos[judge_name]["report_ranker"]["selected_optimizer"],
            }
            for judge_name in ("gpt5", "prometheus")
        },
        "paths": {
            "overall_dir": overall_dir,
            "by_category_perturb_dir": by_category_perturb_dir,
            "by_category_no_perturb_dir": by_category_np_dir,
            "judge_compare_dir": judge_compare_dir,
            "ranker_compare_dir": ranker_compare_dir,
            "optimizer_dir": dirs["optimizer"],
        },
    }
    write_manifest(os.path.join(dirs["reports"], "run_manifest.json"), manifest)

    print(json.dumps({
        "status": "ok",
        "analysis_type": "keepm_line",
        "output_root": args.output_root,
        "overall_dir": overall_dir,
        "by_category_perturb_dir": by_category_perturb_dir,
        "by_category_no_perturb_dir": by_category_np_dir,
        "manifest": os.path.join(dirs["reports"], "run_manifest.json"),
    }, ensure_ascii=False, indent=2))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
