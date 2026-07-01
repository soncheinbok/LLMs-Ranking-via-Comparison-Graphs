#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
keepm_dist.py

Generate keep-m line charts where each figure overlays the four normalized ranking
 distances for a single judge / perturbation setting.

This script is intentionally separate from keepm.py so the original
 single-distance workflow remains unchanged.

What is kept:
- fixed-20 model universe
- optimizer benchmarking + automatic report-ranker selection
- adaptive CPU-aware parallel precomputation
- perturb / no-perturb overall curves
- optional category-wise curves

What is changed:
- each figure overlays the 4 normalized distances on the same axes:
  * kendall_tau_norm
  * spearman_footrule_norm
  * spearman_rho_dist
  * chebyshev_norm
- one figure per judge / setting, so each plot stays at 4 lines instead of 8
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

try:
    import psutil  # optional
except Exception:
    psutil = None

import matplotlib.pyplot as plt
import numpy as np

from core import (
    DEFAULT_ARENA_CACHE_JSON,
    DEFAULT_OUTPUT_ROOT,
    DISTANCE_LABELS,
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
    aggregate_pair_counts_from_graphs,
    benchmark_main_judges,
    build_default_runners,
    compute_adaptive_ylim,
    ensure_output_dirs,
    fit_bt_ranker,
    fit_davidson_ranker,
    load_default_bundles,
    load_golden_sorts,
    paper_style,
    select_graphs_for_task,
    write_arena_mapping_files,
    write_dataset_audit_files,
    write_manifest,
    distance_paper_label,
    judge_paper_label,
    legend_kwargs,
    pretty_distance_ylabel,
    resolve_distance_ylim,
    truncate_metric_paper_label,
)

FOUR_DISTANCE_COLORS: Dict[str, str] = {
    "kendall_tau_norm": "#1F77B4",
    "spearman_footrule_norm": "#FF7F0E",
    "spearman_rho_dist": "#2CA02C",
    "chebyshev_norm": "#9467BD",
}

FOUR_DISTANCE_MARKERS: Dict[str, str] = {
    "kendall_tau_norm": "o",
    "spearman_footrule_norm": "s",
    "spearman_rho_dist": "^",
    "chebyshev_norm": "D",
}

FOUR_DISTANCE_LINESTYLES: Dict[str, str] = {
    "kendall_tau_norm": "-",
    "spearman_footrule_norm": "--",
    "spearman_rho_dist": "-.",
    "chebyshev_norm": ":",
}

_PAR_STATE: Dict[str, Any] = {}


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Keep-m line analysis with 4 normalized distance curves per figure.")
    parser.add_argument("--gpt5-input-dir", default=RAW_INPUT_DIR_GPT5)
    parser.add_argument("--prometheus-input-dir", default=RAW_INPUT_DIR_PROMETHEUS)
    parser.add_argument("--gpt5-no-perturb-input-dir", default=RAW_INPUT_DIR_NO_PERTURB_GPT5)
    parser.add_argument("--prometheus-no-perturb-input-dir", default=RAW_INPUT_DIR_NO_PERTURB_PROMETHEUS)
    parser.add_argument("--output-root", default=os.path.join(DEFAULT_OUTPUT_ROOT, "keepm_line_4dist"))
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


# =========================
# Adaptive parallel helpers
# =========================

def _init_parallel_state(state: Dict[str, Any]) -> None:
    global _PAR_STATE
    _PAR_STATE = state


def _visible_cpu_count() -> int:
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except Exception:
        return max(1, int(os.cpu_count() or 1))


def _read_proc_busy_fraction(sample_sec: float) -> Optional[float]:
    path = "/proc/stat"
    if not os.path.exists(path):
        return None

    def _read_once() -> Optional[Tuple[float, float]]:
        try:
            with open(path, "r", encoding="utf-8") as f:
                parts = f.readline().strip().split()
            if not parts or parts[0] != "cpu":
                return None
            vals = [float(x) for x in parts[1:]]
            if len(vals) < 7:
                return None
            user, nice, system, idle, iowait, irq, softirq = vals[:7]
            steal = vals[7] if len(vals) > 7 else 0.0
            idle_all = idle + iowait
            non_idle = user + nice + system + irq + softirq + steal
            total = idle_all + non_idle
            return idle_all, total
        except Exception:
            return None

    a = _read_once()
    if a is None:
        return None
    time.sleep(max(0.05, float(sample_sec)))
    b = _read_once()
    if b is None:
        return None

    idle_delta = float(b[0] - a[0])
    total_delta = float(b[1] - a[1])
    if total_delta <= 0.0:
        return None
    busy = 1.0 - idle_delta / total_delta
    return max(0.0, min(1.0, busy))


def _estimate_idle_cpus(sample_sec: float) -> Dict[str, Any]:
    logical = _visible_cpu_count()

    load1 = math.nan
    try:
        load1 = float(os.getloadavg()[0])
    except Exception:
        pass

    busy_fraction = None
    if psutil is not None:
        try:
            busy_fraction = float(psutil.cpu_percent(interval=max(0.05, float(sample_sec)))) / 100.0
        except Exception:
            busy_fraction = None

    if busy_fraction is None:
        busy_fraction = _read_proc_busy_fraction(sample_sec)

    idle_by_busy = None
    if busy_fraction is not None and math.isfinite(float(busy_fraction)):
        idle_by_busy = max(1, int(round(logical * (1.0 - float(busy_fraction)))))

    idle_by_load = None
    if math.isfinite(load1):
        idle_by_load = max(1, int(math.floor(float(logical) - float(load1))))

    idle_candidates = [x for x in (idle_by_busy, idle_by_load) if x is not None]
    idle_est = min(idle_candidates) if idle_candidates else logical

    return {
        "logical_cpus": int(logical),
        "busy_fraction": None if busy_fraction is None else float(busy_fraction),
        "load1": None if not math.isfinite(load1) else float(load1),
        "idle_by_busy": idle_by_busy,
        "idle_by_load": idle_by_load,
        "idle_estimate": int(max(1, idle_est)),
    }


def _auto_reserve_cpus(logical_cpus: int) -> int:
    logical_cpus = int(logical_cpus)
    if logical_cpus <= 8:
        return 1
    if logical_cpus <= 32:
        return 2
    if logical_cpus <= 96:
        return 4
    return max(8, int(math.ceil(logical_cpus * 0.05)))


def _choose_adaptive_worker_count(task_count: int, options: ParallelOptions) -> Tuple[int, Dict[str, Any]]:
    task_count = int(task_count)
    meta = _estimate_idle_cpus(sample_sec=float(options.sample_sec))
    if task_count <= 0:
        meta.update({"reserve_cpus": 0, "workers": 0, "task_count": 0})
        return 0, meta

    logical = int(meta["logical_cpus"])
    reserve = _auto_reserve_cpus(logical) if int(options.reserve_cpus) < 0 else max(0, int(options.reserve_cpus))

    if int(options.workers) > 0:
        workers = min(task_count, int(options.workers))
    else:
        idle_budget = max(1, int(meta["idle_estimate"]) - reserve)
        workers = max(1, int(math.floor(idle_budget * float(options.target_idle_frac))))
        workers = min(task_count, workers)

    meta.update({
        "reserve_cpus": int(reserve),
        "workers": int(workers),
        "task_count": int(task_count),
        "target_idle_frac": float(options.target_idle_frac),
    })
    return int(workers), meta


def _run_parallel_map(tasks: Sequence[Any], worker_fn, *, state: Dict[str, Any], desc: str, options: ParallelOptions) -> List[Any]:
    tasks = list(tasks)
    workers, meta = _choose_adaptive_worker_count(len(tasks), options)

    print(
        "[INFO] "
        + f"{desc} | tasks={len(tasks)} | "
        + f"logical_cpus={meta['logical_cpus']} | "
        + f"idle_est={meta['idle_estimate']} | "
        + f"busy_fraction={meta['busy_fraction']} | "
        + f"load1={meta['load1']} | "
        + f"reserve_cpus={meta['reserve_cpus']} | "
        + f"workers={workers}",
        flush=True,
    )

    if not tasks:
        return []
    if workers <= 1:
        _init_parallel_state(state)
        return [worker_fn(task) for task in tasks]

    available_methods = set(mp.get_all_start_methods())
    default_method = mp.get_start_method(allow_none=True) or "spawn"
    start_method = "fork" if "fork" in available_methods else default_method
    ctx = mp.get_context(start_method)
    chunksize = max(1, len(tasks) // max(1, workers * 8))

    if start_method == "fork":
        _init_parallel_state(state)
        with ctx.Pool(
            processes=workers,
            maxtasksperchild=max(1, int(options.maxtasksperchild)),
        ) as pool:
            return list(pool.imap_unordered(worker_fn, tasks, chunksize=chunksize))

    with ctx.Pool(
        processes=workers,
        initializer=_init_parallel_state,
        initargs=(state,),
        maxtasksperchild=max(1, int(options.maxtasksperchild)),
    ) as pool:
        return list(pool.imap_unordered(worker_fn, tasks, chunksize=chunksize))


# =========================
# Evaluation helpers
# =========================

def _evaluate_selected_graphs_direct(
    runner,
    category: str,
    selected_graphs,
    *,
    ranker_key: str,
    optimizer_name: str,
) -> Dict[str, Any]:
    golden_sort = list(runner.golden_by_category[category])

    if not selected_graphs:
        return {"status": "no_selected_graphs", "rank_result": None}

    wins, draws, weighted = aggregate_pair_counts_from_graphs(selected_graphs, len(runner.selected_models))
    try:
        if ranker_key == "method_1":
            rank_result = fit_bt_ranker(
                weighted,
                runner.selected_models,
                golden_sort=golden_sort,
                optimizer_names=[optimizer_name],
                maxiter=runner.maxiter,
                gtol=runner.gtol,
            )
        elif ranker_key == "method_2":
            rank_result = fit_davidson_ranker(
                wins,
                draws,
                runner.selected_models,
                golden_sort=golden_sort,
                optimizer_names=[optimizer_name],
                maxiter=runner.maxiter,
                gtol=runner.gtol,
                nu_floor=runner.nu_floor,
            )
        else:
            raise ValueError(f"Unsupported ranker_key={ranker_key}")
        return {"status": "ok", "rank_result": rank_result}
    except Exception as exc:
        return {"status": "error", "error": repr(exc), "rank_result": None}


def _worker_eval_selection_point(task: Tuple[str, str, int, float, str, str, str]) -> Dict[str, Any]:
    runner_key, category, keep_m, mu, truncate_metric, ranker_key, optimizer_name = task
    runner = _PAR_STATE["runners"][runner_key]
    graphs = runner.graphs_by_category.get(category, [])

    try:
        selected_graphs, selection_info = select_graphs_for_task(
            graphs,
            metric=truncate_metric,
            rank_scope="global",
            keep_k_per_question=1,
            keep_m_global=int(keep_m),
            mu=float(mu),
        )
        pack = _evaluate_selected_graphs_direct(
            runner,
            category,
            selected_graphs,
            ranker_key=ranker_key,
            optimizer_name=optimizer_name,
        )
        if pack.get("status") != "ok" or not pack.get("rank_result"):
            return {
                "runner_key": runner_key,
                "category": category,
                "m": int(keep_m),
                "mu": float(mu),
                "status": pack.get("status", "error"),
                "error": pack.get("error"),
                "proxy_score": float(selection_info.get("selection_score_mean", math.nan)),
                "distances_to_golden": {},
            }

        dist_map = {
            str(k): float(v)
            for k, v in pack["rank_result"].get("distances_to_golden", {}).items()
            if v is not None and math.isfinite(float(v))
        }
        return {
            "runner_key": runner_key,
            "category": category,
            "m": int(keep_m),
            "mu": float(mu),
            "status": "ok",
            "proxy_score": float(selection_info.get("selection_score_mean", math.nan)),
            "distances_to_golden": dist_map,
        }
    except Exception as exc:
        return {
            "runner_key": runner_key,
            "category": category,
            "m": int(keep_m),
            "mu": float(mu),
            "status": "error",
            "error": repr(exc),
            "proxy_score": math.nan,
            "distances_to_golden": {},
        }


def parallel_precompute_keepm_grid_all_distances(
    runner_specs: Mapping[str, Mapping[str, Any]],
    *,
    parallel_options: ParallelOptions,
) -> Dict[str, Dict[str, Dict[int, Dict[str, Any]]]]:
    registry = {runner_key: spec["runner"] for runner_key, spec in runner_specs.items()}
    tasks: List[Tuple[str, str, int, float, str, str, str]] = []

    out: Dict[str, Dict[str, Dict[int, Dict[str, Any]]]] = {}
    for runner_key, spec in runner_specs.items():
        out[runner_key] = {cat: {} for cat in spec["categories"]}
        for category in spec["categories"]:
            for m in spec["m_values_by_category"].get(category, []):
                tasks.append((
                    runner_key,
                    category,
                    int(m),
                    float(spec["mu"]),
                    str(spec["truncate_metric"]),
                    str(spec["ranker_key"]),
                    str(spec["optimizer_name"]),
                ))

    rows = _run_parallel_map(
        tasks,
        _worker_eval_selection_point,
        state={"runners": registry},
        desc="precompute keep-m grid (all distances)",
        options=parallel_options,
    )

    for row in rows:
        out.setdefault(row["runner_key"], {}).setdefault(row["category"], {})[int(row["m"])] = row
    return out


# =========================
# Record summarization
# =========================

def _extract_distance_from_grid_row(row: Mapping[str, Any], distance_key: str) -> float:
    if not row:
        return math.nan
    if str(row.get("status")) != "ok":
        return math.nan
    dist_map = row.get("distances_to_golden", {})
    if not isinstance(dist_map, Mapping):
        return math.nan
    value = dist_map.get(distance_key)
    if value is None:
        return math.nan
    try:
        value = float(value)
    except Exception:
        return math.nan
    return value if math.isfinite(value) else math.nan


def _summarize_per_task_distance_map(
    per_task: Mapping[str, float],
    *,
    categories: Sequence[str],
    distance_key: str,
) -> Dict[str, Any]:
    values: List[float] = []
    valid_map: Dict[str, float] = {}
    invalid: List[str] = []

    for category in categories:
        value = per_task.get(category)
        if value is None or not math.isfinite(float(value)):
            invalid.append(category)
            continue
        fv = float(value)
        values.append(fv)
        valid_map[category] = fv

    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {
            "status": "no_valid_tasks",
            "distance_key": distance_key,
            "label": DISTANCE_LABELS.get(distance_key, distance_key),
            "mean": math.nan,
            "std": math.nan,
            "stderr": math.nan,
            "lower": math.nan,
            "upper": math.nan,
            "per_task": valid_map,
            "n_valid_tasks": 0,
            "invalid_tasks": invalid,
        }

    mean = float(arr.mean())
    if arr.size == 1:
        std = 0.0
        stderr = 0.0
        lower = upper = mean
    else:
        std = float(arr.std(ddof=1))
        stderr = std / math.sqrt(arr.size)
        band = 1.96 * stderr
        lower = mean - band
        upper = mean + band

    status = "ok" if arr.size >= min(len(categories), len(TASK_ORDER)) else "partial"
    return {
        "status": status,
        "distance_key": distance_key,
        "label": DISTANCE_LABELS.get(distance_key, distance_key),
        "mean": mean,
        "std": std,
        "stderr": stderr,
        "lower": lower,
        "upper": upper,
        "per_task": valid_map,
        "n_valid_tasks": int(arr.size),
        "invalid_tasks": invalid,
    }


def keepm_records_from_grid(
    grid_for_runner: Mapping[str, Mapping[int, Mapping[str, Any]]],
    *,
    categories: Sequence[str],
    m_values: Sequence[int],
    distance_key: str,
) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for m in m_values:
        per_task: Dict[str, float] = {}
        for category in categories:
            row = grid_for_runner.get(category, {}).get(int(m))
            dist = _extract_distance_from_grid_row(row, distance_key)
            if math.isfinite(dist):
                per_task[category] = dist
        summary = _summarize_per_task_distance_map(
            per_task,
            categories=categories,
            distance_key=distance_key,
        )
        out.append({
            "m": int(m),
            "mean": float(summary["mean"]),
            "lower": float(summary["lower"]),
            "upper": float(summary["upper"]),
            "per_task": dict(summary["per_task"]),
            "status": summary["status"],
            "distance_key": distance_key,
            "distance_label": summary["label"],
        })
    return out


# =========================
# Plot helpers
# =========================

def _save_figure(fig: plt.Figure, out_base: str) -> None:
    fig.savefig(out_base + ".png", bbox_inches="tight")
    fig.savefig(out_base + ".pdf", bbox_inches="tight")
    plt.close(fig)


def _apply_axes_style(ax: plt.Axes, *, title: str, xlabel: str, ylabel: str, y_lim=None) -> None:
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if y_lim is not None:
        ax.set_ylim(*y_lim)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(True, axis="y", alpha=0.20)
    ax.grid(False, axis="x")




def _compact_fourdist_title(title: str) -> str:
    title = str(title)
    replacements = [
        (r"Normalized Spearman $\rho$ distance", r"$d_{\rho}$"),
        (r"Normalized Kendall $\tau$ distance", r"$d_{\tau}$"),
        ("Normalized Spearman footrule distance", r"$d_{F}$"),
        ("Normalized Chebyshev distance", r"$d_{\infty}$"),
        ("Normalized distance to the reference ranking", "Normalized ranking distance"),
    ]
    for old, new in replacements:
        title = title.replace(old, new)
    return title




def plot_four_distance_curves(
    records_by_distance: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    title: str,
    out_base: str,
    xlabel: str = r"Retained graphs, $K$",
    ylabel: str = r"Normalized distance to the reference ranking",
) -> None:
    fig, ax = plt.subplots(figsize=(9.75, 5.7))
    all_values: List[float] = []
    handle_count = 0

    for distance_key, _distance_label in DISTANCE_SPECS:
        records = records_by_distance.get(distance_key, [])
        if not records:
            continue
        x = np.asarray([float(r["m"]) for r in records], dtype=np.float64)
        y = np.asarray([float(r["mean"]) for r in records], dtype=np.float64)
        lo = np.asarray([float(r["lower"]) for r in records], dtype=np.float64)
        hi = np.asarray([float(r["upper"]) for r in records], dtype=np.float64)
        finite = np.isfinite(y)
        if finite.sum() == 0:
            continue
        x, y, lo, hi = x[finite], y[finite], lo[finite], hi[finite]
        color = FOUR_DISTANCE_COLORS.get(distance_key)
        marker = FOUR_DISTANCE_MARKERS.get(distance_key, "o")
        linestyle = FOUR_DISTANCE_LINESTYLES.get(distance_key, "-")
        ax.plot(
            x,
            y,
            linewidth=2.2,
            marker=marker,
            markersize=4.2,
            markerfacecolor="white",
            markeredgecolor=color,
            markeredgewidth=1.0,
            linestyle=linestyle,
            label=distance_paper_label(distance_key),
            color=color,
        )
        if np.isfinite(lo).all() and np.isfinite(hi).all():
            ax.fill_between(x, lo, hi, alpha=0.10, color=color)
        all_values.extend(y.tolist())
        all_values.extend(lo.tolist())
        all_values.extend(hi.tolist())
        handle_count += 1

    if not all_values:
        ax.text(0.5, 0.5, "No valid curves to draw", transform=ax.transAxes, ha="center", va="center")
        _apply_axes_style(ax, title="", xlabel=xlabel, ylabel=pretty_distance_ylabel(ylabel), y_lim=(0.0, 1.0))
    else:
        _apply_axes_style(ax, title="", xlabel=xlabel, ylabel=pretty_distance_ylabel(ylabel), y_lim=resolve_distance_ylim(all_values, pad=0.06, clamp_zero=True))
        ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))

    title_text = _compact_fourdist_title(title)
    fig.suptitle(title_text, y=0.982, fontsize=18.6)
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        legend_cfg = dict(legend_kwargs("half4", ncol=2 if handle_count > 2 else max(1, handle_count)))
        legend_cfg["loc"] = "upper center"
        legend_cfg["bbox_to_anchor"] = (0.5, 0.946)
        fig.legend(handles, labels, **legend_cfg)

    ylab = pretty_distance_ylabel(ylabel)
    left = 0.185 if len(ylab) >= 34 else 0.165
    fig.subplots_adjust(left=left, right=0.985, bottom=0.14, top=0.83)
    _save_figure(fig, out_base)


# =========================
# Main workflow
# =========================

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
    overall_perturb_dir = os.path.join(dirs["line"], "overall", "perturb")
    overall_no_perturb_dir = os.path.join(dirs["line"], "overall", "no_perturb")
    by_category_perturb_dir = os.path.join(dirs["line"], "by_category", "perturb")
    by_category_no_perturb_dir = os.path.join(dirs["line"], "by_category", "no_perturb")
    os.makedirs(overall_perturb_dir, exist_ok=True)
    os.makedirs(overall_no_perturb_dir, exist_ok=True)
    os.makedirs(by_category_perturb_dir, exist_ok=True)
    os.makedirs(by_category_no_perturb_dir, exist_ok=True)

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

    keepm_grid = parallel_precompute_keepm_grid_all_distances(keepm_specs, parallel_options=parallel_options)

    # overall plots: one figure = one judge/setting with 4 distance lines
    overall_manifest: Dict[str, Dict[str, str]] = {"perturb": {}, "no_perturb": {}}
    figure_records: Dict[str, Dict[str, Dict[str, List[Dict[str, Any]]]]] = {"perturb": {}, "no_perturb": {}}

    for judge_name in ("gpt5", "prometheus"):
        runner = runners[judge_name]
        m_values = runner.effective_m_values(args.m_min, args.m_max, categories=runner.task_order)
        records_by_distance: Dict[str, List[Dict[str, Any]]] = {}
        for distance_key, _distance_label in DISTANCE_SPECS:
            records_by_distance[distance_key] = keepm_records_from_grid(
                keepm_grid.get(judge_name, {}),
                categories=runner.task_order,
                m_values=m_values,
                distance_key=distance_key,
            )
        figure_records["perturb"][judge_name] = records_by_distance
        with open(os.path.join(overall_perturb_dir, f"{judge_name}_4dist_records.json"), "w", encoding="utf-8") as f:
            json.dump(records_by_distance, f, ensure_ascii=False, indent=2)
        out_base = os.path.join(overall_perturb_dir, f"{judge_name}_4dist_overall")
        plot_four_distance_curves(
            records_by_distance,
            title=f"{judge_paper_label(judge_name)} keep-$K$ curves ({truncate_metric_paper_label(args.truncate_metric, args.baseline_mu)})",
            out_base=out_base,
        )
        overall_manifest["perturb"][judge_name] = out_base + ".png"

    for judge_name in ("gpt5_no_perturb", "prometheus_no_perturb"):
        runner = runners[judge_name]
        if runner is None or len(runner.task_order) == 0:
            continue
        m_values = runner.effective_m_values(args.m_min, args.m_max, categories=runner.task_order)
        records_by_distance = {}
        for distance_key, _distance_label in DISTANCE_SPECS:
            records_by_distance[distance_key] = keepm_records_from_grid(
                keepm_grid.get(judge_name, {}),
                categories=runner.task_order,
                m_values=m_values,
                distance_key=distance_key,
            )
        figure_records["no_perturb"][judge_name] = records_by_distance
        with open(os.path.join(overall_no_perturb_dir, f"{judge_name}_4dist_records.json"), "w", encoding="utf-8") as f:
            json.dump(records_by_distance, f, ensure_ascii=False, indent=2)
        out_base = os.path.join(overall_no_perturb_dir, f"{judge_name}_4dist_overall")
        plot_four_distance_curves(
            records_by_distance,
            title=f"{judge_paper_label(judge_name)} keep-$K$ curves (sampling only; {truncate_metric_paper_label(args.truncate_metric, args.baseline_mu)})",
            out_base=out_base,
        )
        overall_manifest["no_perturb"][judge_name] = out_base + ".png"

    # optional category-wise plots: still 4 lines per figure, one judge / category / setting
    category_manifest: Dict[str, Dict[str, Dict[str, str]]] = {"perturb": {}, "no_perturb": {}}
    if not args.skip_category_plots:
        for judge_name in ("gpt5", "prometheus"):
            runner = runners[judge_name]
            judge_dir = os.path.join(by_category_perturb_dir, judge_name)
            os.makedirs(judge_dir, exist_ok=True)
            category_manifest["perturb"][judge_name] = {}
            for category in TASK_ORDER:
                if category not in runner.task_order:
                    continue
                m_values = runner.effective_m_values(args.m_min, args.m_max, categories=[category])
                records_by_distance = {}
                for distance_key, _distance_label in DISTANCE_SPECS:
                    records_by_distance[distance_key] = keepm_records_from_grid(
                        keepm_grid.get(judge_name, {}),
                        categories=[category],
                        m_values=m_values,
                        distance_key=distance_key,
                    )
                out_base = os.path.join(judge_dir, f"{category}_4dist")
                with open(out_base + ".json", "w", encoding="utf-8") as f:
                    json.dump(records_by_distance, f, ensure_ascii=False, indent=2)
                plot_four_distance_curves(
                    records_by_distance,
                    title=f"{judge_paper_label(judge_name)} | {TASK_DISPLAY_LABELS[category]}",
                    out_base=out_base,
                )
                category_manifest["perturb"][judge_name][category] = out_base + ".png"

        for judge_name in ("gpt5_no_perturb", "prometheus_no_perturb"):
            runner = runners[judge_name]
            if runner is None or len(runner.task_order) == 0:
                continue
            judge_dir = os.path.join(by_category_no_perturb_dir, judge_name)
            os.makedirs(judge_dir, exist_ok=True)
            category_manifest["no_perturb"][judge_name] = {}
            for category in TASK_ORDER:
                if category not in runner.task_order:
                    continue
                m_values = runner.effective_m_values(args.m_min, args.m_max, categories=[category])
                records_by_distance = {}
                for distance_key, _distance_label in DISTANCE_SPECS:
                    records_by_distance[distance_key] = keepm_records_from_grid(
                        keepm_grid.get(judge_name, {}),
                        categories=[category],
                        m_values=m_values,
                        distance_key=distance_key,
                    )
                out_base = os.path.join(judge_dir, f"{category}_4dist")
                with open(out_base + ".json", "w", encoding="utf-8") as f:
                    json.dump(records_by_distance, f, ensure_ascii=False, indent=2)
                plot_four_distance_curves(
                    records_by_distance,
                    title=f"{judge_paper_label(judge_name)} | {TASK_DISPLAY_LABELS[category]} (sampling only)",
                    out_base=out_base,
                )
                category_manifest["no_perturb"][judge_name][category] = out_base + ".png"

    manifest = {
        "analysis_type": "keepm_line_4dist",
        "output_root": args.output_root,
        "active_models": list(MODELS),
        "truncate_metric": args.truncate_metric,
        "baseline_mu": float(args.baseline_mu),
        "m_min": int(args.m_min),
        "m_max": int(args.m_max),
        "keep_m_report": int(args.keep_m_report),
        "distance_metrics": [
            {"key": key, "label": DISTANCE_LABELS.get(key, label)}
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
            "overall_perturb_dir": overall_perturb_dir,
            "overall_no_perturb_dir": overall_no_perturb_dir,
            "by_category_perturb_dir": by_category_perturb_dir,
            "by_category_no_perturb_dir": by_category_no_perturb_dir,
            "optimizer_dir": dirs["optimizer"],
        },
        "overall_figures": overall_manifest,
        "category_figures": category_manifest,
    }
    write_manifest(os.path.join(dirs["reports"], "run_manifest.json"), manifest)

    print(json.dumps({
        "status": "ok",
        "analysis_type": "keepm_line_4dist",
        "output_root": args.output_root,
        "overall_perturb_figures": overall_manifest["perturb"],
        "overall_no_perturb_figures": overall_manifest["no_perturb"],
        "manifest": os.path.join(dirs["reports"], "run_manifest.json"),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
