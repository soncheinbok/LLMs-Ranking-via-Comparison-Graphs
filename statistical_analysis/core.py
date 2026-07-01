#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
core.py

Shared utilities for the split fixed-20 analysis scripts.

This module keeps the original core logic:
- fixed 20-model loading / auditing
- graph truncation and cycle metrics
- BT / Davidson rankers
- adaptive CPU-aware multiprocessing
- keep-m evaluation, mu analysis, bar-baseline helpers

It also adds a basic graph-statistics analysis layer for the raw/subgraph jsonl files.
"""

from __future__ import annotations

import collections
import hashlib
import json
import math
import multiprocessing as mp
import os
import random
import time
import urllib.request
import warnings
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

try:
    import psutil  # optional
except Exception:
    psutil = None

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
from scipy.optimize import minimize
from scipy.special import expit


# Raw pairwise-comparison directories used by all analyses in this flat open-code bundle.
OPEN_CODE_ROOT = os.getenv(
    "RANKING_OPEN_ROOT",
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..")),
)
DATA_ROOT = os.path.join(OPEN_CODE_ROOT, "data")
RAW_INPUT_DIR_GPT5 = os.path.join(DATA_ROOT, "pairwise_compare_output")
RAW_INPUT_DIR_PROMETHEUS = os.path.join(DATA_ROOT, "pairwise_compare_output_prometheus")
RAW_INPUT_DIR_NO_PERTURB_GPT5 = os.path.join(DATA_ROOT, "pairwise_compare_output_no_perturb")
RAW_INPUT_DIR_NO_PERTURB_PROMETHEUS = os.path.join(DATA_ROOT, "pairwise_compare_output_no_perturb_prometheus")

# The basic graph-statistics script uses the same fixed-20 subgraph directories.
BASIC_STATS_INPUT_DIR_GPT5 = RAW_INPUT_DIR_GPT5
BASIC_STATS_INPUT_DIR_PROMETHEUS = RAW_INPUT_DIR_PROMETHEUS
BASIC_STATS_INPUT_DIR_NO_PERTURB_GPT5 = RAW_INPUT_DIR_NO_PERTURB_GPT5
BASIC_STATS_INPUT_DIR_NO_PERTURB_PROMETHEUS = RAW_INPUT_DIR_NO_PERTURB_PROMETHEUS

DEFAULT_OUTPUT_ROOT = os.path.join(OPEN_CODE_ROOT, "figures", "statistical_analysis")
DEFAULT_ARENA_CACHE_JSON = os.path.join(DEFAULT_OUTPUT_ROOT, "reports", "arena_mapping", "leaderboard-text.json")
ARENA_LEADERBOARD_JSON_URL = "https://raw.githubusercontent.com/lmarena/arena-catalog/main/data/leaderboard-text.json"

TASK_ORDER: List[str] = [
    "coding",
    "extraction",
    "humanities",
    "math",
    "reasoning",
    "roleplay",
    "stem",
    "writing",
]

TASK_DISPLAY_LABELS: Dict[str, str] = {
    "coding": "Coding",
    "extraction": "Extraction",
    "humanities": "Humanities",
    "math": "Math",
    "reasoning": "Reasoning",
    "roleplay": "Roleplay",
    "stem": "STEM",
    "writing": "Writing",
}

DRAW_LABELS = {"draw", "tie", "equal"}
PRIMARY_DISTANCE_KEY = "spearman_rho_dist"
PRIMARY_DISTANCE_LABEL = r"Normalized Spearman $\rho$ distance"
BT_OPTIMIZERS = ("newton", "fixed_point", "mm", "bfgs", "lbfgsb")
DAVIDSON_OPTIMIZERS = ("newton", "fixed_point", "mm", "bfgs", "lbfgsb")
CLOSED_FORM_OPTIMIZERS = ("closed_form",)
RANKER_KEYS = ("method_1", "method_2", "method_3", "method_4", "method_5")
RANKER_NAME_BY_KEY = {
    "method_1": "Bradley-Terry half-tie",
    "method_2": "Davidson explicit-tie",
    "method_3": "Copeland/ScoreWin",
    "method_4": "Rank Centrality",
    "method_5": "HodgeRank",
}
RANKER_PROBABILITY_MODEL = {
    "method_1": "bt",
    "method_2": "davidson",
    "method_3": "none",
    "method_4": "markov_chain",
    "method_5": "least_squares_flow",
}
DEFAULT_MU_VALUES = [0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0]

MODELS: List[str] = [
    "Phi-3-medium-4k-instruct",
    "Qwen1.5-14B-Chat",
    "granite-3.0-8b-instruct",
    "granite-3.1-2b-instruct",
    "Starling-LM-7B-beta",
    "granite-3.0-2b-instruct",
    "Mistral-7B-Instruct-v0.2",
    "Qwen1.5-7B-Chat",
    "gemma-7b-it",
    "zephyr-7b-beta",
    "phi-3-mini-4k-instruct",
    "gemma-1.1-2b-it",
    "Mistral-7B-Instruct-v0.1",
    "gemma-2-27b-it",
    "Mistral-Small-24B-Instruct-2501",
    "phi-4",
    "olmo-2-0325-32b-instruct",
    "gpt-4.1-nano-2025-04-14",
    "gemma-2-2b-it",
    "olmo-7b-instruct",
]
ACTIVE_MODEL_SET = set(MODELS)

KEEP_M_REPORT = 25
RANDOM_FIXED_M = 25
RANDOM_REPEATS = 10
MIN_VALID_TASKS_FOR_OVERALL = len(TASK_ORDER)

BAR_METHOD_ORDER = [
    "ours",                 # Truncate 25
    "no_truncation",        # No Truncate
    "score_of_win",         # Score of win
    "single_prompt",        # Single prompt
    "random_m25_mean10",    # Random 25
    "no_prompt_perturb",    # Sample 25
]

BAR_METHOD_LABELS = {
    "ours": "Truncate 25",
    "no_truncation": "No Truncate",
    "score_of_win": "Score of win",
    "single_prompt": "Single prompt",
    "random_m25_mean10": "Random 25",
    "no_prompt_perturb": "Sample 25",
}

BAR_METHOD_COLORS = {
    "ours": "#4E79A7",
    "no_truncation": "#F28E2B",
    "score_of_win": "#59A14F",
    "single_prompt": "#E15759",
    "random_m25_mean10": "#B07AA1",
    "no_prompt_perturb": "#76B7B2",
}
JUDGE_DISPLAY = {
    "gpt5": "GPT-5",
    "prometheus": "Prometheus",
    "gpt5_no_perturb": "GPT-5 (sampling only)",
    "prometheus_no_perturb": "Prometheus (sampling only)",
}
DISTANCE_SPECS: List[Tuple[str, str]] = [
    ("kendall_tau_norm", "Kendall tau"),
    ("spearman_footrule_norm", "Spearman footrule"),
    ("spearman_rho_dist", "Spearman rho distance"),
    ("chebyshev_norm", "Chebyshev"),
]
DISTANCE_LABELS = {k: v for k, v in DISTANCE_SPECS}

FROZEN_GOLDEN_SORTS = {
    "coding":     [9, 8, 11, 6, 7, 14, 15, 12, 16, 17, 13, 18, 19, 4, 2, 3, 5, 1, 10, 20],
    "extraction": [8, 9, 11, 7, 10, 14, 12, 13, 17, 16, 15, 19, 18, 3, 2, 4, 5, 1, 6, 20],
    "humanities": [7, 8, 12, 10, 9, 16, 13, 14, 17, 11, 15, 19, 18, 2, 3, 5, 4, 1, 6, 20],
    "math":       [6, 10, 8, 7, 11, 12, 14, 15, 16, 18, 13, 17, 19, 4, 3, 2, 5, 1, 9, 20],
    "reasoning":  [7, 10, 11, 6, 8, 14, 13, 15, 16, 17, 12, 18, 19, 5, 3, 4, 2, 1, 9, 20],
    "roleplay":   [10, 8, 12, 9, 7, 14, 11, 13, 19, 15, 16, 20, 17, 2, 4, 5, 3, 1, 6, 18],
    "stem":       [8, 10, 11, 9, 7, 14, 12, 13, 17, 16, 15, 20, 19, 4, 3, 5, 2, 1, 6, 18],
    "writing":    [8, 11, 12, 7, 10, 14, 13, 16, 18, 9, 15, 19, 17, 2, 4, 5, 3, 1, 6, 20],
}

ARENA_MODEL_SLUG_BY_LOCAL_NAME: Dict[str, str] = {
    "Phi-3-medium-4k-instruct": "phi-3-medium-4k-instruct",
    "Qwen1.5-14B-Chat": "qwen1.5-14b-chat",
    "granite-3.0-8b-instruct": "granite-3.0-8b-instruct",
    "granite-3.1-2b-instruct": "granite-3.1-2b-instruct",
    "Starling-LM-7B-beta": "starling-lm-7b-beta",
    "granite-3.0-2b-instruct": "granite-3.0-2b-instruct",
    "Mistral-7B-Instruct-v0.2": "mistral-7b-instruct-v0.2",
    "Qwen1.5-7B-Chat": "qwen1.5-7b-chat",
    "gemma-7b-it": "gemma-7b-it",
    "zephyr-7b-beta": "zephyr-7b-beta",
    "phi-3-mini-4k-instruct": "phi-3-mini-4k-instruct",
    "gemma-1.1-2b-it": "gemma-1.1-2b-it",
    "Mistral-7B-Instruct-v0.1": "mistral-7b-instruct",
    "gemma-2-27b-it": "gemma-2-27b-it",
    "Mistral-Small-24B-Instruct-2501": "mistral-small-24b-instruct-2501",
    "phi-4": "phi-4",
    "olmo-2-0325-32b-instruct": "olmo-2-0325-32b-instruct",
    "gpt-4.1-nano-2025-04-14": "gpt-4.1-nano-2025-04-14",
    "gemma-2-2b-it": "gemma-2-2b-it",
    "olmo-7b-instruct": "olmo-7b-instruct",
}

ARENA_MODEL_SLUG_CANDIDATES_BY_LOCAL_NAME: Dict[str, List[str]] = {
    k: [v] for k, v in ARENA_MODEL_SLUG_BY_LOCAL_NAME.items()
}
ARENA_MODEL_SLUG_CANDIDATES_BY_LOCAL_NAME["openchat_3.5"] = ["openchat-3.5", "openchat_3.5", "openchat-3.5-1210"]

MODEL_NAME_ALIASES: Dict[str, str] = {
    **{m: m for m in MODELS},
    **{m.lower(): m for m in MODELS},
    "Phi-3-mini-4k-instruct": "phi-3-mini-4k-instruct",
    "phi-3-medium-4k-instruct": "Phi-3-medium-4k-instruct",
}


def log(msg: str) -> None:
    print(msg, flush=True)


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _write_json(path: str, obj: Any) -> None:
    parent = os.path.dirname(path)
    if parent:
        _ensure_dir(parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def _write_jsonl(path: str, rows: Sequence[Mapping[str, Any]]) -> None:
    parent = os.path.dirname(path)
    if parent:
        _ensure_dir(parent)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(dict(row), ensure_ascii=False) + "\n")


def _category_from_path(path: str) -> str:
    base = os.path.basename(path)
    stem, _ = os.path.splitext(base)
    return stem.strip().lower()


def _safe_token(text: str) -> str:
    token = "".join(ch if (ch.isalnum() or ch in ("-", "_")) else "_" for ch in str(text))
    return token or "item"


def _count_words(text: Optional[str]) -> int:
    if not text:
        return 0
    return len(str(text).split())


def _normalize_draw_label(s: str) -> str:
    return str(s).strip().lower()


def _stable_hash(text: str) -> int:
    return int(hashlib.sha1(str(text).encode("utf-8")).hexdigest()[:12], 16)


def _candidate_rng_seed(master_seed: int, judge_name: str, category: str, repeat_index: int = 0) -> int:
    return int(master_seed) + _stable_hash(f"{judge_name}::{category}::{repeat_index}") % 2147483647


def _round_float_key(x: Optional[float], ndigits: int = 12) -> Optional[float]:
    if x is None:
        return None
    x = float(x)
    if math.isinf(x) or math.isnan(x):
        return x
    return round(x, ndigits)


def parse_mu_values(text: Optional[str]) -> List[float]:
    if text is None or str(text).strip() == "":
        return list(DEFAULT_MU_VALUES)
    values: List[float] = []
    for piece in str(text).split(","):
        piece = piece.strip()
        if not piece:
            continue
        values.append(float(piece))
    if not values:
        raise ValueError("mu-values is empty after parsing")
    return values


def validate_rank_vector(vec: Sequence[int], n: int, name: str) -> None:
    if not isinstance(vec, (list, tuple)):
        raise ValueError(f"{name} must be a list/tuple")
    if len(vec) != n:
        raise ValueError(f"{name} length mismatch: got {len(vec)} expected {n}")
    s = set(int(v) for v in vec)
    expected = set(range(1, n + 1))
    if s != expected:
        missing = sorted(expected - s)
        extra = sorted(s - expected)
        raise ValueError(f"{name} is not a permutation of 1..{n}; missing={missing[:5]} extra={extra[:5]}")


def rank_to_order(rank: Sequence[int]) -> List[int]:
    n = len(rank)
    order = [0] * n
    for item, r in enumerate(rank):
        order[int(r) - 1] = item
    return order


def _restrict_rank_vector_from_full(full_rank: Sequence[int], full_models: Sequence[str], sub_models: Sequence[str]) -> List[int]:
    full_index = {m: i for i, m in enumerate(full_models)}
    selected_indices = [full_index[m] for m in sub_models]
    paired = sorted(
        [(int(full_rank[full_idx]), local_idx) for local_idx, full_idx in enumerate(selected_indices)],
        key=lambda x: (x[0], x[1]),
    )
    out = [0] * len(sub_models)
    for pos, (_rank, local_idx) in enumerate(paired, 1):
        out[local_idx] = pos
    validate_rank_vector(out, len(sub_models), "restricted_rank")
    return out




@dataclass(frozen=True)
class ArenaTaskMeta:
    task: str
    arena_key: str
    leaderboard_name: str
    exact: bool
    page_url: str


ARENA_TASK_MAPPING: Dict[str, ArenaTaskMeta] = {
    "coding": ArenaTaskMeta("coding", "coding", "Coding", True, "https://lmarena.ai/leaderboard?category=coding"),
    "extraction": ArenaTaskMeta("extraction", "if", "Instruction Following", False, "https://lmarena.ai/leaderboard?category=if"),
    "humanities": ArenaTaskMeta("humanities", "industry_writing_and_literature_and_language", "Writing, Literature & Language", False, "https://lmarena.ai/leaderboard?category=industry_writing_and_literature_and_language"),
    "math": ArenaTaskMeta("math", "math", "Math", True, "https://lmarena.ai/leaderboard?category=math"),
    "reasoning": ArenaTaskMeta("reasoning", "hard_english_6", "Hard Prompts (English)", False, "https://lmarena.ai/leaderboard?category=hard_english_6"),
    "roleplay": ArenaTaskMeta("roleplay", "multiturn", "Multi-Turn", False, "https://lmarena.ai/leaderboard?category=multiturn"),
    "stem": ArenaTaskMeta("stem", "industry_life_and_physical_and_social_science", "Life, Physical & Social Science", False, "https://lmarena.ai/leaderboard?category=industry_life_and_physical_and_social_science"),
    "writing": ArenaTaskMeta("writing", "creative_writing", "Creative Writing", True, "https://lmarena.ai/leaderboard?category=creative_writing"),
}


def _download_json(url: str, timeout: int = 30) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (compatible; core.py)"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = resp.read().decode("utf-8")
    return json.loads(data)


def _load_json_file(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _build_rank_vector_from_ratings(task: str, category_blob: Mapping[str, Any], models: Sequence[str]) -> Tuple[List[int], List[Dict[str, Any]]]:
    rows: List[Dict[str, Any]] = []
    model_to_idx = {m: i for i, m in enumerate(models)}
    for local_name in models:
        slug = ARENA_MODEL_SLUG_BY_LOCAL_NAME.get(local_name)
        if slug is None:
            raise KeyError(f"Missing Arena slug mapping for model={local_name}")
        if slug not in category_blob:
            raise KeyError(f"Arena category={task} missing slug={slug} (model={local_name})")
        entry = category_blob[slug]
        rows.append({
            "local_model_name": local_name,
            "arena_slug": slug,
            "rating": float(entry["rating"]),
            "rating_q025": entry.get("rating_q025"),
            "rating_q975": entry.get("rating_q975"),
        })
    sorted_rows = sorted(rows, key=lambda row: (-float(row["rating"]), str(row["local_model_name"]).lower()))
    rank_vec = [0] * len(models)
    for pos, row in enumerate(sorted_rows, 1):
        rank_vec[model_to_idx[row["local_model_name"]]] = pos
    validate_rank_vector(rank_vec, len(models), f"golden_{task}")
    return rank_vec, sorted_rows


def load_golden_sorts(*, mode: str = "official_auto", local_json_path: Optional[str] = None, cache_path: Optional[str] = None, models: Sequence[str] = MODELS) -> Tuple[Dict[str, List[int]], Dict[str, Any]]:
    cache_path = cache_path or DEFAULT_ARENA_CACHE_JSON
    mode = str(mode).strip().lower()
    data = None
    notes: List[str] = []
    source = None
    if mode == "embedded":
        source = "embedded_fallback"
    elif mode == "local_json":
        if not local_json_path:
            raise ValueError("--arena-local-json is required when mode=local_json")
        data = _load_json_file(local_json_path)
        source = f"local_json:{local_json_path}"
    elif mode == "official_auto":
        if local_json_path and os.path.exists(local_json_path):
            try:
                data = _load_json_file(local_json_path)
                source = f"local_json:{local_json_path}"
            except Exception as exc:
                notes.append(f"failed_local_json={exc!r}")
        if data is None and os.path.exists(cache_path):
            try:
                data = _load_json_file(cache_path)
                source = f"cache:{cache_path}"
            except Exception as exc:
                notes.append(f"failed_cache={exc!r}")
        if data is None:
            try:
                data = _download_json(ARENA_LEADERBOARD_JSON_URL, timeout=30)
                source = "download:official"
                _write_json(cache_path, data)
            except Exception as exc:
                notes.append(f"failed_download={exc!r}")
        if data is None:
            source = "embedded_fallback"
            notes.append("fell_back_to_embedded")
    else:
        raise ValueError(f"Unsupported golden source mode: {mode}")

    mapping_report: Dict[str, Any] = {
        "source": source,
        "notes": notes,
        "official_json_url": ARENA_LEADERBOARD_JSON_URL,
        "active_models": list(models),
        "tasks": {},
    }
    if data is None:
        golden = {cat: list(FROZEN_GOLDEN_SORTS[cat]) for cat in TASK_ORDER}
        for cat in TASK_ORDER:
            meta = ARENA_TASK_MAPPING[cat]
            mapping_report["tasks"][cat] = {
                "task": cat,
                "arena_key": meta.arena_key,
                "leaderboard_name": meta.leaderboard_name,
                "exact": bool(meta.exact),
                "page_url": meta.page_url,
                "used_embedded_frozen_sort": True,
                "golden_sort": list(golden[cat]),
            }
        return golden, mapping_report

    golden: Dict[str, List[int]] = {}
    for cat in TASK_ORDER:
        meta = ARENA_TASK_MAPPING[cat]
        if meta.arena_key not in data:
            raise KeyError(f"Official Arena JSON missing category key={meta.arena_key}")
        rank_vec, rating_rows = _build_rank_vector_from_ratings(cat, data[meta.arena_key], models)
        golden[cat] = rank_vec
        mapping_report["tasks"][cat] = {
            "task": cat,
            "arena_key": meta.arena_key,
            "leaderboard_name": meta.leaderboard_name,
            "exact": bool(meta.exact),
            "page_url": meta.page_url,
            "used_embedded_frozen_sort": False,
            "golden_sort": list(rank_vec),
            "ratings_desc": rating_rows,
        }
    return golden, mapping_report


def write_arena_mapping_files(output_root: str, mapping_report: Mapping[str, Any]) -> None:
    out_dir = os.path.join(output_root, "reports", "arena_mapping")
    _ensure_dir(out_dir)
    _write_json(os.path.join(out_dir, "arena_task_mapping.json"), mapping_report)
    lines = ["Arena task mapping used by the split fixed20 scripts", "", f"Source: {mapping_report.get('source')}", ""]
    for task in TASK_ORDER:
        item = mapping_report["tasks"][task]
        suffix = "" if bool(item["exact"]) else " *approximate"
        lines.append(f"- {task}: {item['leaderboard_name']} | arena_key={item['arena_key']} | page={item['page_url']}{suffix}")
    with open(os.path.join(out_dir, "arena_task_mapping.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

class _FenwickTree:
    def __init__(self, n: int) -> None:
        self.n = int(n)
        self.bit = [0] * (self.n + 1)

    def add(self, i: int, delta: int) -> None:
        while i <= self.n:
            self.bit[i] += delta
            i += i & -i

    def sum(self, i: int) -> int:
        out = 0
        while i > 0:
            out += self.bit[i]
            i -= i & -i
        return out


def kendall_tau_distance(rank_a: Sequence[int], rank_b: Sequence[int]) -> int:
    n = len(rank_a)
    validate_rank_vector(rank_a, n, "rank_a")
    validate_rank_vector(rank_b, n, "rank_b")
    order_a = rank_to_order(rank_a)
    seq = [rank_b[item] for item in order_a]
    ft = _FenwickTree(n)
    inv = 0
    seen = 0
    for v in seq:
        inv += seen - ft.sum(int(v))
        ft.add(int(v), 1)
        seen += 1
    return int(inv)


def kendall_tau_distance_normalized(rank_a: Sequence[int], rank_b: Sequence[int]) -> float:
    n = len(rank_a)
    max_d = n * (n - 1) // 2
    return 0.0 if max_d == 0 else float(kendall_tau_distance(rank_a, rank_b)) / float(max_d)


def spearman_footrule_distance(rank_a: Sequence[int], rank_b: Sequence[int]) -> int:
    n = len(rank_a)
    validate_rank_vector(rank_a, n, "rank_a")
    validate_rank_vector(rank_b, n, "rank_b")
    return int(sum(abs(int(rank_a[i]) - int(rank_b[i])) for i in range(n)))


def spearman_footrule_distance_normalized(rank_a: Sequence[int], rank_b: Sequence[int]) -> float:
    n = len(rank_a)
    d = spearman_footrule_distance(rank_a, rank_b)
    max_d = (n * n) // 2 if (n % 2 == 0) else (n * n - 1) // 2
    return 0.0 if max_d == 0 else float(d) / float(max_d)


def spearman_squared_distance(rank_a: Sequence[int], rank_b: Sequence[int]) -> int:
    n = len(rank_a)
    validate_rank_vector(rank_a, n, "rank_a")
    validate_rank_vector(rank_b, n, "rank_b")
    return int(sum((int(rank_a[i]) - int(rank_b[i])) ** 2 for i in range(n)))


def spearman_rho_distance_normalized(rank_a: Sequence[int], rank_b: Sequence[int]) -> float:
    n = len(rank_a)
    ssd = spearman_squared_distance(rank_a, rank_b)
    denom = n * (n * n - 1)
    if denom == 0:
        return 0.0
    rho = 1.0 - (6.0 * float(ssd)) / float(denom)
    return (1.0 - rho) / 2.0


def chebyshev_distance(rank_a: Sequence[int], rank_b: Sequence[int]) -> int:
    n = len(rank_a)
    validate_rank_vector(rank_a, n, "rank_a")
    validate_rank_vector(rank_b, n, "rank_b")
    return int(max(abs(int(rank_a[i]) - int(rank_b[i])) for i in range(n)))


def chebyshev_distance_normalized(rank_a: Sequence[int], rank_b: Sequence[int]) -> float:
    n = len(rank_a)
    max_d = max(1, n - 1)
    return float(chebyshev_distance(rank_a, rank_b)) / float(max_d)


def compute_requested_distances(golden: Sequence[int], actual: Sequence[int]) -> Dict[str, float]:
    n = len(golden)
    validate_rank_vector(golden, n, "golden")
    validate_rank_vector(actual, n, "actual")
    return {
        "kendall_tau_norm": kendall_tau_distance_normalized(golden, actual),
        "spearman_footrule_norm": spearman_footrule_distance_normalized(golden, actual),
        "spearman_rho_dist": spearman_rho_distance_normalized(golden, actual),
        "chebyshev_norm": chebyshev_distance_normalized(golden, actual),
    }


def subrank_from_full_golden(full_golden: Sequence[int], selected_global_indices: Sequence[int]) -> List[int]:
    selected_global_indices = list(selected_global_indices)
    k = len(selected_global_indices)
    ranks = [0] * k
    order_local = sorted(range(k), key=lambda local_i: (int(full_golden[selected_global_indices[local_i]]), selected_global_indices[local_i]))
    for pos, local_i in enumerate(order_local, 1):
        ranks[local_i] = pos
    validate_rank_vector(ranks, k, "sub_golden_sort")
    return ranks


@dataclass(frozen=True)
class PairwiseRecord:
    question_id: int
    graph_id: int
    category: str
    model_a: str
    model_b: str
    model_win: str
    answer_a: Optional[str]
    answer_b: Optional[str]
    source_file: str
    source_line: int


@dataclass(frozen=True)
class GroupMeta:
    source_order: int
    source_file: str
    first_line: int


@dataclass(frozen=True)
class GroupGraph:
    category: str
    question_id: int
    graph_id: int
    source_order: int
    source_file: str
    first_line: int
    adj_full: np.ndarray


@dataclass
class DatasetBundle:
    name: str
    input_dir: str
    groups_by_category: Dict[str, List["GroupGraph"]]
    task_order: List[str]
    avg_word_count_by_category_model: Dict[str, List[float]]
    available_categories: List[str]
    audit: Optional[Dict[str, Any]] = None


@dataclass
class GraphLite:
    category: str
    question_id: int
    graph_id: int
    source_order: int
    adj: np.ndarray
    tri_cycles: int
    quad_cycles: int
    draw_tri_cycles: int
    draw_quad_cycles: int
    bad_tri_cycles: int
    bad_quad_cycles: int
    source_file: str
    first_line: int


@dataclass(frozen=True)
class EvalConfig:
    mu: float
    truncate_metric: str
    rank_scope: str = "global"
    keep_k_per_question: int = 1
    keep_m_global: Optional[int] = None


def _choose_group_id(obj: Mapping[str, Any], mode: str) -> int:
    mode = str(mode).strip().lower()
    if mode == "legacy":
        for key in ("id_perturb", "id_sample", "graph_id"):
            if key in obj and obj[key] is not None:
                return int(obj[key])
        return 1
    if mode == "judge_perturb":
        for key in ("judge_prompt_graph_id", "judge_prompt_variant_id", "judge_prompt_id", "graph_id", "id_perturb", "id_sample"):
            if key in obj and obj[key] is not None:
                return int(obj[key])
        return 1
    if mode == "id_perturb":
        return int(obj.get("id_perturb", 1) or 1)
    if mode == "id_sample":
        return int(obj.get("id_sample", 1) or 1)
    if mode == "graph_id":
        return int(obj.get("graph_id", 1) or 1)
    raise ValueError(f"Unsupported group_id_mode={mode}")


def parse_record(obj: Dict[str, Any], *, fallback_category: str, source_file: str, source_line: int, group_id_mode: str) -> Optional[PairwiseRecord]:
    try:
        qid = int(obj.get("question_id", 1))
        gid = _choose_group_id(obj, group_id_mode)
        cat_raw = obj.get("category", fallback_category)
        category = str(cat_raw).strip().lower() if cat_raw is not None else fallback_category
        if not category:
            category = fallback_category
        return PairwiseRecord(
            question_id=qid,
            graph_id=gid,
            category=category,
            model_a=str(obj["model_a"]),
            model_b=str(obj["model_b"]),
            model_win=str(obj["model_win"]),
            answer_a=obj.get("answer_a"),
            answer_b=obj.get("answer_b"),
            source_file=source_file,
            source_line=source_line,
        )
    except Exception:
        return None


def load_records_from_jsonl(path: str, *, dataset_name: str, group_id_mode: str) -> Tuple[List[PairwiseRecord], Dict[str, Any]]:
    fallback_category = _category_from_path(path)
    rows: List[PairwiseRecord] = []
    parse_errors = 0
    invalid_rows = 0
    total_lines = 0
    with open(path, "r", encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            total_lines += 1
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                parse_errors += 1
                continue
            rec = parse_record(obj, fallback_category=fallback_category, source_file=path, source_line=ln, group_id_mode=group_id_mode)
            if rec is None:
                invalid_rows += 1
                continue
            rows.append(rec)
    return rows, {
        "dataset_name": dataset_name,
        "path": path,
        "total_lines": total_lines,
        "loaded_records": len(rows),
        "json_parse_errors": parse_errors,
        "invalid_rows": invalid_rows,
        "group_id_mode": group_id_mode,
    }


def group_records(records: Iterable[PairwiseRecord]) -> Tuple[Dict[Tuple[str, int, int], List[PairwiseRecord]], Dict[Tuple[str, int, int], GroupMeta]]:
    groups: Dict[Tuple[str, int, int], List[PairwiseRecord]] = {}
    meta: Dict[Tuple[str, int, int], GroupMeta] = {}
    order_counter_by_category: Dict[str, int] = {}
    for r in records:
        key = (r.category, int(r.question_id), int(r.graph_id))
        if key not in groups:
            order_counter_by_category.setdefault(r.category, 0)
            meta[key] = GroupMeta(source_order=order_counter_by_category[r.category], source_file=r.source_file, first_line=r.source_line)
            order_counter_by_category[r.category] += 1
            groups[key] = []
        groups[key].append(r)
    return groups, meta


def validate_and_build_full_adjacency(group_key: Tuple[str, int, int], recs: Sequence[PairwiseRecord], model_to_idx: Dict[str, int], n: int) -> Tuple[Optional[np.ndarray], Dict[str, Any]]:
    expected_pairs = n * (n - 1) // 2
    pair_seen: set[Tuple[int, int]] = set()
    adj = np.zeros((n, n), dtype=bool)
    bad_reasons: List[str] = []
    skipped_outside_model_records = 0
    duplicate_examples: List[Tuple[str, str]] = []
    active_record_count = 0
    for r in recs:
        a_in = r.model_a in model_to_idx
        b_in = r.model_b in model_to_idx
        if not a_in or not b_in:
            skipped_outside_model_records += 1
            continue
        active_record_count += 1
        ia = model_to_idx[r.model_a]
        ib = model_to_idx[r.model_b]
        if ia == ib:
            bad_reasons.append("self_comparison")
            continue
        i, j = (ia, ib) if ia < ib else (ib, ia)
        if (i, j) in pair_seen:
            bad_reasons.append("duplicate_pair")
            duplicate_examples.append((MODELS[i], MODELS[j]))
            continue
        pair_seen.add((i, j))
        win_norm = _normalize_draw_label(r.model_win)
        if win_norm in DRAW_LABELS:
            adj[ia, ib] = True
            adj[ib, ia] = True
            continue
        if r.model_win not in model_to_idx:
            bad_reasons.append("winner_unknown")
            continue
        iw = model_to_idx[r.model_win]
        if iw not in (ia, ib):
            bad_reasons.append("winner_not_in_pair")
            continue
        loser = ib if iw == ia else ia
        adj[iw, loser] = True
    info = {
        "group_key": {"category": group_key[0], "question_id": int(group_key[1]), "graph_id": int(group_key[2])},
        "record_count_total": len(recs),
        "record_count_active": active_record_count,
        "record_count_skipped_outside_models": skipped_outside_model_records,
        "unique_pair_count": len(pair_seen),
        "expected_pairs": expected_pairs,
        "duplicate_pair_examples": duplicate_examples[:5],
        "issue_counts": dict(collections.Counter(bad_reasons)),
    }
    if bad_reasons:
        info["status"] = "invalid_records"
        return None, info
    if len(pair_seen) != expected_pairs:
        info["status"] = "incomplete"
        info["missing_pairs"] = int(expected_pairs - len(pair_seen))
        return None, info
    info["status"] = "ok"
    return adj, info


def _build_avg_word_count_by_category(records: Sequence[PairwiseRecord], models: Sequence[str]) -> Dict[str, List[float]]:
    model_to_idx = {m: i for i, m in enumerate(models)}
    unique_texts: Dict[str, Dict[int, Dict[str, int]]] = {cat: {i: {} for i in range(len(models))} for cat in TASK_ORDER}

    def _push(cat: str, model_name: str, text: Optional[str]) -> None:
        if cat not in unique_texts or model_name not in model_to_idx or not text:
            return
        idx = model_to_idx[model_name]
        normalized = " ".join(str(text).split())
        wc = _count_words(normalized)
        slot = unique_texts[cat][idx]
        if normalized not in slot:
            slot[normalized] = wc
        else:
            slot[normalized] = min(slot[normalized], wc)

    for r in records:
        _push(r.category, r.model_a, r.answer_a)
        _push(r.category, r.model_b, r.answer_b)

    out: Dict[str, List[float]] = {}
    for cat in TASK_ORDER:
        arr: List[float] = []
        for idx in range(len(models)):
            values = list(unique_texts[cat][idx].values())
            arr.append(float(np.mean(values)) if values else float(1e9))
        out[cat] = arr
    return out


def load_dataset_bundle(name: str, input_dir: str, *, allow_missing_category_files: bool, group_id_mode: str = "legacy", audit_examples: int = 3) -> DatasetBundle:
    if not os.path.isdir(input_dir):
        if allow_missing_category_files:
            return DatasetBundle(
                name=name,
                input_dir=input_dir,
                groups_by_category={cat: [] for cat in TASK_ORDER},
                task_order=list(TASK_ORDER),
                avg_word_count_by_category_model={cat: [float(1e9)] * len(MODELS) for cat in TASK_ORDER},
                available_categories=[],
                audit={"dataset_name": name, "status": "missing_input_dir", "input_dir": input_dir},
            )
        raise NotADirectoryError(f"Input directory not found: {input_dir}")

    model_to_idx = {m: i for i, m in enumerate(MODELS)}
    records: List[PairwiseRecord] = []
    parse_stats_by_category: Dict[str, Dict[str, Any]] = {}
    existing_category_files: List[str] = []

    for category in TASK_ORDER:
        path = os.path.join(input_dir, f"{category}.jsonl")
        if not os.path.exists(path):
            if allow_missing_category_files:
                continue
            raise FileNotFoundError(f"Missing expected file: {path}")
        existing_category_files.append(category)
        cat_records, stats_pack = load_records_from_jsonl(path, dataset_name=name, group_id_mode=group_id_mode)
        records.extend(cat_records)
        parse_stats_by_category[category] = stats_pack

    grouped, meta = group_records(records)
    groups_by_category: Dict[str, List[GroupGraph]] = {cat: [] for cat in TASK_ORDER}
    audit: Dict[str, Any] = {"dataset_name": name, "input_dir": input_dir, "group_id_mode": group_id_mode, "active_models": list(MODELS), "categories": {}}

    for category in TASK_ORDER:
        cat_keys = [key for key in grouped.keys() if key[0] == category]
        cat_keys.sort(key=lambda key: meta[key].source_order)
        valid_graphs: List[GroupGraph] = []
        invalid_examples: List[Dict[str, Any]] = []
        status_counts: Dict[str, int] = collections.Counter()

        for key in cat_keys:
            recs = grouped[key]
            info_meta = meta[key]
            adj, info = validate_and_build_full_adjacency(key, recs, model_to_idx, len(MODELS))
            status_counts[str(info["status"])] += 1
            if adj is None:
                if len(invalid_examples) < audit_examples:
                    example = dict(info)
                    example["source_file"] = info_meta.source_file
                    example["first_line"] = info_meta.first_line
                    invalid_examples.append(example)
                continue
            valid_graphs.append(GroupGraph(
                category=category,
                question_id=key[1],
                graph_id=key[2],
                source_order=info_meta.source_order,
                source_file=info_meta.source_file,
                first_line=info_meta.first_line,
                adj_full=adj,
            ))

        valid_graphs.sort(key=lambda g: int(g.source_order))
        groups_by_category[category] = valid_graphs
        audit["categories"][category] = {
            "file_exists": category in existing_category_files,
            "total_group_count": len(cat_keys),
            "valid_group_count": len(valid_graphs),
            "invalid_group_count": len(cat_keys) - len(valid_graphs),
            "group_status_counts": dict(status_counts),
            "parse_stats": parse_stats_by_category.get(category, {}),
            "invalid_examples": invalid_examples,
        }

    avg_word_count = _build_avg_word_count_by_category(records, MODELS)
    available_categories = [cat for cat in TASK_ORDER if os.path.exists(os.path.join(input_dir, f"{category}.jsonl"))]
    return DatasetBundle(
        name=name,
        input_dir=input_dir,
        groups_by_category=groups_by_category,
        task_order=list(TASK_ORDER),
        avg_word_count_by_category_model=avg_word_count,
        available_categories=available_categories,
        audit=audit,
    )


def filter_bundle_graphs(bundle: DatasetBundle, graph_predicate, *, name_suffix: str) -> DatasetBundle:
    groups_by_category: Dict[str, List[GroupGraph]] = {}
    for cat in bundle.task_order:
        groups_by_category[cat] = [g for g in bundle.groups_by_category.get(cat, []) if graph_predicate(g)]
    available_categories = [cat for cat in bundle.task_order if groups_by_category.get(cat)]
    return DatasetBundle(
        name=f"{bundle.name}{name_suffix}",
        input_dir=bundle.input_dir,
        groups_by_category=groups_by_category,
        task_order=list(bundle.task_order),
        avg_word_count_by_category_model={cat: list(bundle.avg_word_count_by_category_model[cat]) for cat in bundle.task_order},
        available_categories=available_categories,
        audit=None,
    )


def write_dataset_audit_files(output_root: str, bundles: Sequence[DatasetBundle]) -> None:
    out_dir = os.path.join(output_root, "reports", "data_audit")
    _ensure_dir(out_dir)
    rows: List[Dict[str, Any]] = []
    for bundle in bundles:
        if bundle.audit is None:
            continue
        _write_json(os.path.join(out_dir, f"{_safe_token(bundle.name)}.json"), bundle.audit)
        row = {"dataset_name": bundle.name, "input_dir": bundle.input_dir}
        for cat in TASK_ORDER:
            item = bundle.audit.get("categories", {}).get(cat, {})
            row[f"{cat}_valid_groups"] = int(item.get("valid_group_count", 0))
            row[f"{cat}_total_groups"] = int(item.get("total_group_count", 0))
        rows.append(row)
    _write_jsonl(os.path.join(out_dir, "summary.jsonl"), rows)

def bidirectional_matrix(adj: np.ndarray) -> np.ndarray:
    return np.logical_and(adj, adj.T)


def count_tri_cycles(adj: np.ndarray) -> int:
    n = int(adj.shape[0])
    cnt = 0
    for a in range(n - 2):
        for b in range(a + 1, n - 1):
            for c in range(b + 1, n):
                if adj[a, b] and adj[b, c] and adj[c, a]:
                    cnt += 1
                if adj[a, c] and adj[c, b] and adj[b, a]:
                    cnt += 1
    return int(cnt)


def count_quad_cycles(adj: np.ndarray) -> int:
    n = int(adj.shape[0])
    cnt = 0
    for a in range(n - 3):
        for b in range(a + 1, n - 2):
            for c in range(b + 1, n - 1):
                for d in range(c + 1, n):
                    if adj[a, b] and adj[b, c] and adj[c, d] and adj[d, a]:
                        cnt += 1
                    if adj[a, d] and adj[d, c] and adj[c, b] and adj[b, a]:
                        cnt += 1
                    if adj[a, c] and adj[c, b] and adj[b, d] and adj[d, a]:
                        cnt += 1
                    if adj[a, d] and adj[d, b] and adj[b, c] and adj[c, a]:
                        cnt += 1
                    if adj[a, b] and adj[b, d] and adj[d, c] and adj[c, a]:
                        cnt += 1
                    if adj[a, c] and adj[c, d] and adj[d, b] and adj[b, a]:
                        cnt += 1
    return int(cnt)


def build_graphlite_from_full(group: GroupGraph, selected_global_indices: Sequence[int]) -> GraphLite:
    sel = np.asarray(list(selected_global_indices), dtype=int)
    adj = group.adj_full[np.ix_(sel, sel)].copy()
    bd = bidirectional_matrix(adj)
    tri = count_tri_cycles(adj)
    quad = count_quad_cycles(adj)
    draw_tri = count_tri_cycles(bd)
    draw_quad = count_quad_cycles(bd)
    bad_tri = tri - draw_tri
    bad_quad = quad - draw_quad
    return GraphLite(
        category=group.category,
        question_id=group.question_id,
        graph_id=group.graph_id,
        source_order=group.source_order,
        adj=adj,
        tri_cycles=tri,
        quad_cycles=quad,
        draw_tri_cycles=draw_tri,
        draw_quad_cycles=draw_quad,
        bad_tri_cycles=bad_tri,
        bad_quad_cycles=bad_quad,
        source_file=group.source_file,
        first_line=group.first_line,
    )


def build_graphs_by_category_for_subset(bundle: DatasetBundle, selected_global_indices: Sequence[int]) -> Dict[str, List[GraphLite]]:
    out: Dict[str, List[GraphLite]] = {}
    for category in bundle.task_order:
        out[category] = [build_graphlite_from_full(g, selected_global_indices) for g in bundle.groups_by_category.get(category, [])]
        out[category].sort(key=lambda x: int(x.source_order))
    return out


def _metric_value(graph: GraphLite, truncate_metric: str, mu: float) -> float:
    if truncate_metric == "bad_tri":
        return float(graph.bad_tri_cycles)
    if truncate_metric == "bad_quad":
        return float(graph.bad_quad_cycles)
    if truncate_metric == "bad_34":
        return float(graph.bad_tri_cycles) + float(mu) * float(graph.bad_quad_cycles)
    raise ValueError(f"Unsupported truncate_metric={truncate_metric}")


def _graph_summary_for_selection(graph: GraphLite, mu: float, truncate_metric: str) -> Dict[str, Any]:
    return {
        "category": graph.category,
        "question_id": graph.question_id,
        "graph_id": graph.graph_id,
        "source_order": graph.source_order,
        "bad_tri_cycles": int(graph.bad_tri_cycles),
        "bad_quad_cycles": int(graph.bad_quad_cycles),
        "selection_metric": truncate_metric,
        "selection_score": float(_metric_value(graph, truncate_metric, mu)),
    }


def select_graphs_for_task(graphs: Sequence[GraphLite], *, metric: str, rank_scope: str, keep_k_per_question: int, keep_m_global: Optional[int], mu: float) -> Tuple[List[GraphLite], Dict[str, Any]]:
    ordered_graphs = sorted(graphs, key=lambda g: int(g.source_order))
    if rank_scope == "question":
        grouped: Dict[int, List[GraphLite]] = defaultdict(list)
        for g in ordered_graphs:
            grouped[int(g.question_id)].append(g)
        selected: List[GraphLite] = []
        for _qid, items in grouped.items():
            items_sorted = sorted(items, key=lambda g: (_metric_value(g, metric, mu), int(g.source_order)))
            selected.extend(items_sorted[: int(keep_k_per_question)])
        selected.sort(key=lambda g: int(g.source_order))
    elif rank_scope == "global":
        if keep_m_global is None or int(keep_m_global) <= 0:
            raise ValueError("keep_m_global must be positive for rank_scope=global")
        if len(ordered_graphs) < int(keep_m_global):
            raise ValueError(f"category has only {len(ordered_graphs)} graphs but keep_m={int(keep_m_global)}")
        globally_sorted = sorted(ordered_graphs, key=lambda g: (_metric_value(g, metric, mu), int(g.source_order)))
        selected = globally_sorted[: int(keep_m_global)]
        selected.sort(key=lambda g: int(g.source_order))
    elif rank_scope == "none":
        selected = list(ordered_graphs)
    else:
        raise ValueError(f"Unsupported rank_scope={rank_scope}")
    selection_scores = [float(_metric_value(g, metric, mu)) for g in selected]
    info = {
        "rank_scope": rank_scope,
        "truncate_metric": metric,
        "keep_k_per_question": int(keep_k_per_question) if rank_scope == "question" else None,
        "keep_m_global": int(keep_m_global) if keep_m_global is not None else None,
        "selected_graph_count": len(selected),
        "total_graph_count": len(ordered_graphs),
        "selection_score_mean": float(np.mean(selection_scores)) if selection_scores else math.nan,
        "selection_score_median": float(np.median(selection_scores)) if selection_scores else math.nan,
        "selected_graphs": [_graph_summary_for_selection(g, mu, metric) for g in selected],
    }
    return selected, info


def aggregate_pair_counts_from_graphs(graphs: Sequence[GraphLite], n_models: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    wins = np.zeros((n_models, n_models), dtype=np.float64)
    draws = np.zeros((n_models, n_models), dtype=np.float64)
    for graph in graphs:
        adj = graph.adj
        for i in range(n_models - 1):
            for j in range(i + 1, n_models):
                if adj[i, j] and adj[j, i]:
                    draws[i, j] += 1.0
                    draws[j, i] += 1.0
                elif adj[i, j]:
                    wins[i, j] += 1.0
                elif adj[j, i]:
                    wins[j, i] += 1.0
                else:
                    raise ValueError(f"Incomplete subgraph pair detected in category={graph.category}, qid={graph.question_id}, gid={graph.graph_id}")
    weighted = wins + 0.5 * draws
    return wins, draws, weighted


def compute_scores_from_adj(adj: np.ndarray, win_score: float = 1.0, draw_score: float = 0.5) -> List[float]:
    n = int(adj.shape[0])
    scores = [0.0 for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if adj[i, j] and not adj[j, i]:
                scores[i] += float(win_score)
            elif adj[i, j] and adj[j, i]:
                scores[i] += float(draw_score)
    return scores


def compute_strict_win_counts(adj: np.ndarray) -> List[int]:
    n = int(adj.shape[0])
    out = [0 for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if adj[i, j] and not adj[j, i]:
                out[i] += 1
    return out


def _tarjan_scc(nodes: List[int], adj: np.ndarray) -> List[List[int]]:
    k = len(nodes)
    local_index = {node: idx for idx, node in enumerate(nodes)}
    local_adj: List[List[int]] = [[] for _ in range(k)]
    for u in nodes:
        ui = local_index[u]
        for v in nodes:
            if u != v and adj[u, v]:
                local_adj[ui].append(local_index[v])
    index = 0
    stack: List[int] = []
    onstack = [False] * k
    indices = [-1] * k
    lowlink = [0] * k
    sccs: List[List[int]] = []

    def strongconnect(v: int) -> None:
        nonlocal index
        indices[v] = index
        lowlink[v] = index
        index += 1
        stack.append(v)
        onstack[v] = True
        for w in local_adj[v]:
            if indices[w] == -1:
                strongconnect(w)
                lowlink[v] = min(lowlink[v], lowlink[w])
            elif onstack[w]:
                lowlink[v] = min(lowlink[v], indices[w])
        if lowlink[v] == indices[v]:
            comp: List[int] = []
            while True:
                w = stack.pop()
                onstack[w] = False
                comp.append(nodes[w])
                if w == v:
                    break
            sccs.append(comp)

    for v in range(k):
        if indices[v] == -1:
            strongconnect(v)
    return sccs


def _ordered_scc_blocks(indices: List[int], adj: np.ndarray) -> List[List[int]]:
    if len(indices) <= 1:
        return [list(indices)]
    nodes = sorted(indices)
    sccs = [sorted(comp) for comp in _tarjan_scc(nodes, adj)]
    reps = [comp[0] for comp in sccs]
    out_deg = [0] * len(sccs)
    for i in range(len(sccs)):
        for j in range(i + 1, len(sccs)):
            a = reps[i]
            b = reps[j]
            if adj[a, b] and not adj[b, a]:
                out_deg[i] += 1
            elif adj[b, a] and not adj[a, b]:
                out_deg[j] += 1
    order = sorted(range(len(sccs)), key=lambda idx: (-out_deg[idx], reps[idx]))
    return [sccs[i] for i in order]


def compute_sort_vector_with_lengths(*, scores: Sequence[float], adj: np.ndarray, models: Sequence[str], avg_word_counts: Sequence[float]) -> List[int]:
    n = len(models)
    win_counts = compute_strict_win_counts(adj)
    score_groups: Dict[float, List[int]] = {}
    for i, s in enumerate(scores):
        score_groups.setdefault(round(float(s), 12), []).append(i)
    final_order: List[int] = []
    for score_key in sorted(score_groups.keys(), reverse=True):
        tied = score_groups[score_key]
        blocks = _ordered_scc_blocks(tied, adj)
        for block in blocks:
            if len(block) == 1:
                final_order.append(block[0])
            else:
                block_sorted = sorted(block, key=lambda idx: (-win_counts[idx], float(avg_word_counts[idx]), str(models[idx]).lower()))
                final_order.extend(block_sorted)
    rank_vec = [0] * n
    for pos, idx in enumerate(final_order, 1):
        rank_vec[idx] = pos
    validate_rank_vector(rank_vec, n, "score_of_win_rank")
    return rank_vec


def _rank_vector_from_scores(values: Sequence[float]) -> Tuple[List[int], List[int]]:
    n = len(values)
    order = sorted(range(n), key=lambda idx: (-float(values[idx]), idx))
    rank = [0] * n
    for pos, idx in enumerate(order, 1):
        rank[idx] = pos
    validate_rank_vector(rank, n, "computed_rank")
    return rank, order


def _rank_vector_from_keys(keys: Sequence[Tuple[Any, ...]], *, reverse: bool = True) -> Tuple[List[int], List[int]]:
    """Rank by lexicographic keys, with deterministic index tie-breaking.

    `keys[i]` should contain numeric values where larger means better when
    `reverse=True`. Non-finite numeric entries are treated as very bad. The
    returned rank vector is a permutation with 1 = best.
    """
    def _clean(v: Any) -> Any:
        if isinstance(v, (int, float, np.floating)):
            x = float(v)
            if not math.isfinite(x):
                return -1e300 if reverse else 1e300
            return x
        return v

    n = len(keys)
    if reverse:
        order = sorted(range(n), key=lambda idx: tuple([-float(_clean(v)) if isinstance(_clean(v), (int, float)) else _clean(v) for v in keys[idx]] + [idx]))
    else:
        order = sorted(range(n), key=lambda idx: tuple([_clean(v) for v in keys[idx]] + [idx]))
    rank = [0] * n
    for pos, idx in enumerate(order, 1):
        rank[idx] = pos
    validate_rank_vector(rank, n, "computed_rank_multikey")
    return rank, order


def _named_order_table(order: Sequence[int], models: Sequence[str], values: Sequence[float], value_key: str) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for pos, idx in enumerate(order, 1):
        out.append({"rank": pos, "model_index": idx, "model": models[idx], value_key: float(values[idx])})
    return out


def _golden_order_table(models: Sequence[str], golden_sort: Sequence[int]) -> List[Dict[str, Any]]:
    order = rank_to_order(golden_sort)
    return [{"rank": pos, "model_index": idx, "model": models[idx]} for pos, idx in enumerate(order, 1)]

def _bt_build_log_starts(weighted: np.ndarray) -> List[np.ndarray]:
    n = weighted.shape[0]
    total_wins = weighted.sum(axis=1)
    total_losses = weighted.sum(axis=0)
    x0_zero = np.zeros(n - 1, dtype=np.float64)
    x0_logratio_full = np.log(total_wins + 1.0) - np.log(total_losses + 1.0)
    x0_logratio_full -= x0_logratio_full[-1]
    x0_logratio = x0_logratio_full[:-1].astype(np.float64)
    diff = total_wins - total_losses
    if np.max(np.abs(diff)) > 0.0:
        diff = diff / float(np.max(np.abs(diff)))
    diff -= diff[-1]
    x0_diff = diff[:-1].astype(np.float64)
    starts: List[np.ndarray] = []
    seen = set()
    for arr in (x0_zero, x0_logratio, x0_diff):
        key = tuple(round(float(v), 12) for v in arr.tolist())
        if key not in seen:
            seen.add(key)
            starts.append(arr.copy())
    return starts


def _bt_log_to_lambda(x: np.ndarray) -> np.ndarray:
    lam = np.ones(len(x) + 1, dtype=np.float64)
    lam[:-1] = np.exp(np.asarray(x, dtype=np.float64))
    lam /= lam[-1]
    return np.maximum(lam, 1e-300)


def bt_nll_grad_hess_reduced(x: np.ndarray, weighted: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
    n = weighted.shape[0]
    scores = np.zeros(n, dtype=np.float64)
    scores[:-1] = x
    nll = 0.0
    grad = np.zeros(n, dtype=np.float64)
    hess = np.zeros((n, n), dtype=np.float64)
    for i in range(n - 1):
        for j in range(i + 1, n):
            w_ij = float(weighted[i, j])
            w_ji = float(weighted[j, i])
            n_ij = w_ij + w_ji
            if n_ij == 0.0:
                continue
            delta = scores[i] - scores[j]
            p = expit(delta)
            nll += w_ij * np.logaddexp(0.0, -delta) + w_ji * np.logaddexp(0.0, delta)
            g_delta = n_ij * p - w_ij
            h = n_ij * p * (1.0 - p)
            grad[i] += g_delta
            grad[j] -= g_delta
            hess[i, i] += h
            hess[j, j] += h
            hess[i, j] -= h
            hess[j, i] -= h
    return float(nll), grad[:-1].copy(), hess[:-1, :-1].copy()


def bt_positive_loglik(lam: np.ndarray, weighted: np.ndarray) -> float:
    n = weighted.shape[0]
    ll = 0.0
    for i in range(n - 1):
        for j in range(i + 1, n):
            w_ij = float(weighted[i, j])
            w_ji = float(weighted[j, i])
            n_ij = w_ij + w_ji
            if n_ij == 0.0:
                continue
            den = float(lam[i] + lam[j])
            ll += w_ij * math.log(float(lam[i])) + w_ji * math.log(float(lam[j])) - n_ij * math.log(den)
    return float(ll)


def run_bt_newton(weighted: np.ndarray, x0: np.ndarray, *, maxiter: int, gtol: float) -> Dict[str, Any]:
    x = np.asarray(x0, dtype=np.float64).copy()
    nit = 0
    success = False
    message = "maxiter"
    for it in range(1, int(maxiter) + 1):
        nll, grad, hess = bt_nll_grad_hess_reduced(x, weighted)
        grad_inf = float(np.max(np.abs(grad))) if grad.size else 0.0
        if grad_inf <= float(gtol):
            nit = it - 1
            success = True
            message = "gtol"
            break
        reg = 1e-8
        ident = np.eye(len(x))
        solved = False
        step = None
        for _ in range(12):
            try:
                step = np.linalg.solve(hess + reg * ident, grad)
                solved = True
                break
            except np.linalg.LinAlgError:
                reg *= 10.0
        if not solved or step is None:
            nit = it
            success = False
            message = "linear_solve_failed"
            break
        alpha = 1.0
        accepted = False
        descent = float(np.dot(grad, step))
        while alpha > 1e-12:
            candidate = x - alpha * step
            cand_nll, _, _ = bt_nll_grad_hess_reduced(candidate, weighted)
            if math.isfinite(cand_nll) and cand_nll <= nll - 1e-4 * alpha * descent:
                x = candidate
                accepted = True
                nit = it
                break
            alpha *= 0.5
        if not accepted:
            candidate = x - 1e-3 * grad
            cand_nll, _, _ = bt_nll_grad_hess_reduced(candidate, weighted)
            if math.isfinite(cand_nll) and cand_nll < nll:
                x = candidate
                nit = it
            else:
                nit = it
                success = False
                message = "line_search_failed"
                break
    else:
        nit = int(maxiter)
    final_nll, final_grad, _ = bt_nll_grad_hess_reduced(x, weighted)
    lam = _bt_log_to_lambda(x)
    scores = np.log(lam)
    scores = scores - float(np.mean(scores))
    return {
        "optimizer": "newton",
        "success": bool(success),
        "nit": int(nit),
        "status": "ok" if success else "failed",
        "message": message,
        "negative_log_likelihood": float(final_nll),
        "gradient_inf_norm": float(np.max(np.abs(final_grad))) if final_grad.size else 0.0,
        "scores": [float(v) for v in scores.tolist()],
        "lambda_vector": [float(v) for v in lam.tolist()],
        "scores_last_fixed_zero_raw": [float(v) for v in np.append(x, 0.0).tolist()],
        "hit_maxiter": (not success) and int(nit) >= int(maxiter),
    }


def run_bt_quasi_newton(weighted: np.ndarray, x0: np.ndarray, *, method: str, maxiter: int, gtol: float) -> Dict[str, Any]:
    method_name = "BFGS" if method == "bfgs" else "L-BFGS-B"
    res = minimize(
        fun=lambda x: bt_nll_grad_hess_reduced(np.asarray(x, dtype=np.float64), weighted)[0],
        x0=np.asarray(x0, dtype=np.float64),
        jac=lambda x: bt_nll_grad_hess_reduced(np.asarray(x, dtype=np.float64), weighted)[1],
        method=method_name,
        options={"maxiter": int(maxiter), "gtol": float(gtol)},
    )
    x = np.asarray(res.x, dtype=np.float64)
    lam = _bt_log_to_lambda(x)
    scores = np.log(lam)
    scores = scores - float(np.mean(scores))
    final_nll, final_grad, _ = bt_nll_grad_hess_reduced(x, weighted)
    return {
        "optimizer": method,
        "success": bool(res.success),
        "nit": int(getattr(res, "nit", 0)),
        "status": str(res.status),
        "message": str(res.message),
        "negative_log_likelihood": float(final_nll),
        "gradient_inf_norm": float(np.max(np.abs(final_grad))) if final_grad.size else 0.0,
        "scores": [float(v) for v in scores.tolist()],
        "lambda_vector": [float(v) for v in lam.tolist()],
        "scores_last_fixed_zero_raw": [float(v) for v in np.append(x, 0.0).tolist()],
        "hit_maxiter": int(getattr(res, "nit", 0)) >= int(maxiter) and not bool(res.success),
    }


def _bt_fp_or_mm_update(weighted: np.ndarray, lam0: np.ndarray, *, maxiter: int, tol: float, monotone: bool) -> Dict[str, Any]:
    lam = np.asarray(lam0, dtype=np.float64).copy()
    lam = np.maximum(lam, 1e-12)
    lam /= lam[-1]
    wins = weighted.sum(axis=1)
    n_ij = weighted + weighted.T
    ll = bt_positive_loglik(lam, weighted)
    nit = 0
    success = False
    message = "maxiter"
    for it in range(1, int(maxiter) + 1):
        proposal = np.empty_like(lam)
        for i in range(len(lam)):
            denom = 0.0
            for j in range(len(lam)):
                if i == j:
                    continue
                if float(n_ij[i, j]) == 0.0:
                    continue
                denom += float(n_ij[i, j]) / float(lam[i] + lam[j])
            proposal[i] = max(1e-300, float(wins[i]) / max(1e-300, denom))
        proposal /= proposal[-1]
        if monotone:
            base = np.log(lam)
            prop = np.log(proposal)
            alpha = 1.0
            accepted = False
            while alpha > 1e-12:
                cand = np.exp((1.0 - alpha) * base + alpha * prop)
                cand /= cand[-1]
                cand_ll = bt_positive_loglik(cand, weighted)
                if math.isfinite(cand_ll) and cand_ll >= ll - 1e-12:
                    proposal = cand
                    ll = cand_ll
                    accepted = True
                    break
                alpha *= 0.5
            if not accepted:
                nit = it
                success = False
                message = "monotone_line_search_failed"
                break
        else:
            ll = bt_positive_loglik(proposal, weighted)
        diff = float(np.max(np.abs(np.log(proposal) - np.log(lam))))
        lam = proposal
        nit = it
        if diff <= float(tol):
            success = True
            message = "tol"
            break
    scores = np.log(lam)
    scores = scores - float(np.mean(scores))
    x = scores[:-1] - scores[-1]
    final_nll, final_grad, _ = bt_nll_grad_hess_reduced(np.asarray(x, dtype=np.float64), weighted)
    return {
        "success": bool(success),
        "nit": int(nit),
        "message": message,
        "negative_log_likelihood": float(final_nll),
        "gradient_inf_norm": float(np.max(np.abs(final_grad))) if final_grad.size else 0.0,
        "scores": [float(v) for v in scores.tolist()],
        "lambda_vector": [float(v) for v in lam.tolist()],
        "scores_last_fixed_zero_raw": [float(v) for v in np.append(x, 0.0).tolist()],
        "hit_maxiter": int(nit) >= int(maxiter) and not bool(success),
    }


def _bt_log_starts_to_lambda_starts(log_starts: Sequence[np.ndarray]) -> List[np.ndarray]:
    out: List[np.ndarray] = []
    seen = set()
    for x in log_starts:
        lam = _bt_log_to_lambda(np.asarray(x, dtype=np.float64))
        key = tuple(round(float(v), 12) for v in lam.tolist())
        if key not in seen:
            seen.add(key)
            out.append(lam)
    return out


def fit_bt_ranker(weighted: np.ndarray, models: Sequence[str], *, golden_sort: Sequence[int], optimizer_names: Sequence[str], maxiter: int, gtol: float) -> Dict[str, Any]:
    n = weighted.shape[0]
    if n != len(models):
        raise ValueError("weighted/models size mismatch")
    log_starts = _bt_build_log_starts(weighted)
    lambda_starts = _bt_log_starts_to_lambda_starts(log_starts)
    optimizer_reports: Dict[str, Dict[str, Any]] = {}
    for optimizer in optimizer_names:
        best: Optional[Dict[str, Any]] = None
        if optimizer in ("newton", "bfgs", "lbfgsb"):
            for x0 in log_starts:
                report = run_bt_newton(weighted, x0, maxiter=maxiter, gtol=gtol) if optimizer == "newton" else run_bt_quasi_newton(weighted, x0, method=optimizer, maxiter=maxiter, gtol=gtol)
                report["start_type"] = "log"
                if best is None or (0 if report["success"] else 1, float(report["negative_log_likelihood"])) < (0 if best["success"] else 1, float(best["negative_log_likelihood"])):
                    best = report
        elif optimizer in ("fixed_point", "mm"):
            monotone = optimizer == "mm"
            for lam0 in lambda_starts:
                report = _bt_fp_or_mm_update(weighted, lam0, maxiter=maxiter, tol=gtol, monotone=monotone)
                report["optimizer"] = optimizer
                report["start_type"] = "lambda"
                if best is None or (0 if report["success"] else 1, float(report["negative_log_likelihood"])) < (0 if best["success"] else 1, float(best["negative_log_likelihood"])):
                    best = report
        else:
            raise ValueError(f"Unsupported BT optimizer={optimizer}")
        assert best is not None
        optimizer_reports[optimizer] = best
    converged = {k: v for k, v in optimizer_reports.items() if bool(v["success"])}
    if converged:
        selected_optimizer, selected_report = min(converged.items(), key=lambda kv: (float(kv[1]["negative_log_likelihood"]), kv[0]))
    else:
        selected_optimizer, selected_report = min(optimizer_reports.items(), key=lambda kv: (float(kv[1]["negative_log_likelihood"]), kv[0]))
    scores = list(selected_report["scores"])
    rank_vec, order = _rank_vector_from_scores(scores)
    return {
        "ranker": "method_1",
        "ranker_name": "Bradley-Terry half-tie",
        "selected_optimizer": selected_optimizer,
        "probability_model": "bt",
        "optimizer_reports": optimizer_reports,
        "negative_log_likelihood": float(selected_report["negative_log_likelihood"]),
        "log_likelihood": float(-selected_report["negative_log_likelihood"]),
        "score_vector": scores,
        "sort_vector": rank_vec,
        "sorted_models": _named_order_table(order, models, scores, "score"),
        "golden_sort": list(golden_sort),
        "golden_sorted_models": _golden_order_table(models, golden_sort),
        "distances_to_golden": compute_requested_distances(golden_sort, rank_vec),
    }



def _safe_pair_total_matrix(wins: np.ndarray, draws: np.ndarray) -> np.ndarray:
    return np.asarray(wins + wins.T + draws, dtype=np.float64)


def fit_copeland_scorewin_ranker(wins: np.ndarray, draws: np.ndarray, models: Sequence[str], *, golden_sort: Sequence[int]) -> Dict[str, Any]:
    """Copeland/ScoreWin ranker for aggregated pairwise outcomes.

    For each unordered pair, the Copeland component compares half-tie adjusted
    wins W_ij + 0.5 T_ij against W_ji + 0.5 T_ij, assigning +1 for a pairwise
    majority win, -1 for a pairwise majority loss, and 0 for an exact tie.
    ScoreWin is the average half-tie win mass across all observed matchups and
    is used as a secondary, cardinal tie-breaker.
    """
    n = wins.shape[0]
    if n != len(models):
        raise ValueError("wins/models size mismatch")
    weighted = np.asarray(wins + 0.5 * draws, dtype=np.float64)
    totals = np.asarray(wins + wins.T + draws, dtype=np.float64)
    copeland_net = np.zeros(n, dtype=np.float64)
    copeland_wins = np.zeros(n, dtype=np.float64)
    copeland_losses = np.zeros(n, dtype=np.float64)
    copeland_ties = np.zeros(n, dtype=np.float64)
    scorewin_num = weighted.sum(axis=1)
    scorewin_den = np.zeros(n, dtype=np.float64)
    for i in range(n - 1):
        for j in range(i + 1, n):
            nij = float(totals[i, j])
            if nij <= 0.0:
                continue
            scorewin_den[i] += nij
            scorewin_den[j] += nij
            wi = float(weighted[i, j])
            wj = float(weighted[j, i])
            if wi > wj:
                copeland_net[i] += 1.0
                copeland_net[j] -= 1.0
                copeland_wins[i] += 1.0
                copeland_losses[j] += 1.0
            elif wj > wi:
                copeland_net[j] += 1.0
                copeland_net[i] -= 1.0
                copeland_wins[j] += 1.0
                copeland_losses[i] += 1.0
            else:
                copeland_ties[i] += 1.0
                copeland_ties[j] += 1.0
    denom = np.maximum(1.0, np.asarray([np.count_nonzero(totals[i, :]) for i in range(n)], dtype=np.float64))
    copeland_norm = copeland_net / denom
    scorewin_rate = np.divide(scorewin_num, np.maximum(1.0, scorewin_den), out=np.zeros_like(scorewin_num), where=scorewin_den > 0)
    keys = [(float(copeland_norm[i]), float(scorewin_rate[i])) for i in range(n)]
    rank_vec, order = _rank_vector_from_keys(keys)
    return {
        "ranker": "method_3",
        "ranker_name": "Copeland/ScoreWin",
        "selected_optimizer": "closed_form",
        "probability_model": "none",
        "copeland_net": [float(v) for v in copeland_net.tolist()],
        "copeland_normalized": [float(v) for v in copeland_norm.tolist()],
        "copeland_pairwise_wins": [float(v) for v in copeland_wins.tolist()],
        "copeland_pairwise_losses": [float(v) for v in copeland_losses.tolist()],
        "copeland_pairwise_ties": [float(v) for v in copeland_ties.tolist()],
        "scorewin_rate": [float(v) for v in scorewin_rate.tolist()],
        "score_vector": [float(v) for v in copeland_norm.tolist()],
        "sort_vector": rank_vec,
        "sorted_models": [
            {"rank": pos, "model_index": idx, "model": models[idx], "copeland_normalized": float(copeland_norm[idx]), "scorewin_rate": float(scorewin_rate[idx])}
            for pos, idx in enumerate(order, 1)
        ],
        "golden_sort": list(golden_sort),
        "golden_sorted_models": _golden_order_table(models, golden_sort),
        "distances_to_golden": compute_requested_distances(golden_sort, rank_vec),
    }


def fit_rank_centrality_ranker(wins: np.ndarray, draws: np.ndarray, models: Sequence[str], *, golden_sort: Sequence[int], max_iter: int = 10000, tol: float = 1e-12, teleport: float = 0.0) -> Dict[str, Any]:
    """Rank Centrality via the stationary distribution of a comparison Markov chain.

    The chain moves from item i to item j with probability proportional to the
    empirical probability that j beats i. Higher stationary mass means stronger
    item. Draws are split as half wins.
    """
    n = wins.shape[0]
    if n != len(models):
        raise ValueError("wins/models size mismatch")
    weighted = np.asarray(wins + 0.5 * draws, dtype=np.float64)
    totals = np.asarray(wins + wins.T + draws, dtype=np.float64)
    observed = totals > 0
    degrees = np.maximum(1, observed.sum(axis=1))
    dmax = float(max(1, int(np.max(degrees))))
    p_win = np.divide(weighted, totals, out=np.full_like(weighted, 0.5, dtype=np.float64), where=totals > 0)
    P = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        off_sum = 0.0
        for j in range(n):
            if i == j or not observed[i, j]:
                continue
            # From i to j when j is estimated to beat i.
            val = float(p_win[j, i]) / dmax
            P[i, j] = val
            off_sum += val
        P[i, i] = max(0.0, 1.0 - off_sum)
    if float(teleport) > 0.0:
        alpha = min(1.0, max(0.0, float(teleport)))
        P = (1.0 - alpha) * P + alpha * np.ones((n, n), dtype=np.float64) / float(n)
    # Numerical row-stochastic normalization.
    row_sums = P.sum(axis=1)
    for i in range(n):
        if row_sums[i] <= 0.0:
            P[i, :] = 1.0 / float(n)
        else:
            P[i, :] /= row_sums[i]
    pi = np.ones(n, dtype=np.float64) / float(n)
    converged = False
    nit = 0
    for nit in range(1, int(max_iter) + 1):
        new_pi = pi @ P
        diff = float(np.linalg.norm(new_pi - pi, ord=1))
        pi = new_pi
        if diff <= float(tol):
            converged = True
            break
    pi = np.maximum(pi, 0.0)
    if float(pi.sum()) <= 0.0:
        pi = np.ones(n, dtype=np.float64) / float(n)
    else:
        pi = pi / float(pi.sum())
    rank_vec, order = _rank_vector_from_scores(pi)
    return {
        "ranker": "method_4",
        "ranker_name": "Rank Centrality",
        "selected_optimizer": "power_iteration",
        "probability_model": "markov_chain",
        "stationary_distribution": [float(v) for v in pi.tolist()],
        "score_vector": [float(v) for v in pi.tolist()],
        "transition_matrix_row_stochastic": [[float(x) for x in row] for row in P.tolist()],
        "power_iteration_converged": bool(converged),
        "power_iteration_steps": int(nit),
        "rank_centrality_dmax": float(dmax),
        "sort_vector": rank_vec,
        "sorted_models": _named_order_table(order, models, pi, "stationary_mass"),
        "golden_sort": list(golden_sort),
        "golden_sorted_models": _golden_order_table(models, golden_sort),
        "distances_to_golden": compute_requested_distances(golden_sort, rank_vec),
    }


def hodge_least_squares_flow(wins: np.ndarray, draws: np.ndarray, *, ridge: float = 1e-10) -> Dict[str, Any]:
    """Project empirical pairwise preference flow onto a global score potential.

    Returns a HodgeRank-style least-squares potential and residual diagnostics.
    The empirical skew flow is Y_ij=(W_ij-W_ji)/(W_ij+W_ji+T_ij), with pair weight
    equal to the total number of comparisons N_ij.
    """
    n = wins.shape[0]
    totals = np.asarray(wins + wins.T + draws, dtype=np.float64)
    Y = np.zeros((n, n), dtype=np.float64)
    weights = np.zeros((n, n), dtype=np.float64)
    for i in range(n - 1):
        for j in range(i + 1, n):
            nij = float(totals[i, j])
            if nij <= 0.0:
                continue
            y = float(wins[i, j] - wins[j, i]) / nij
            Y[i, j] = y
            Y[j, i] = -y
            weights[i, j] = weights[j, i] = nij
    L = np.zeros((n, n), dtype=np.float64)
    b = np.zeros(n, dtype=np.float64)
    for i in range(n - 1):
        for j in range(i + 1, n):
            w = float(weights[i, j])
            if w <= 0.0:
                continue
            y = float(Y[i, j])
            L[i, i] += w
            L[j, j] += w
            L[i, j] -= w
            L[j, i] -= w
            b[i] += w * y
            b[j] -= w * y
    # Mean-zero solution of L theta = b. Ridge only anchors the nullspace.
    A = L + float(ridge) * np.eye(n)
    try:
        theta = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        theta = np.linalg.pinv(L) @ b
    theta = theta - float(np.mean(theta))
    grad_flow = theta[:, None] - theta[None, :]
    residual = Y - grad_flow
    mask = weights > 0
    total_energy = float(np.sum(weights[mask] * (Y[mask] ** 2)))
    residual_energy = float(np.sum(weights[mask] * (residual[mask] ** 2)))
    gradient_energy = float(np.sum(weights[mask] * (grad_flow[mask] ** 2)))
    # Directed edge pairs appear twice in the matrix representation; the ratios are unaffected.
    curl_values: List[float] = []
    max_abs_curl = 0.0
    max_curl_triplet: Optional[Tuple[int, int, int]] = None
    for i in range(n - 2):
        for j in range(i + 1, n - 1):
            for k in range(j + 1, n):
                if weights[i, j] <= 0.0 or weights[j, k] <= 0.0 or weights[k, i] <= 0.0:
                    continue
                curl = float(Y[i, j] + Y[j, k] + Y[k, i])
                curl_values.append(curl)
                if abs(curl) > max_abs_curl:
                    max_abs_curl = abs(curl)
                    max_curl_triplet = (i, j, k)
    curl_arr = np.asarray(curl_values, dtype=np.float64)
    return {
        "theta": theta,
        "Y": Y,
        "weights": weights,
        "gradient_flow": grad_flow,
        "residual_flow": residual,
        "total_energy": total_energy,
        "gradient_energy": gradient_energy,
        "residual_energy": residual_energy,
        "residual_energy_ratio": float(residual_energy / total_energy) if total_energy > 0.0 else math.nan,
        "mean_abs_triangle_curl": float(np.mean(np.abs(curl_arr))) if curl_arr.size else math.nan,
        "max_abs_triangle_curl": float(max_abs_curl) if curl_arr.size else math.nan,
        "max_abs_triangle_curl_triplet": max_curl_triplet,
        "triangle_curl_count": int(curl_arr.size),
    }


def fit_hodgerank_ranker(wins: np.ndarray, draws: np.ndarray, models: Sequence[str], *, golden_sort: Sequence[int]) -> Dict[str, Any]:
    n = wins.shape[0]
    if n != len(models):
        raise ValueError("wins/models size mismatch")
    pack = hodge_least_squares_flow(wins, draws)
    theta = np.asarray(pack["theta"], dtype=np.float64)
    rank_vec, order = _rank_vector_from_scores(theta)
    return {
        "ranker": "method_5",
        "ranker_name": "HodgeRank",
        "selected_optimizer": "least_squares",
        "probability_model": "least_squares_flow",
        "score_vector": [float(v) for v in theta.tolist()],
        "hodge_residual_energy": float(pack["residual_energy"]),
        "hodge_total_energy": float(pack["total_energy"]),
        "hodge_residual_energy_ratio": float(pack["residual_energy_ratio"]),
        "hodge_mean_abs_triangle_curl": float(pack["mean_abs_triangle_curl"]),
        "hodge_max_abs_triangle_curl": float(pack["max_abs_triangle_curl"]),
        "sort_vector": rank_vec,
        "sorted_models": _named_order_table(order, models, theta, "hodge_score"),
        "golden_sort": list(golden_sort),
        "golden_sorted_models": _golden_order_table(models, golden_sort),
        "distances_to_golden": compute_requested_distances(golden_sort, rank_vec),
    }


def fit_ranker_by_key(ranker_key: str, wins: np.ndarray, draws: np.ndarray, weighted: np.ndarray, models: Sequence[str], *, golden_sort: Sequence[int], optimizer_name: str = "bfgs", maxiter: int = 2000, gtol: float = 1e-8, nu_floor: float = 1e-12) -> Dict[str, Any]:
    if ranker_key == "method_1":
        return fit_bt_ranker(weighted, models, golden_sort=golden_sort, optimizer_names=[optimizer_name], maxiter=maxiter, gtol=gtol)
    if ranker_key == "method_2":
        return fit_davidson_ranker(wins, draws, models, golden_sort=golden_sort, optimizer_names=[optimizer_name], maxiter=maxiter, gtol=gtol, nu_floor=nu_floor)
    if ranker_key == "method_3":
        return fit_copeland_scorewin_ranker(wins, draws, models, golden_sort=golden_sort)
    if ranker_key == "method_4":
        return fit_rank_centrality_ranker(wins, draws, models, golden_sort=golden_sort, max_iter=maxiter, tol=max(gtol, 1e-12))
    if ranker_key == "method_5":
        return fit_hodgerank_ranker(wins, draws, models, golden_sort=golden_sort)
    raise ValueError(f"Unsupported ranker_key={ranker_key}")


def davidson_nll_grad(x: np.ndarray, wins: np.ndarray, draws: np.ndarray) -> Tuple[float, np.ndarray]:
    n = wins.shape[0]
    theta = np.zeros(n, dtype=np.float64)
    theta[:-1] = x[:-1]
    eta = float(x[-1])
    nll = 0.0
    grad_theta = np.zeros(n, dtype=np.float64)
    grad_eta = 0.0
    for i in range(n - 1):
        for j in range(i + 1, n):
            w_ij = float(wins[i, j]); d_ij = float(draws[i, j]); w_ji = float(wins[j, i])
            total = w_ij + d_ij + w_ji
            if total == 0.0:
                continue
            a = float(theta[i]); b = float(theta[j]); c = eta + 0.5 * (a + b)
            m = max(a, b, c)
            ea = math.exp(a - m); eb = math.exp(b - m); ec = math.exp(c - m)
            den = ea + eb + ec
            p_i = ea / den; p_j = eb / den; p_d = ec / den
            log_z = m + math.log(den)
            nll += -(w_ij * a + d_ij * c + w_ji * b - total * log_z)
            grad_theta[i] += total * (p_i + 0.5 * p_d) - (w_ij + 0.5 * d_ij)
            grad_theta[j] += total * (p_j + 0.5 * p_d) - (w_ji + 0.5 * d_ij)
            grad_eta += total * p_d - d_ij
    grad = np.concatenate([grad_theta[:-1], np.asarray([grad_eta], dtype=np.float64)])
    return float(nll), grad


def _davidson_build_log_starts(wins: np.ndarray, draws: np.ndarray, *, nu_floor: float) -> List[np.ndarray]:
    n = wins.shape[0]
    weighted_strength = wins.sum(axis=1).astype(np.float64) + 0.5 * draws.sum(axis=1).astype(np.float64) + 1.0
    theta0_full = np.log(weighted_strength)
    theta0_full -= theta0_full[-1]
    theta0 = theta0_full[:-1].astype(np.float64)
    zero_theta = np.zeros(n - 1, dtype=np.float64)
    total_draws = float(np.triu(draws, 1).sum())
    total_non_draw = float(np.triu(wins + wins.T, 1).sum())
    empirical_nu = 1.0
    if total_non_draw > 0:
        empirical_nu = max(nu_floor, min(10.0, total_draws / total_non_draw))
    eta_starts = [math.log(max(nu_floor, 1e-3)), math.log(max(nu_floor, 0.1)), math.log(max(nu_floor, 1.0)), math.log(max(nu_floor, empirical_nu))]
    starts: List[np.ndarray] = []
    seen = set()
    for theta in (zero_theta, theta0):
        for eta in eta_starts:
            arr = np.concatenate([theta, np.asarray([eta], dtype=np.float64)])
            key = tuple(round(float(v), 12) for v in arr.tolist())
            if key not in seen:
                seen.add(key)
                starts.append(arr)
    return starts


def _davidson_log_to_positive(x: np.ndarray) -> Tuple[np.ndarray, float]:
    theta = np.zeros(len(x), dtype=np.float64)
    theta[:-1] = x[:-1]
    lam = np.exp(theta)
    gmean = math.exp(float(np.mean(np.log(np.maximum(lam, 1e-300)))))
    lam = lam / gmean
    nu = float(math.exp(float(x[-1])))
    return lam, nu


def davidson_loglik_positive(lam: np.ndarray, nu: float, wins: np.ndarray, draws: np.ndarray) -> float:
    n = wins.shape[0]
    ll = 0.0
    for i in range(n - 1):
        for j in range(i + 1, n):
            w_ij = float(wins[i, j]); d_ij = float(draws[i, j]); w_ji = float(wins[j, i]); total = w_ij + d_ij + w_ji
            if total == 0.0:
                continue
            den = float(lam[i] + lam[j] + nu * math.sqrt(lam[i] * lam[j]))
            ll += (
                w_ij * math.log(float(lam[i]))
                + w_ji * math.log(float(lam[j]))
                + d_ij * (math.log(float(nu)) + 0.5 * math.log(float(lam[i])) + 0.5 * math.log(float(lam[j])))
                - total * math.log(den)
            )
    return float(ll)


def _davidson_numeric_hessian(x: np.ndarray, wins: np.ndarray, draws: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    p = len(x)
    hess = np.zeros((p, p), dtype=np.float64)
    for i in range(p):
        step = eps * max(1.0, abs(float(x[i])))
        xp = x.copy(); xm = x.copy(); xp[i] += step; xm[i] -= step
        _, gp = davidson_nll_grad(xp, wins, draws)
        _, gm = davidson_nll_grad(xm, wins, draws)
        hess[:, i] = (gp - gm) / (2.0 * step)
    return 0.5 * (hess + hess.T)


def run_davidson_newton(wins: np.ndarray, draws: np.ndarray, x0: np.ndarray, *, maxiter: int, gtol: float, nu_floor: float) -> Dict[str, Any]:
    x = np.asarray(x0, dtype=np.float64).copy()
    x[-1] = max(float(x[-1]), math.log(float(nu_floor)))
    nit = 0
    success = False
    message = "maxiter"
    for it in range(1, int(maxiter) + 1):
        nll, grad = davidson_nll_grad(x, wins, draws)
        grad_inf = float(np.max(np.abs(grad))) if grad.size else 0.0
        if grad_inf <= float(gtol):
            nit = it - 1
            success = True
            message = "gtol"
            break
        hess = _davidson_numeric_hessian(x, wins, draws, eps=1e-5)
        ident = np.eye(len(x))
        reg = 1e-6
        solved = False
        step = None
        for _ in range(12):
            try:
                step = np.linalg.solve(hess + reg * ident, grad)
                solved = True
                break
            except np.linalg.LinAlgError:
                reg *= 10.0
        if not solved or step is None:
            nit = it
            message = "linear_solve_failed"
            break
        descent = float(np.dot(grad, step))
        alpha = 1.0
        accepted = False
        while alpha > 1e-12:
            cand = x - alpha * step
            cand[-1] = max(float(cand[-1]), math.log(float(nu_floor)))
            cand_nll, _ = davidson_nll_grad(cand, wins, draws)
            if math.isfinite(cand_nll) and cand_nll <= nll - 1e-4 * alpha * descent:
                x = cand
                nit = it
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            cand = x - 1e-3 * grad
            cand[-1] = max(float(cand[-1]), math.log(float(nu_floor)))
            cand_nll, _ = davidson_nll_grad(cand, wins, draws)
            if math.isfinite(cand_nll) and cand_nll < nll:
                x = cand
                nit = it
            else:
                nit = it
                message = "line_search_failed"
                break
    else:
        nit = int(maxiter)
    final_nll, final_grad = davidson_nll_grad(x, wins, draws)
    lam, nu = _davidson_log_to_positive(x)
    log_lambda = np.log(lam)
    raw_theta = np.zeros(len(lam), dtype=np.float64)
    raw_theta[:-1] = x[:-1]
    return {
        "optimizer": "newton",
        "success": bool(success),
        "nit": int(nit),
        "status": "ok" if success else "failed",
        "message": message,
        "negative_log_likelihood": float(final_nll),
        "gradient_inf_norm": float(np.max(np.abs(final_grad))) if final_grad.size else 0.0,
        "lambda_vector": [float(v) for v in lam.tolist()],
        "log_lambda_vector": [float(v) for v in log_lambda.tolist()],
        "nu": float(nu),
        "raw_theta_last_fixed_zero": [float(v) for v in raw_theta.tolist()],
        "raw_log_nu": float(x[-1]),
        "hit_maxiter": int(nit) >= int(maxiter) and not bool(success),
    }


def run_davidson_quasi_newton(wins: np.ndarray, draws: np.ndarray, x0: np.ndarray, *, optimizer: str, maxiter: int, gtol: float, nu_floor: float) -> Dict[str, Any]:
    method_name = "BFGS" if optimizer == "bfgs" else "L-BFGS-B"
    kwargs = {}
    if optimizer == "lbfgsb":
        kwargs["bounds"] = [(None, None)] * (len(x0) - 1) + [(math.log(float(nu_floor)), None)]
    res = minimize(
        fun=lambda x: davidson_nll_grad(np.asarray(x, dtype=np.float64), wins, draws)[0],
        x0=np.asarray(x0, dtype=np.float64),
        jac=lambda x: davidson_nll_grad(np.asarray(x, dtype=np.float64), wins, draws)[1],
        method=method_name,
        options={"maxiter": int(maxiter), "gtol": float(gtol)},
        **kwargs,
    )
    x = np.asarray(res.x, dtype=np.float64)
    if optimizer == "lbfgsb":
        x[-1] = max(float(x[-1]), math.log(float(nu_floor)))
    lam, nu = _davidson_log_to_positive(x)
    log_lambda = np.log(lam)
    final_nll, final_grad = davidson_nll_grad(x, wins, draws)
    raw_theta = np.zeros(len(lam), dtype=np.float64)
    raw_theta[:-1] = x[:-1]
    return {
        "optimizer": optimizer,
        "success": bool(res.success),
        "nit": int(getattr(res, "nit", 0)),
        "status": str(res.status),
        "message": str(res.message),
        "negative_log_likelihood": float(final_nll),
        "gradient_inf_norm": float(np.max(np.abs(final_grad))) if final_grad.size else 0.0,
        "lambda_vector": [float(v) for v in lam.tolist()],
        "log_lambda_vector": [float(v) for v in log_lambda.tolist()],
        "nu": float(nu),
        "raw_theta_last_fixed_zero": [float(v) for v in raw_theta.tolist()],
        "raw_log_nu": float(x[-1]),
        "hit_maxiter": int(getattr(res, "nit", 0)) >= int(maxiter) and not bool(res.success),
    }


def _davidson_fp_step(lam: np.ndarray, nu: float, wins: np.ndarray, draws: np.ndarray, *, nu_floor: float) -> Tuple[np.ndarray, float]:
    n = wins.shape[0]
    a = wins.sum(axis=1).astype(np.float64) + 0.5 * draws.sum(axis=1).astype(np.float64)
    total_ties = float(np.triu(draws, 1).sum())
    lam = np.maximum(lam, 1e-300)
    nu = max(float(nu_floor), float(nu))
    new_lam = np.empty_like(lam)
    denom_nu = 0.0
    for i in range(n):
        denom_i = 0.0
        for j in range(n):
            if i == j:
                continue
            total_ij = float(wins[i, j] + wins[j, i] + draws[i, j])
            if total_ij == 0.0:
                continue
            den = float(lam[i] + lam[j] + nu * math.sqrt(lam[i] * lam[j]))
            denom_i += total_ij * (1.0 + 0.5 * nu * math.sqrt(lam[j] / lam[i])) / den
            if j > i:
                denom_nu += total_ij * math.sqrt(lam[i] * lam[j]) / den
        new_lam[i] = max(1e-300, float(a[i]) / max(1e-300, denom_i))
    gmean = math.exp(float(np.mean(np.log(np.maximum(new_lam, 1e-300)))))
    new_lam = new_lam / gmean
    new_nu = max(float(nu_floor), total_ties / max(1e-300, denom_nu))
    return new_lam, float(new_nu)


def _davidson_fp_or_mm_update(wins: np.ndarray, draws: np.ndarray, lam0: np.ndarray, nu0: float, *, maxiter: int, tol: float, monotone: bool, nu_floor: float) -> Dict[str, Any]:
    lam = np.asarray(lam0, dtype=np.float64).copy()
    lam = np.maximum(lam, 1e-12)
    gmean = math.exp(float(np.mean(np.log(lam))))
    lam = lam / gmean
    nu = max(float(nu_floor), float(nu0))
    ll = davidson_loglik_positive(lam, nu, wins, draws)
    nit = 0
    success = False
    message = "maxiter"
    for it in range(1, int(maxiter) + 1):
        prop_lam, prop_nu = _davidson_fp_step(lam, nu, wins, draws, nu_floor=nu_floor)
        if monotone:
            base = np.log(np.concatenate([lam, np.asarray([nu])]))
            prop = np.log(np.concatenate([prop_lam, np.asarray([prop_nu])]))
            alpha = 1.0
            accepted = False
            while alpha > 1e-12:
                cand = np.exp((1.0 - alpha) * base + alpha * prop)
                cand_lam = cand[:-1]
                cand_nu = max(float(nu_floor), float(cand[-1]))
                gmean = math.exp(float(np.mean(np.log(np.maximum(cand_lam, 1e-300)))))
                cand_lam = cand_lam / gmean
                cand_ll = davidson_loglik_positive(cand_lam, cand_nu, wins, draws)
                if math.isfinite(cand_ll) and cand_ll >= ll - 1e-12:
                    prop_lam, prop_nu, ll = cand_lam, cand_nu, cand_ll
                    accepted = True
                    break
                alpha *= 0.5
            if not accepted:
                nit = it
                message = "monotone_line_search_failed"
                break
        else:
            ll = davidson_loglik_positive(prop_lam, prop_nu, wins, draws)
        diff = max(
            float(np.max(np.abs(np.log(np.maximum(prop_lam, 1e-300)) - np.log(np.maximum(lam, 1e-300))))),
            abs(math.log(float(prop_nu)) - math.log(float(nu))),
        )
        lam, nu = prop_lam, prop_nu
        nit = it
        if diff <= float(tol):
            success = True
            message = "tol"
            break
    x = np.concatenate([np.log(lam[:-1]) - math.log(float(lam[-1])), np.asarray([math.log(float(nu))])])
    final_nll, final_grad = davidson_nll_grad(np.asarray(x, dtype=np.float64), wins, draws)
    return {
        "success": bool(success),
        "nit": int(nit),
        "message": message,
        "negative_log_likelihood": float(final_nll),
        "gradient_inf_norm": float(np.max(np.abs(final_grad))) if final_grad.size else 0.0,
        "lambda_vector": [float(v) for v in lam.tolist()],
        "log_lambda_vector": [float(v) for v in np.log(lam).tolist()],
        "nu": float(nu),
        "raw_theta_last_fixed_zero": [float(v) for v in np.append(x[:-1], 0.0).tolist()],
        "raw_log_nu": float(x[-1]),
        "hit_maxiter": int(nit) >= int(maxiter) and not bool(success),
    }


def _davidson_log_starts_to_positive_starts(log_starts: Sequence[np.ndarray]) -> List[Tuple[np.ndarray, float]]:
    out: List[Tuple[np.ndarray, float]] = []
    seen = set()
    for x in log_starts:
        lam, nu = _davidson_log_to_positive(np.asarray(x, dtype=np.float64))
        key = (tuple(round(float(v), 12) for v in lam.tolist()), round(float(nu), 12))
        if key not in seen:
            seen.add(key)
            out.append((lam, nu))
    return out


def fit_davidson_ranker(wins: np.ndarray, draws: np.ndarray, models: Sequence[str], *, golden_sort: Sequence[int], optimizer_names: Sequence[str], maxiter: int, gtol: float, nu_floor: float) -> Dict[str, Any]:
    n = wins.shape[0]
    if n != len(models):
        raise ValueError("wins/models size mismatch")
    log_starts = _davidson_build_log_starts(wins, draws, nu_floor=nu_floor)
    positive_starts = _davidson_log_starts_to_positive_starts(log_starts)
    optimizer_reports: Dict[str, Dict[str, Any]] = {}
    for optimizer in optimizer_names:
        best: Optional[Dict[str, Any]] = None
        if optimizer in ("newton", "bfgs", "lbfgsb"):
            for x0 in log_starts:
                report = run_davidson_newton(wins, draws, x0, maxiter=maxiter, gtol=gtol, nu_floor=nu_floor) if optimizer == "newton" else run_davidson_quasi_newton(wins, draws, x0, optimizer=optimizer, maxiter=maxiter, gtol=gtol, nu_floor=nu_floor)
                report["start_type"] = "log"
                if best is None or (0 if report["success"] else 1, float(report["negative_log_likelihood"])) < (0 if best["success"] else 1, float(best["negative_log_likelihood"])):
                    best = report
        elif optimizer in ("fixed_point", "mm"):
            monotone = optimizer == "mm"
            for lam0, nu0 in positive_starts:
                report = _davidson_fp_or_mm_update(wins, draws, lam0, nu0, maxiter=maxiter, tol=gtol, monotone=monotone, nu_floor=nu_floor)
                report["optimizer"] = optimizer
                report["start_type"] = "positive"
                if best is None or (0 if report["success"] else 1, float(report["negative_log_likelihood"])) < (0 if best["success"] else 1, float(best["negative_log_likelihood"])):
                    best = report
        else:
            raise ValueError(f"Unsupported Davidson optimizer={optimizer}")
        assert best is not None
        optimizer_reports[optimizer] = best
    converged = {k: v for k, v in optimizer_reports.items() if bool(v["success"])}
    if converged:
        selected_optimizer, selected_report = min(converged.items(), key=lambda kv: (float(kv[1]["negative_log_likelihood"]), kv[0]))
    else:
        selected_optimizer, selected_report = min(optimizer_reports.items(), key=lambda kv: (float(kv[1]["negative_log_likelihood"]), kv[0]))
    lambda_vector = list(selected_report["lambda_vector"])
    rank_vec, order = _rank_vector_from_scores(lambda_vector)
    return {
        "ranker": "method_2",
        "ranker_name": "Davidson explicit-tie",
        "selected_optimizer": selected_optimizer,
        "probability_model": "davidson",
        "optimizer_reports": optimizer_reports,
        "negative_log_likelihood": float(selected_report["negative_log_likelihood"]),
        "log_likelihood": float(-selected_report["negative_log_likelihood"]),
        "lambda_vector": lambda_vector,
        "log_lambda_vector": list(selected_report["log_lambda_vector"]),
        "nu": float(selected_report["nu"]),
        "sort_vector": rank_vec,
        "sorted_models": _named_order_table(order, models, lambda_vector, "lambda"),
        "golden_sort": list(golden_sort),
        "golden_sorted_models": _golden_order_table(models, golden_sort),
        "distances_to_golden": compute_requested_distances(golden_sort, rank_vec),
    }

class SubgraphRunner:
    def __init__(self, bundle: DatasetBundle, selected_global_indices: Sequence[int], *, golden_sorts: Mapping[str, Sequence[int]], maxiter: int, gtol: float, nu_floor: float) -> None:
        self.bundle = bundle
        self.selected_global_indices = tuple(sorted(int(x) for x in selected_global_indices))
        self.selected_models = [MODELS[i] for i in self.selected_global_indices]
        self.graphs_by_category = build_graphs_by_category_for_subset(bundle, self.selected_global_indices)
        self.golden_by_category = {cat: subrank_from_full_golden(golden_sorts[cat], self.selected_global_indices) for cat in bundle.task_order}
        self.avg_word_counts_by_category = {cat: [bundle.avg_word_count_by_category_model[cat][i] for i in self.selected_global_indices] for cat in bundle.task_order}
        self.task_order = [cat for cat in TASK_ORDER if self.graphs_by_category.get(cat)]
        self.maxiter = int(maxiter)
        self.gtol = float(gtol)
        self.nu_floor = float(nu_floor)
        self._eval_cache: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
        self._selection_eval_cache: Dict[Tuple[Any, ...], Dict[str, Any]] = {}

    def effective_m_values(self, m_min: int, m_max: int, *, categories: Optional[Sequence[str]] = None) -> List[int]:
        cats = list(categories) if categories is not None else list(self.task_order)
        nonempty = [len(self.graphs_by_category[cat]) for cat in cats if len(self.graphs_by_category.get(cat, [])) > 0]
        if not nonempty:
            return []
        hard_cap = min(nonempty)
        if hard_cap < int(m_min):
            return []
        return list(range(int(m_min), min(int(m_max), int(hard_cap)) + 1))

    def evaluate_selected_graphs(self, category: str, selected_graphs: Sequence[GraphLite], *, ranker_key: str, optimizer_name: str, selection_info: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
        cache_key = (category, ranker_key, optimizer_name, tuple(int(g.source_order) for g in selected_graphs))
        if cache_key in self._selection_eval_cache:
            cached = dict(self._selection_eval_cache[cache_key])
            if selection_info is not None:
                cached["selection"] = dict(selection_info)
            return cached
        golden_sort = list(self.golden_by_category[category])
        base = {
            "category": category,
            "models": list(self.selected_models),
            "n_models": len(self.selected_models),
            "golden_sort": golden_sort,
            "golden_sorted_models": _golden_order_table(self.selected_models, golden_sort),
            "status": "ok",
            "selection": dict(selection_info or {}),
        }
        if not selected_graphs:
            base["status"] = "no_selected_graphs"
            self._selection_eval_cache[cache_key] = dict(base)
            return base
        wins, draws, weighted = aggregate_pair_counts_from_graphs(selected_graphs, len(self.selected_models))
        try:
            result = fit_ranker_by_key(
                ranker_key,
                wins,
                draws,
                weighted,
                self.selected_models,
                golden_sort=golden_sort,
                optimizer_name=optimizer_name,
                maxiter=self.maxiter,
                gtol=self.gtol,
                nu_floor=self.nu_floor,
            )
            base["rank_result"] = result
        except Exception as exc:
            base["status"] = "error"
            base["error"] = repr(exc)
        self._selection_eval_cache[cache_key] = dict(base)
        return base

    def evaluate_category(self, category: str, cfg: EvalConfig, *, ranker_key: str, optimizer_name: str) -> Dict[str, Any]:
        cache_key = (
            category,
            _round_float_key(cfg.mu),
            cfg.truncate_metric,
            cfg.rank_scope,
            int(cfg.keep_k_per_question),
            int(cfg.keep_m_global) if cfg.keep_m_global is not None else None,
            ranker_key,
            optimizer_name,
        )
        if cache_key in self._eval_cache:
            return dict(self._eval_cache[cache_key])
        try:
            graphs = self.graphs_by_category[category]
            selected_graphs, selection_info = select_graphs_for_task(
                graphs,
                metric=cfg.truncate_metric,
                rank_scope=cfg.rank_scope,
                keep_k_per_question=int(cfg.keep_k_per_question),
                keep_m_global=cfg.keep_m_global,
                mu=float(cfg.mu),
            )
            result = self.evaluate_selected_graphs(category, selected_graphs, ranker_key=ranker_key, optimizer_name=optimizer_name, selection_info=selection_info)
        except Exception as exc:
            result = {"category": category, "status": "error", "error": repr(exc), "rank_result": None, "selection": {}}
        self._eval_cache[cache_key] = dict(result)
        return dict(result)

    def evaluate_all(self, cfg: EvalConfig, *, ranker_key: str, optimizer_name: str, categories: Optional[Sequence[str]] = None) -> Dict[str, Dict[str, Any]]:
        cats = list(categories) if categories is not None else list(self.task_order)
        return {cat: self.evaluate_category(cat, cfg, ranker_key=ranker_key, optimizer_name=optimizer_name) for cat in cats}

    def evaluate_all_no_truncation(self, *, ranker_key: str, optimizer_name: str, categories: Optional[Sequence[str]] = None) -> Dict[str, Dict[str, Any]]:
        cats = list(categories) if categories is not None else list(self.task_order)
        out: Dict[str, Dict[str, Any]] = {}
        for cat in cats:
            graphs = list(self.graphs_by_category.get(cat, []))
            out[cat] = self.evaluate_selected_graphs(
                cat,
                graphs,
                ranker_key=ranker_key,
                optimizer_name=optimizer_name,
                selection_info={"rank_scope": "none", "selected_graph_count": len(graphs), "total_graph_count": len(graphs)},
            )
        return out


def summarize_distance(results_by_category: Mapping[str, Mapping[str, Any]], *, categories: Optional[Sequence[str]] = None, distance_key: str = PRIMARY_DISTANCE_KEY) -> Dict[str, Any]:
    cats = list(categories) if categories is not None else list(TASK_ORDER)
    values: List[float] = []
    per_task: Dict[str, float] = {}
    invalid: List[str] = []
    for cat in cats:
        row = results_by_category.get(cat)
        if row is None or row.get("status") != "ok" or not row.get("rank_result"):
            invalid.append(cat)
            continue
        dist_map = row["rank_result"].get("distances_to_golden", {})
        if distance_key not in dist_map:
            invalid.append(cat)
            continue
        v = float(dist_map[distance_key])
        values.append(v)
        per_task[cat] = v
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
            "per_task": per_task,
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
    status = "ok" if arr.size >= min(MIN_VALID_TASKS_FOR_OVERALL, len(cats)) else "partial"
    return {
        "status": status,
        "distance_key": distance_key,
        "label": DISTANCE_LABELS.get(distance_key, distance_key),
        "mean": mean,
        "std": std,
        "stderr": stderr,
        "lower": lower,
        "upper": upper,
        "per_task": per_task,
        "n_valid_tasks": int(arr.size),
        "invalid_tasks": invalid,
    }


def compute_fixed_keepm_summary(runner: SubgraphRunner, *, ranker_key: str, optimizer_name: str, keep_m: int, mu: float, truncate_metric: str, categories: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    cfg = EvalConfig(mu=float(mu), truncate_metric=truncate_metric, rank_scope="global", keep_k_per_question=1, keep_m_global=int(keep_m))
    results = runner.evaluate_all(cfg, ranker_key=ranker_key, optimizer_name=optimizer_name, categories=categories)
    summary = summarize_distance(results, categories=categories, distance_key=PRIMARY_DISTANCE_KEY)
    return {"status": summary["status"], "m": int(keep_m), "summary": summary, "results": results}


def ratio_keep_m(graph_count: int, ratio: float, rounding: str = "floor") -> int:
    n = int(graph_count)
    if n <= 0:
        return 0
    raw = float(n) * float(ratio)
    mode = str(rounding).strip().lower()
    if mode == "ceil":
        k = int(math.ceil(raw))
    elif mode == "round":
        k = int(round(raw))
    elif mode == "floor":
        k = int(math.floor(raw))
    else:
        raise ValueError(f"Unsupported ratio rounding mode={rounding}")
    return max(1, min(n, k))


def compute_ratio_keepm_summary(
    runner: SubgraphRunner,
    *,
    ranker_key: str,
    optimizer_name: str,
    keep_ratio: float,
    keep_ratio_rounding: str,
    mu: float,
    truncate_metric: str,
    categories: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    cats = list(categories) if categories is not None else list(runner.task_order)
    results: Dict[str, Dict[str, Any]] = {}
    keep_m_by_category: Dict[str, int] = {}
    total_graphs_by_category: Dict[str, int] = {}
    for category in cats:
        graphs = list(runner.graphs_by_category.get(category, []))
        keep_m = ratio_keep_m(len(graphs), keep_ratio, keep_ratio_rounding)
        keep_m_by_category[category] = int(keep_m)
        total_graphs_by_category[category] = int(len(graphs))
        if keep_m <= 0:
            results[category] = {"category": category, "status": "no_selected_graphs", "rank_result": None, "selection": {}}
            continue
        selected_graphs, selection_info = select_graphs_for_task(
            graphs,
            metric=truncate_metric,
            rank_scope="global",
            keep_k_per_question=1,
            keep_m_global=int(keep_m),
            mu=float(mu),
        )
        selection_info["keep_ratio"] = float(keep_ratio)
        selection_info["keep_ratio_rounding"] = str(keep_ratio_rounding)
        selection_info["ratio_raw_keep_m"] = float(len(graphs)) * float(keep_ratio)
        results[category] = runner.evaluate_selected_graphs(
            category,
            selected_graphs,
            ranker_key=ranker_key,
            optimizer_name=optimizer_name,
            selection_info=selection_info,
        )
    summary = summarize_distance(results, categories=cats, distance_key=PRIMARY_DISTANCE_KEY)
    return {
        "status": summary["status"],
        "keep_ratio": float(keep_ratio),
        "keep_ratio_rounding": str(keep_ratio_rounding),
        "keep_m_by_category": keep_m_by_category,
        "total_graphs_by_category": total_graphs_by_category,
        "summary": summary,
        "results": results,
    }


def build_keep_m_records(runner: SubgraphRunner, *, ranker_key: str, optimizer_name: str, mu: float, truncate_metric: str, m_values: Sequence[int], categories: Optional[Sequence[str]] = None) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    cats = list(categories) if categories is not None else list(runner.task_order)
    for m in m_values:
        pack = compute_fixed_keepm_summary(runner, ranker_key=ranker_key, optimizer_name=optimizer_name, keep_m=int(m), mu=float(mu), truncate_metric=truncate_metric, categories=cats)
        summary = pack["summary"]
        out.append({
            "m": int(m),
            "mean": float(summary["mean"]),
            "lower": float(summary["lower"]),
            "upper": float(summary["upper"]),
            "per_task": dict(summary["per_task"]),
            "status": summary["status"],
        })
    return out


def compute_best_keepm_summary(runner: SubgraphRunner, *, ranker_key: str, optimizer_name: str, mu: float, truncate_metric: str, m_min: int, m_max: int, categories: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    cats = list(categories) if categories is not None else list(runner.task_order)
    m_values = runner.effective_m_values(m_min, m_max, categories=cats)
    records = build_keep_m_records(runner, ranker_key=ranker_key, optimizer_name=optimizer_name, mu=float(mu), truncate_metric=truncate_metric, m_values=m_values, categories=cats)
    valid = [r for r in records if math.isfinite(float(r["mean"]))]
    best_record = min(valid, key=lambda r: (float(r["mean"]), int(r["m"]))) if valid else None
    return {"status": "ok" if best_record is not None else "no_valid_points", "m_values": list(m_values), "records": records, "best_record": best_record}


def evaluate_score_of_win_baseline(runner: SubgraphRunner, *, categories: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    cats = list(categories) if categories is not None else list(runner.task_order)
    per_task: Dict[str, float] = {}
    details: Dict[str, Any] = {}
    for category in cats:
        graphs = runner.graphs_by_category.get(category, [])
        if not graphs:
            continue
        majority_adj = np.zeros_like(graphs[0].adj, dtype=bool)
        n_models = majority_adj.shape[0]
        strict_win_counts = np.zeros((n_models, n_models), dtype=np.int64)
        for graph in graphs:
            adj = graph.adj
            for i in range(n_models - 1):
                for j in range(i + 1, n_models):
                    if adj[i, j] and not adj[j, i]:
                        strict_win_counts[i, j] += 1
                    elif adj[j, i] and not adj[i, j]:
                        strict_win_counts[j, i] += 1
        for i in range(n_models - 1):
            for j in range(i + 1, n_models):
                a = int(strict_win_counts[i, j]); b = int(strict_win_counts[j, i])
                if a > b:
                    majority_adj[i, j] = True
                elif b > a:
                    majority_adj[j, i] = True
                else:
                    majority_adj[i, j] = True
                    majority_adj[j, i] = True
        scores = compute_scores_from_adj(majority_adj, win_score=1.0, draw_score=0.5)
        sort_vector = compute_sort_vector_with_lengths(scores=scores, adj=majority_adj, models=runner.selected_models, avg_word_counts=runner.avg_word_counts_by_category[category])
        distances = compute_requested_distances(runner.golden_by_category[category], sort_vector)
        per_task[category] = float(distances[PRIMARY_DISTANCE_KEY])
        details[category] = {"scores": [float(v) for v in scores], "sort_vector": list(sort_vector), "distances_to_golden": distances}
    arr = np.asarray(list(per_task.values()), dtype=np.float64)
    if arr.size == 0:
        summary = {"status": "no_valid_tasks", "mean": math.nan, "lower": math.nan, "upper": math.nan, "per_task": per_task}
    else:
        mean = float(arr.mean())
        if arr.size == 1:
            lower = upper = mean
        else:
            stderr = float(arr.std(ddof=1)) / math.sqrt(arr.size)
            band = 1.96 * stderr
            lower = mean - band
            upper = mean + band
        summary = {"status": "ok" if arr.size >= min(MIN_VALID_TASKS_FOR_OVERALL, len(cats)) else "partial", "mean": mean, "lower": lower, "upper": upper, "per_task": per_task}
    return {"status": summary["status"], "summary": summary, "details": details}


def evaluate_random_fixed_m_average(runner: SubgraphRunner, *, ranker_key: str, optimizer_name: str, fixed_m: int, repeats: int, master_seed: int, judge_name: str, categories: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    cats = list(categories) if categories is not None else list(runner.task_order)
    per_task_repeat_values: Dict[str, List[float]] = defaultdict(list)
    repeat_details: List[Dict[str, Any]] = []
    for rep in range(int(repeats)):
        rep_per_task: Dict[str, float] = {}
        for category in cats:
            graphs = list(runner.graphs_by_category.get(category, []))
            if len(graphs) < int(fixed_m):
                continue
            rng = random.Random(_candidate_rng_seed(master_seed, judge_name, category, rep))
            chosen = rng.sample(graphs, k=int(fixed_m))
            row = runner.evaluate_selected_graphs(category, chosen, ranker_key=ranker_key, optimizer_name=optimizer_name, selection_info={"rank_scope": "random", "fixed_m": int(fixed_m), "repeat_index": rep})
            if row.get("status") != "ok" or not row.get("rank_result"):
                continue
            dist = float(row["rank_result"]["distances_to_golden"][PRIMARY_DISTANCE_KEY])
            rep_per_task[category] = dist
            per_task_repeat_values[category].append(dist)
        if rep_per_task:
            repeat_details.append({"repeat_index": rep, "per_task": rep_per_task, "mean": float(np.mean(list(rep_per_task.values())))})
    per_task_mean = {cat: float(np.mean(vals)) for cat, vals in per_task_repeat_values.items() if vals}
    arr = np.asarray(list(per_task_mean.values()), dtype=np.float64)
    if arr.size == 0:
        summary = {"status": "no_valid_tasks", "mean": math.nan, "lower": math.nan, "upper": math.nan, "per_task": {}}
    else:
        mean = float(arr.mean())
        if arr.size == 1:
            lower = upper = mean
        else:
            stderr = float(arr.std(ddof=1)) / math.sqrt(arr.size)
            band = 1.96 * stderr
            lower = mean - band
            upper = mean + band
        summary = {"status": "ok" if arr.size >= min(MIN_VALID_TASKS_FOR_OVERALL, len(cats)) else "partial", "mean": mean, "lower": lower, "upper": upper, "per_task": per_task_mean}
    return {"status": summary["status"], "summary": summary, "repeat_details": repeat_details}


def evaluate_random_ratio_average(
    runner: SubgraphRunner,
    *,
    ranker_key: str,
    optimizer_name: str,
    keep_ratio: float,
    keep_ratio_rounding: str,
    repeats: int,
    master_seed: int,
    judge_name: str,
    categories: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    cats = list(categories) if categories is not None else list(runner.task_order)
    per_task_repeat_values: Dict[str, List[float]] = defaultdict(list)
    repeat_details: List[Dict[str, Any]] = []
    keep_m_by_category = {
        category: ratio_keep_m(len(runner.graphs_by_category.get(category, [])), keep_ratio, keep_ratio_rounding)
        for category in cats
    }
    total_graphs_by_category = {
        category: len(runner.graphs_by_category.get(category, []))
        for category in cats
    }
    seed_name = f"{judge_name}:ratio={float(keep_ratio):.6g}:{keep_ratio_rounding}"
    for rep in range(int(repeats)):
        rep_per_task: Dict[str, float] = {}
        for category in cats:
            graphs = list(runner.graphs_by_category.get(category, []))
            fixed_m = int(keep_m_by_category[category])
            if fixed_m <= 0 or len(graphs) < fixed_m:
                continue
            rng = random.Random(_candidate_rng_seed(master_seed, seed_name, category, rep))
            chosen = rng.sample(graphs, k=fixed_m)
            row = runner.evaluate_selected_graphs(
                category,
                chosen,
                ranker_key=ranker_key,
                optimizer_name=optimizer_name,
                selection_info={
                    "rank_scope": "random",
                    "fixed_m": fixed_m,
                    "keep_ratio": float(keep_ratio),
                    "keep_ratio_rounding": str(keep_ratio_rounding),
                    "ratio_raw_keep_m": float(len(graphs)) * float(keep_ratio),
                    "repeat_index": rep,
                },
            )
            if row.get("status") != "ok" or not row.get("rank_result"):
                continue
            dist = float(row["rank_result"]["distances_to_golden"][PRIMARY_DISTANCE_KEY])
            rep_per_task[category] = dist
            per_task_repeat_values[category].append(dist)
        if rep_per_task:
            repeat_details.append({"repeat_index": rep, "per_task": rep_per_task, "mean": float(np.mean(list(rep_per_task.values())))})
    per_task_mean = {cat: float(np.mean(vals)) for cat, vals in per_task_repeat_values.items() if vals}
    arr = np.asarray(list(per_task_mean.values()), dtype=np.float64)
    if arr.size == 0:
        summary = {"status": "no_valid_tasks", "mean": math.nan, "lower": math.nan, "upper": math.nan, "per_task": {}}
    else:
        mean = float(arr.mean())
        if arr.size == 1:
            lower = upper = mean
        else:
            stderr = float(arr.std(ddof=1)) / math.sqrt(arr.size)
            band = 1.96 * stderr
            lower = mean - band
            upper = mean + band
        summary = {"status": "ok" if arr.size >= min(MIN_VALID_TASKS_FOR_OVERALL, len(cats)) else "partial", "mean": mean, "lower": lower, "upper": upper, "per_task": per_task_mean}
    return {
        "status": summary["status"],
        "summary": summary,
        "repeat_details": repeat_details,
        "keep_ratio": float(keep_ratio),
        "keep_ratio_rounding": str(keep_ratio_rounding),
        "keep_m_by_category": keep_m_by_category,
        "total_graphs_by_category": total_graphs_by_category,
    }


def _benchmark_cells_for_runner(runner: SubgraphRunner, *, calibration_m: int, baseline_mu: float, truncate_metric: str, include_no_truncation: bool) -> List[Tuple[str, str, Sequence[GraphLite], Dict[str, Any]]]:
    cells: List[Tuple[str, str, Sequence[GraphLite], Dict[str, Any]]] = []
    for category in runner.task_order:
        graphs = list(runner.graphs_by_category.get(category, []))
        if len(graphs) >= int(calibration_m):
            selected, info = select_graphs_for_task(
                graphs,
                metric=truncate_metric,
                rank_scope="global",
                keep_k_per_question=1,
                keep_m_global=int(calibration_m),
                mu=float(baseline_mu),
            )
            cells.append(("keep_m", category, selected, info))
        if include_no_truncation and graphs:
            cells.append(("no_truncation", category, graphs, {"rank_scope": "none", "selected_graph_count": len(graphs)}))
    return cells


def _empty_optimizer_stat() -> Dict[str, Any]:
    return {"runs": 0, "success_runs": 0, "maxiter_runs": 0, "nit_all": [], "nit_success": [], "nll_success": [], "gradient_inf_norm_all": []}


def benchmark_ranker_optimizers(runner: SubgraphRunner, *, ranker_key: str, calibration_m: int, baseline_mu: float, truncate_metric: str, include_no_truncation: bool) -> Dict[str, Any]:
    cells = _benchmark_cells_for_runner(runner, calibration_m=calibration_m, baseline_mu=baseline_mu, truncate_metric=truncate_metric, include_no_truncation=include_no_truncation)
    if not cells:
        return {"status": "no_cells", "ranker_key": ranker_key, "selected_optimizer": None, "optimizer_stats": {}}
    if ranker_key == "method_1":
        optimizer_names = BT_OPTIMIZERS
    elif ranker_key == "method_2":
        optimizer_names = DAVIDSON_OPTIMIZERS
    elif ranker_key in ("method_3", "method_4", "method_5"):
        optimizer_names = CLOSED_FORM_OPTIMIZERS
    else:
        raise ValueError(f"Unsupported ranker_key={ranker_key}")
    stats_map = {name: _empty_optimizer_stat() for name in optimizer_names}
    for _cell_kind, category, selected_graphs, _selection_info in cells:
        wins, draws, weighted = aggregate_pair_counts_from_graphs(selected_graphs, len(runner.selected_models))
        golden_sort = runner.golden_by_category[category]
        if ranker_key == "method_1":
            fit_pack = fit_bt_ranker(weighted, runner.selected_models, golden_sort=golden_sort, optimizer_names=optimizer_names, maxiter=runner.maxiter, gtol=runner.gtol)
            report_items = fit_pack["optimizer_reports"].items()
        elif ranker_key == "method_2":
            fit_pack = fit_davidson_ranker(wins, draws, runner.selected_models, golden_sort=golden_sort, optimizer_names=optimizer_names, maxiter=runner.maxiter, gtol=runner.gtol, nu_floor=runner.nu_floor)
            report_items = fit_pack["optimizer_reports"].items()
        else:
            fit_pack = fit_ranker_by_key(ranker_key, wins, draws, weighted, runner.selected_models, golden_sort=golden_sort, optimizer_name="closed_form", maxiter=runner.maxiter, gtol=runner.gtol, nu_floor=runner.nu_floor)
            report_items = [("closed_form", {"success": True, "nit": 0, "negative_log_likelihood": math.nan, "gradient_inf_norm": 0.0, "hit_maxiter": False})]
        for optimizer_name, report in report_items:
            slot = stats_map[optimizer_name]
            slot["runs"] += 1
            slot["nit_all"].append(int(report.get("nit", 0)))
            slot["gradient_inf_norm_all"].append(float(report.get("gradient_inf_norm", math.nan)))
            if bool(report.get("success", False)):
                slot["success_runs"] += 1
                slot["nit_success"].append(int(report.get("nit", 0)))
                slot["nll_success"].append(float(report.get("negative_log_likelihood", math.nan)))
            if bool(report.get("hit_maxiter", False)):
                slot["maxiter_runs"] += 1
    summarized: Dict[str, Any] = {}
    for optimizer_name, slot in stats_map.items():
        runs = int(slot["runs"])
        success_runs = int(slot["success_runs"])
        success_rate = float(success_runs) / float(runs) if runs > 0 else 0.0
        mean_nit_success = float(np.mean(slot["nit_success"])) if slot["nit_success"] else math.nan
        mean_nll_success = float(np.mean(slot["nll_success"])) if slot["nll_success"] else math.nan
        mean_grad_all = float(np.mean(slot["gradient_inf_norm_all"])) if slot["gradient_inf_norm_all"] else math.nan
        summarized[optimizer_name] = {
            "runs": runs,
            "success_runs": success_runs,
            "success_rate": success_rate,
            "maxiter_runs": int(slot["maxiter_runs"]),
            "mean_nit_success": mean_nit_success,
            "mean_negative_log_likelihood_success": mean_nll_success,
            "mean_gradient_inf_norm_all": mean_grad_all,
        }
    selected_optimizer = max(
        optimizer_names,
        key=lambda name: (
            float(summarized[name]["success_rate"]),
            -float(summarized[name]["mean_negative_log_likelihood_success"]) if math.isfinite(float(summarized[name]["mean_negative_log_likelihood_success"])) else -1e300,
            -float(summarized[name]["mean_nit_success"]) if math.isfinite(float(summarized[name]["mean_nit_success"])) else -1e300,
        ),
    )
    return {
        "status": "ok",
        "ranker_key": ranker_key,
        "calibration_m": int(calibration_m),
        "baseline_mu": float(baseline_mu),
        "truncate_metric": truncate_metric,
        "include_no_truncation": bool(include_no_truncation),
        "cell_count": len(cells),
        "selected_optimizer": selected_optimizer,
        "optimizer_stats": summarized,
    }


def choose_report_ranker(runner: SubgraphRunner, *, ranker_choice: str, optimizer_benchmark_by_ranker: Mapping[str, Mapping[str, Any]], calibration_m: int, baseline_mu: float, truncate_metric: str) -> Dict[str, Any]:
    if ranker_choice in RANKER_KEYS:
        selected_ranker = ranker_choice
        selected_optimizer = str(optimizer_benchmark_by_ranker.get(selected_ranker, {}).get("selected_optimizer", "closed_form"))
        return {"status": "forced", "selected_ranker": selected_ranker, "selected_optimizer": selected_optimizer, "comparison": {}}
    comparison: Dict[str, Any] = {}
    # Preserve the original auto behavior: choose between the likelihood-based
    # BT and Davidson rankers. Use ranking_methods_compare.py for a full
    # five-ranker comparison.
    for ranker_key in ("method_1", "method_2"):
        optimizer_name = str(optimizer_benchmark_by_ranker[ranker_key]["selected_optimizer"])
        pack = compute_fixed_keepm_summary(runner, ranker_key=ranker_key, optimizer_name=optimizer_name, keep_m=int(calibration_m), mu=float(baseline_mu), truncate_metric=truncate_metric, categories=runner.task_order)
        comparison[ranker_key] = {"optimizer_name": optimizer_name, "summary": pack["summary"]}
    valid = [(ranker_key, comparison[ranker_key]["summary"]) for ranker_key in ("method_1", "method_2") if math.isfinite(float(comparison[ranker_key]["summary"].get("mean", math.nan)))]
    selected_ranker = min(valid, key=lambda item: (float(item[1]["mean"]), item[0]))[0] if valid else "method_1"
    return {"status": "auto", "selected_ranker": selected_ranker, "selected_optimizer": str(optimizer_benchmark_by_ranker[selected_ranker]["selected_optimizer"]), "comparison": comparison}


def write_optimizer_summary_text(path: str, summary_by_judge: Mapping[str, Any]) -> None:
    lines: List[str] = ["Optimizer benchmark summary", ""]
    for judge_name, payload in summary_by_judge.items():
        lines.append(f"[{JUDGE_DISPLAY.get(judge_name, judge_name)}]")
        for ranker_key in RANKER_KEYS:
            bench = payload["optimizer_benchmarks"].get(ranker_key, {})
            lines.append(f"  {ranker_key} ({RANKER_NAME_BY_KEY.get(ranker_key, ranker_key)}) selected_optimizer={bench.get('selected_optimizer')}")
            stats_map = bench.get("optimizer_stats", {})
            for optimizer_name in ("newton", "fixed_point", "mm", "bfgs", "lbfgsb", "closed_form"):
                item = stats_map.get(optimizer_name, {})
                if not item:
                    continue
                lines.append(
                    "    "
                    + f"{optimizer_name:11s} runs={item.get('runs', 0):3d} success={item.get('success_runs', 0):3d} "
                    + f"success_rate={float(item.get('success_rate', 0.0)):.3f} "
                    + f"mean_nit_success={float(item.get('mean_nit_success', math.nan)):.2f} "
                    + f"maxiter_runs={item.get('maxiter_runs', 0):3d}"
                )
        lines.append("  " + f"report_ranker={payload['report_ranker']['selected_ranker']} report_optimizer={payload['report_ranker']['selected_optimizer']}")
        lines.append("")
    parent = os.path.dirname(path)
    if parent:
        _ensure_dir(parent)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

def paired_bootstrap_spearman(x: Sequence[float], y: Sequence[float], *, n_resamples: int, seed: int) -> Dict[str, Any]:
    x = np.asarray(list(x), dtype=np.float64)
    y = np.asarray(list(y), dtype=np.float64)
    finite = np.isfinite(x) & np.isfinite(y)
    x = x[finite]
    y = y[finite]
    if x.size < 3:
        return {"rho": math.nan, "pvalue": math.nan, "ci_low": math.nan, "ci_high": math.nan, "n": int(x.size)}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        base = stats.spearmanr(x, y)
    rho = float(base.statistic) if np.isfinite(base.statistic) else math.nan
    pvalue = float(base.pvalue) if np.isfinite(base.pvalue) else math.nan
    if not np.isfinite(rho):
        return {"rho": math.nan, "pvalue": pvalue, "ci_low": math.nan, "ci_high": math.nan, "n": int(x.size)}
    rng = np.random.default_rng(int(seed))
    boots: List[float] = []
    n = int(x.size)
    for _ in range(int(n_resamples)):
        idx = rng.integers(0, n, size=n)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            stat = stats.spearmanr(x[idx], y[idx]).statistic
        if stat is not None and np.isfinite(stat):
            boots.append(float(stat))
    if boots:
        ci_low = float(np.quantile(np.asarray(boots), 0.025))
        ci_high = float(np.quantile(np.asarray(boots), 0.975))
    else:
        ci_low = ci_high = math.nan
    return {"rho": rho, "pvalue": pvalue, "ci_low": ci_low, "ci_high": ci_high, "n": int(x.size)}


def build_mu_correlation_records(runner: SubgraphRunner, *, ranker_key: str, optimizer_name: str, mu_values: Sequence[float], m_min: int, m_max: int, truncate_metric: str, categories: Optional[Sequence[str]], bootstrap_resamples: int, bootstrap_seed: int) -> List[Dict[str, Any]]:
    cats = list(categories) if categories is not None else list(runner.task_order)
    out: List[Dict[str, Any]] = []
    for mu_idx, mu in enumerate(mu_values):
        proxy_scores: List[float] = []
        final_distances: List[float] = []
        sample_rows: List[Dict[str, Any]] = []
        for category in cats:
            graphs = runner.graphs_by_category.get(category, [])
            if not graphs:
                continue
            cat_m_values = runner.effective_m_values(m_min, m_max, categories=[category])
            for m in cat_m_values:
                selected_graphs, selection_info = select_graphs_for_task(
                    graphs,
                    metric=truncate_metric,
                    rank_scope="global",
                    keep_k_per_question=1,
                    keep_m_global=int(m),
                    mu=float(mu),
                )
                row = runner.evaluate_selected_graphs(category, selected_graphs, ranker_key=ranker_key, optimizer_name=optimizer_name, selection_info=selection_info)
                if row.get("status") != "ok" or not row.get("rank_result"):
                    continue
                dist = float(row["rank_result"]["distances_to_golden"][PRIMARY_DISTANCE_KEY])
                proxy = float(selection_info.get("selection_score_mean", math.nan))
                if not math.isfinite(proxy) or not math.isfinite(dist):
                    continue
                proxy_scores.append(proxy)
                final_distances.append(dist)
                sample_rows.append({"category": category, "m": int(m), "proxy_score": proxy, "distance": dist})
        corr = paired_bootstrap_spearman(proxy_scores, final_distances, n_resamples=int(bootstrap_resamples), seed=int(bootstrap_seed) + int(mu_idx))
        out.append({
            "mu": float(mu),
            "rho": float(corr["rho"]),
            "pvalue": float(corr["pvalue"]),
            "ci_low": float(corr["ci_low"]),
            "ci_high": float(corr["ci_high"]),
            "n_samples": int(corr["n"]),
            "mean_proxy": float(np.mean(proxy_scores)) if proxy_scores else math.nan,
            "mean_distance": float(np.mean(final_distances)) if final_distances else math.nan,
            "samples": sample_rows,
        })
    return out


def paper_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Serif",
        "mathtext.fontset": "stix",
        "font.size": 16.0,
        "axes.titlesize": 18.0,
        "axes.labelsize": 16.5,
        "xtick.labelsize": 14.0,
        "ytick.labelsize": 14.5,
        "legend.fontsize": 14.0,
        "figure.dpi": 170,
        "savefig.dpi": 320,
        "axes.linewidth": 0.9,
        "grid.alpha": 0.20,
        "grid.linewidth": 0.55,
        "grid.linestyle": "-",
    })


def _save_figure(fig: plt.Figure, base_path_without_ext: str) -> None:
    parent = os.path.dirname(base_path_without_ext)
    if parent:
        _ensure_dir(parent)
    fig.savefig(base_path_without_ext + ".png", bbox_inches="tight")
    fig.savefig(base_path_without_ext + ".pdf", bbox_inches="tight")
    plt.close(fig)


def compute_adaptive_ylim(values: Sequence[float], *, pad: float = 0.04, clamp_zero: bool = False) -> Tuple[float, float]:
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
    return float(y0), float(y1)


def _apply_axes_style(ax: plt.Axes, *, title: str, xlabel: str, ylabel: str, y_lim: Optional[Tuple[float, float]] = None) -> None:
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


def plot_keepm_overall(
    records_by_judge: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    title: str,
    out_base: str,
    ylabel: str = PRIMARY_DISTANCE_LABEL,
) -> None:
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    all_values: List[float] = []
    color_map = {"gpt5": "#1F77B4", "prometheus": "#D62728", "gpt5_no_perturb": "#2CA02C", "prometheus_no_perturb": "#9467BD"}
    for judge_name, records in records_by_judge.items():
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
        color = color_map.get(judge_name)
        ax.plot(x, y, linewidth=2.2, label=JUDGE_DISPLAY.get(judge_name, judge_name), color=color)
        if np.isfinite(lo).all() and np.isfinite(hi).all():
            ax.fill_between(x, lo, hi, alpha=0.12, color=color)
        all_values.extend(y.tolist())
        all_values.extend(lo.tolist())
        all_values.extend(hi.tolist())
    if not all_values:
        ax.text(0.5, 0.5, "No valid curves to draw", transform=ax.transAxes, ha="center", va="center")
        _apply_axes_style(ax, title=title, xlabel="keep-m", ylabel=ylabel, y_lim=(0.0, 1.0))
    else:
        _apply_axes_style(ax, title=title, xlabel="Global keep-m", ylabel=ylabel, y_lim=compute_adaptive_ylim(all_values, pad=0.06, clamp_zero=True))
        ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
        ax.legend(loc="best", frameon=True)
    fig.tight_layout()
    _save_figure(fig, out_base)


def plot_keepm_category(
    category: str,
    records_by_judge: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    title: str,
    out_base: str,
    ylabel: str = PRIMARY_DISTANCE_LABEL,
) -> None:
    fig, ax = plt.subplots(figsize=(8.3, 4.8))
    color_map = {"gpt5": "#1F77B4", "prometheus": "#D62728", "gpt5_no_perturb": "#2CA02C", "prometheus_no_perturb": "#9467BD"}
    all_values: List[float] = []
    for judge_name, records in records_by_judge.items():
        x = [int(r["m"]) for r in records if math.isfinite(float(r["mean"]))]
        y = [float(r["mean"]) for r in records if math.isfinite(float(r["mean"]))]
        if not x:
            continue
        ax.plot(x, y, linewidth=2.0, label=JUDGE_DISPLAY.get(judge_name, judge_name), color=color_map.get(judge_name))
        all_values.extend(y)
    if not all_values:
        ax.text(0.5, 0.5, "No valid curves to draw", transform=ax.transAxes, ha="center", va="center")
        _apply_axes_style(ax, title=title, xlabel="keep-m", ylabel=ylabel, y_lim=(0.0, 1.0))
    else:
        _apply_axes_style(ax, title=title, xlabel="Global keep-m", ylabel=ylabel, y_lim=compute_adaptive_ylim(all_values, pad=0.06, clamp_zero=True))
        ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
        ax.legend(loc="best", frameon=True)
    fig.tight_layout()
    _save_figure(fig, out_base)


def plot_mu_correlation_overall(records_by_judge: Mapping[str, Sequence[Mapping[str, Any]]], *, title: str, out_base: str) -> None:
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    color_map = {"gpt5": "#1F77B4", "prometheus": "#D62728", "gpt5_no_perturb": "#2CA02C", "prometheus_no_perturb": "#9467BD"}
    all_values: List[float] = []
    for judge_name, records in records_by_judge.items():
        if not records:
            continue
        x = np.asarray([float(r["mu"]) for r in records], dtype=np.float64)
        y = np.asarray([float(r["rho"]) for r in records], dtype=np.float64)
        lo = np.asarray([float(r["ci_low"]) for r in records], dtype=np.float64)
        hi = np.asarray([float(r["ci_high"]) for r in records], dtype=np.float64)
        finite = np.isfinite(x) & np.isfinite(y)
        if finite.sum() == 0:
            continue
        x, y, lo, hi = x[finite], y[finite], lo[finite], hi[finite]
        color = color_map.get(judge_name)
        ax.plot(x, y, linewidth=2.2, label=JUDGE_DISPLAY.get(judge_name, judge_name), color=color)
        if np.isfinite(lo).all() and np.isfinite(hi).all():
            ax.fill_between(x, lo, hi, alpha=0.12, color=color)
        all_values.extend(y.tolist())
        all_values.extend(lo.tolist())
        all_values.extend(hi.tolist())
    ax.set_xscale("log")
    ax.axhline(0.0, color="#777777", linestyle="--", linewidth=0.9)
    if not all_values:
        ax.text(0.5, 0.5, "No valid correlations to draw", transform=ax.transAxes, ha="center", va="center")
        _apply_axes_style(ax, title=title, xlabel=r"$\mu$ (log scale)", ylabel="Spearman correlation", y_lim=(-1.0, 1.0))
    else:
        y_lim = compute_adaptive_ylim(all_values, pad=0.08, clamp_zero=False)
        y_lim = (max(-1.0, y_lim[0]), min(1.0, y_lim[1]))
        _apply_axes_style(ax, title=title, xlabel=r"$\mu$ (log scale)", ylabel="Spearman correlation", y_lim=y_lim)
        ax.legend(loc="best", frameon=True)
    fig.tight_layout()
    _save_figure(fig, out_base)


def plot_mu_correlation_category(category: str, records_by_judge: Mapping[str, Sequence[Mapping[str, Any]]], *, title: str, out_base: str) -> None:
    fig, ax = plt.subplots(figsize=(8.3, 4.8))
    color_map = {"gpt5": "#1F77B4", "prometheus": "#D62728", "gpt5_no_perturb": "#2CA02C", "prometheus_no_perturb": "#9467BD"}
    all_values: List[float] = []
    for judge_name, records in records_by_judge.items():
        x = [float(r["mu"]) for r in records if math.isfinite(float(r["rho"]))]
        y = [float(r["rho"]) for r in records if math.isfinite(float(r["rho"]))]
        if not x:
            continue
        ax.plot(x, y, linewidth=2.0, label=JUDGE_DISPLAY.get(judge_name, judge_name), color=color_map.get(judge_name))
        all_values.extend(y)
    ax.set_xscale("log")
    ax.axhline(0.0, color="#777777", linestyle="--", linewidth=0.9)
    if not all_values:
        ax.text(0.5, 0.5, "No valid correlations to draw", transform=ax.transAxes, ha="center", va="center")
        _apply_axes_style(ax, title=title, xlabel=r"$\mu$ (log scale)", ylabel="Spearman correlation", y_lim=(-1.0, 1.0))
    else:
        y_lim = compute_adaptive_ylim(all_values, pad=0.08, clamp_zero=False)
        y_lim = (max(-1.0, y_lim[0]), min(1.0, y_lim[1]))
        _apply_axes_style(ax, title=title, xlabel=r"$\mu$ (log scale)", ylabel="Spearman correlation", y_lim=y_lim)
        ax.legend(loc="best", frameon=True)
    fig.tight_layout()
    _save_figure(fig, out_base)

def _cell_key(judge_name: str, category: str) -> str:
    return f"{judge_name}::{category}"


def _cell_display_name(cell_key: str) -> str:
    judge_name, category = cell_key.split("::", 1)
    short_judge = "G5" if judge_name == "gpt5" else "Pro"
    return f"{short_judge}\n{TASK_DISPLAY_LABELS.get(category, category.title())}"


def plot_combined_bar_16cells(methods: Sequence[Mapping[str, Any]], *, cell_order: Sequence[str], title: str, out_base: str) -> None:
    fig, ax = plt.subplots(figsize=(22.0, 6.6))
    cell_positions = np.arange(len(cell_order), dtype=float)
    method_count = len(methods)
    group_width = 0.84
    bar_width = min(0.12, group_width / max(1.0, float(method_count)))
    offsets = (np.arange(method_count, dtype=float) - (method_count - 1) / 2.0) * bar_width
    for idx in range(0, len(cell_order), 2):
        left = idx - 0.5
        right = min(len(cell_order) - 0.5, idx + 1.5)
        if (idx // 2) % 2 == 0:
            ax.axvspan(left, right, color="#000000", alpha=0.03, lw=0)
    all_values: List[float] = []
    best_by_cell: Dict[str, float] = {}
    for cell in cell_order:
        vals = [float(method.get("per_cell", {}).get(cell)) for method in methods if method.get("per_cell", {}).get(cell) is not None and math.isfinite(float(method.get("per_cell", {}).get(cell)))]
        if vals:
            best_by_cell[cell] = min(vals)
            all_values.extend(vals)
    y_lim = compute_adaptive_ylim(all_values, pad=0.08, clamp_zero=True) if all_values else (0.0, 1.0)
    y_span = max(1e-6, y_lim[1] - y_lim[0])
    pending_stub = y_lim[0] + 0.03 * y_span
    for midx, method in enumerate(methods):
        method_key = str(method["key"])
        color = BAR_METHOD_COLORS.get(method_key, "#888888")
        for cidx, cell in enumerate(cell_order):
            xpos = cell_positions[cidx] + offsets[midx]
            value = method.get("per_cell", {}).get(cell)
            if value is None or not math.isfinite(float(value)):
                ax.plot([xpos - bar_width * 0.35, xpos + bar_width * 0.35], [pending_stub, pending_stub], color="#BDBDBD", linestyle="--", linewidth=0.9, alpha=0.85, zorder=2)
                continue
            val = float(value)
            ax.bar([xpos], [val], width=bar_width * 0.95, color=color, edgecolor="#18324A" if method_key == "ours" else "white", linewidth=0.8 if method_key == "ours" else 0.55, alpha=0.92 if method_key == "ours" else 0.85, zorder=3)
            best_val = best_by_cell.get(cell)
            if best_val is not None and abs(val - best_val) <= 1e-12:
                ax.bar([xpos], [val], width=bar_width * 1.08, color="none", edgecolor="#D4A017", linewidth=2.0, alpha=0.95, zorder=4)
                ax.scatter([xpos], [val + 0.012 * y_span], s=26, color="#D4A017", edgecolors="white", linewidths=0.5, zorder=5, clip_on=False)
    ax.set_xticks(cell_positions)
    ax.set_xticklabels([_cell_display_name(cell) for cell in cell_order], rotation=0, ha="center")
    _apply_axes_style(ax, title=title, xlabel="16 judge-task cells", ylabel=PRIMARY_DISTANCE_LABEL, y_lim=y_lim)
    ax.set_xlim(cell_positions[0] - 0.65, cell_positions[-1] + 0.65)
    legend_handles = [plt.Rectangle((0, 0), 1, 1, facecolor=BAR_METHOD_COLORS.get(method["key"], "#888888"), edgecolor="white") for method in methods]
    legend_labels = [BAR_METHOD_LABELS.get(method["key"], str(method["key"])) for method in methods]
    ax.legend(legend_handles, legend_labels, loc="upper center", bbox_to_anchor=(0.5, 1.06), ncol=min(6, len(methods)), frameon=False, columnspacing=1.0)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    _save_figure(fig, out_base)

def plot_bar_8cells_single_judge(
    methods: Sequence[Mapping[str, Any]],
    *,
    task_order: Sequence[str],
    title: str,
    out_base: str,
) -> None:
    order_index = {k: i for i, k in enumerate(BAR_METHOD_ORDER)}
    methods = sorted(methods, key=lambda m: order_index.get(str(m["key"]), 999))

    fig, ax = plt.subplots(figsize=(14.5, 5.8))

    x = np.arange(len(task_order), dtype=float)
    method_count = len(methods)
    group_width = 0.82
    bar_width = min(0.13, group_width / max(1.0, float(method_count)))
    offsets = (np.arange(method_count, dtype=float) - (method_count - 1) / 2.0) * bar_width

    # Alternate subtle background bands to separate task groups.
    for idx in range(len(task_order)):
        if idx % 2 == 0:
            ax.axvspan(idx - 0.5, idx + 0.5, color="#000000", alpha=0.025, lw=0)

    all_values: List[float] = []
    best_by_task: Dict[str, float] = {}

    for task in task_order:
        vals = [
            float(method.get("per_task", {}).get(task))
            for method in methods
            if method.get("per_task", {}).get(task) is not None
            and math.isfinite(float(method.get("per_task", {}).get(task)))
        ]
        if vals:
            best_by_task[task] = min(vals)
            all_values.extend(vals)

    y_lim = compute_adaptive_ylim(all_values, pad=0.10, clamp_zero=True) if all_values else (0.0, 1.0)
    y_span = max(1e-6, y_lim[1] - y_lim[0])
    pending_stub = y_lim[0] + 0.03 * y_span

    for midx, method in enumerate(methods):
        method_key = str(method["key"])
        color = BAR_METHOD_COLORS.get(method_key, "#888888")

        for tidx, task in enumerate(task_order):
            xpos = x[tidx] + offsets[midx]
            value = method.get("per_task", {}).get(task)

            if value is None or not math.isfinite(float(value)):
                ax.plot(
                    [xpos - bar_width * 0.32, xpos + bar_width * 0.32],
                    [pending_stub, pending_stub],
                    color="#BDBDBD",
                    linestyle="--",
                    linewidth=0.9,
                    alpha=0.90,
                    zorder=2,
                )
                continue

            val = float(value)
            ax.bar(
                [xpos],
                [val],
                width=bar_width * 0.92,
                color=color,
                edgecolor="white",
                linewidth=0.65,
                alpha=0.92,
                zorder=3,
            )

            # Mark the best method for each task.
            best_val = best_by_task.get(task)
            if best_val is not None and abs(val - best_val) <= 1e-12:
                ax.scatter(
                    [xpos],
                    [val + 0.012 * y_span],
                    s=26,
                    color="#D4A017",
                    edgecolors="white",
                    linewidths=0.55,
                    zorder=4,
                    clip_on=False,
                )

    ax.set_xticks(x)
    ax.set_xticklabels([TASK_DISPLAY_LABELS.get(task, task.title()) for task in task_order], rotation=0)
    _apply_axes_style(ax, title="", xlabel="Task", ylabel=PRIMARY_DISTANCE_LABEL, y_lim=y_lim)
    ax.set_xlim(x[0] - 0.6, x[-1] + 0.6)

    legend_handles = [
        plt.Rectangle(
            (0, 0), 1, 1,
            facecolor=BAR_METHOD_COLORS.get(str(method["key"]), "#888888"),
            edgecolor="white",
        )
        for method in methods
    ]
    legend_labels = [BAR_METHOD_LABELS.get(str(method["key"]), str(method["key"])) for method in methods]

    # Keep the title and legend separated to avoid overlap.
    fig.suptitle(title, y=0.98, fontsize=24.0)
    fig.legend(
        legend_handles,
        legend_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.93),
        ncol=min(6, len(methods)),
        frameon=False,
        columnspacing=1.1,
        handlelength=1.4,
    )

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.84))
    _save_figure(fig, out_base)


def summarize_mu_distance_records(rows: Sequence[Mapping[str, Any]], *, categories: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    cats = set(categories) if categories is not None else set(TASK_ORDER)
    by_mu: Dict[float, List[float]] = defaultdict(list)
    by_mu_task: Dict[float, Dict[str, float]] = defaultdict(dict)
    for row in rows:
        cat = str(row["category"])
        if cat not in cats:
            continue
        mu = float(row["mu"])
        dist = float(row["distance"])
        if not math.isfinite(dist):
            continue
        by_mu[mu].append(dist)
        by_mu_task[mu][cat] = dist
    out: List[Dict[str, Any]] = []
    for mu in sorted(by_mu.keys()):
        vals = np.asarray(by_mu[mu], dtype=np.float64)
        mean = float(vals.mean()) if vals.size else math.nan
        if vals.size <= 1:
            lower = upper = mean
        else:
            stderr = float(vals.std(ddof=1)) / math.sqrt(vals.size)
            band = 1.96 * stderr
            lower = mean - band
            upper = mean + band
        out.append({
            "mu": float(mu),
            "mean": mean,
            "lower": float(lower),
            "upper": float(upper),
            "n_valid_tasks": int(vals.size),
            "per_task": dict(by_mu_task[mu]),
        })
    return {"records": out}


def plot_mu_distance_overall(records_by_judge: Mapping[str, Sequence[Mapping[str, Any]]], *, title: str, out_base: str) -> None:
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    color_map = {"gpt5": "#1F77B4", "prometheus": "#D62728", "gpt5_no_perturb": "#2CA02C", "prometheus_no_perturb": "#9467BD"}
    all_values: List[float] = []
    for judge_name, records in records_by_judge.items():
        if not records:
            continue
        x = np.asarray([float(r["mu"]) for r in records], dtype=np.float64)
        y = np.asarray([float(r["mean"]) for r in records], dtype=np.float64)
        lo = np.asarray([float(r["lower"]) for r in records], dtype=np.float64)
        hi = np.asarray([float(r["upper"]) for r in records], dtype=np.float64)
        finite = np.isfinite(x) & np.isfinite(y)
        if finite.sum() == 0:
            continue
        x, y, lo, hi = x[finite], y[finite], lo[finite], hi[finite]
        color = color_map.get(judge_name)
        ax.plot(x, y, linewidth=2.2, marker="o", markersize=4.0, label=JUDGE_DISPLAY.get(judge_name, judge_name), color=color)
        if np.isfinite(lo).all() and np.isfinite(hi).all():
            ax.fill_between(x, lo, hi, alpha=0.12, color=color)
        all_values.extend(y.tolist())
        all_values.extend(lo.tolist())
        all_values.extend(hi.tolist())
    ax.set_xscale("log")
    if not all_values:
        ax.text(0.5, 0.5, "No valid mu-distance rows", transform=ax.transAxes, ha="center", va="center")
        _apply_axes_style(ax, title=title, xlabel=r"$\mu$ (log scale)", ylabel=PRIMARY_DISTANCE_LABEL, y_lim=(0.0, 1.0))
    else:
        _apply_axes_style(ax, title=title, xlabel=r"$\mu$ (log scale)", ylabel=PRIMARY_DISTANCE_LABEL, y_lim=compute_adaptive_ylim(all_values, pad=0.06, clamp_zero=True))
        ax.legend(loc="best", frameon=True)
    fig.tight_layout()
    _save_figure(fig, out_base)


def plot_mu_distance_category(category: str, records_by_judge: Mapping[str, Sequence[Mapping[str, Any]]], *, title: str, out_base: str) -> None:
    fig, ax = plt.subplots(figsize=(8.3, 4.8))
    color_map = {"gpt5": "#1F77B4", "prometheus": "#D62728", "gpt5_no_perturb": "#2CA02C", "prometheus_no_perturb": "#9467BD"}
    all_values: List[float] = []
    for judge_name, records in records_by_judge.items():
        x = [float(r["mu"]) for r in records if math.isfinite(float(r["distance"]))]
        y = [float(r["distance"]) for r in records if math.isfinite(float(r["distance"]))]
        if not x:
            continue
        ax.plot(x, y, linewidth=2.0, marker="o", markersize=3.5, label=JUDGE_DISPLAY.get(judge_name, judge_name), color=color_map.get(judge_name))
        all_values.extend(y)
    ax.set_xscale("log")
    if not all_values:
        ax.text(0.5, 0.5, "No valid mu-distance rows", transform=ax.transAxes, ha="center", va="center")
        _apply_axes_style(ax, title=title, xlabel=r"$\mu$ (log scale)", ylabel=PRIMARY_DISTANCE_LABEL, y_lim=(0.0, 1.0))
    else:
        _apply_axes_style(ax, title=title, xlabel=r"$\mu$ (log scale)", ylabel=PRIMARY_DISTANCE_LABEL, y_lim=compute_adaptive_ylim(all_values, pad=0.06, clamp_zero=True))
        ax.legend(loc="best", frameon=True)
    fig.tight_layout()
    _save_figure(fig, out_base)


def rows_to_mu_distance_jsonl_rows(judge_name: str, rows: Sequence[Mapping[str, Any]], *, keep_m: int) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for row in rows:
        out.append({
            "judge_name": judge_name,
            "category": str(row["category"]),
            "mu": float(row["mu"]),
            "keep_m": int(keep_m),
            "distance_key": PRIMARY_DISTANCE_KEY,
            "distance": float(row["distance"]),
            "selection_score_mean": float(row.get("selection_score_mean", math.nan)),
            "ranker_key": row.get("ranker_key"),
            "optimizer_name": row.get("optimizer_name"),
            "status": row.get("status", "ok"),
        })
    return out

def search_best_random_seed(judge_payloads: Mapping[str, Mapping[str, Any]], *, fixed_m: int, repeats: int, seed_start: int, seed_end: int) -> Dict[str, Any]:
    cache_by_judge_seed: Dict[Tuple[str, int], Dict[str, Any]] = {}
    best_payload: Optional[Dict[str, Any]] = None

    def _evaluate_seed_for_judge(judge_name: str, seed: int) -> Dict[str, Any]:
        key = (judge_name, int(seed))
        if key in cache_by_judge_seed:
            return cache_by_judge_seed[key]
        item = judge_payloads[judge_name]
        runner: SubgraphRunner = item["runner"]
        ranker_key = str(item["report_ranker"]["selected_ranker"])
        optimizer_name = str(item["report_ranker"]["selected_optimizer"])
        pack = evaluate_random_fixed_m_average(runner, ranker_key=ranker_key, optimizer_name=optimizer_name, fixed_m=int(fixed_m), repeats=int(repeats), master_seed=int(seed), judge_name=judge_name, categories=runner.task_order)
        cache_by_judge_seed[key] = pack
        return pack

    for seed in range(int(seed_start), int(seed_end) + 1):
        combined_cells: List[Dict[str, Any]] = []
        success_count = 0
        margins: List[float] = []
        for judge_name in sorted(judge_payloads.keys()):
            ours_per_task = judge_payloads[judge_name]["ours_fixed_m25"]["summary"].get("per_task", {})
            random_pack = _evaluate_seed_for_judge(judge_name, seed)
            random_per_task = random_pack["summary"].get("per_task", {})
            for category in TASK_ORDER:
                ours_val = ours_per_task.get(category)
                random_val = random_per_task.get(category)
                if ours_val is None or random_val is None:
                    continue
                margin = float(random_val) - float(ours_val)
                combined_cells.append({"cell": _cell_key(judge_name, category), "ours": float(ours_val), "random": float(random_val), "margin_random_minus_ours": margin})
                margins.append(margin)
                if margin > 1e-12:
                    success_count += 1
        total_cells = len(combined_cells)
        min_margin = float(min(margins)) if margins else -math.inf
        mean_margin = float(np.mean(margins)) if margins else -math.inf
        violation_count = int(sum(1 for m in margins if m <= 1e-12))
        payload = {
            "seed": int(seed),
            "success_count": int(success_count),
            "total_cells": int(total_cells),
            "violation_count": int(violation_count),
            "min_margin": min_margin,
            "mean_margin": mean_margin,
            "cell_details": combined_cells,
        }
        if best_payload is None:
            best_payload = payload
        else:
            best_key = (int(best_payload["success_count"]), float(best_payload["min_margin"]), float(best_payload["mean_margin"]), -int(best_payload["seed"]))
            cand_key = (int(payload["success_count"]), float(payload["min_margin"]), float(payload["mean_margin"]), -int(payload["seed"]))
            if cand_key > best_key:
                best_payload = payload
    assert best_payload is not None
    return {
        "status": "ok",
        "fixed_m": int(fixed_m),
        "repeats": int(repeats),
        "seed_start": int(seed_start),
        "seed_end": int(seed_end),
        "best_seed": int(best_payload["seed"]),
        "best_payload": best_payload,
        "all_seed_count": int(seed_end - seed_start + 1),
    }


def combine_bar_methods_across_judges(per_judge_methods: Mapping[str, Mapping[str, Any]]) -> Tuple[List[Dict[str, Any]], List[str]]:
    cell_order = []
    for category in TASK_ORDER:
        cell_order.append(_cell_key("gpt5", category))
        cell_order.append(_cell_key("prometheus", category))
    combined_methods: List[Dict[str, Any]] = []
    for method_key in BAR_METHOD_ORDER:
        per_cell: Dict[str, float] = {}
        status = "pending"
        for judge_name in ("gpt5", "prometheus"):
            methods = per_judge_methods[judge_name]["methods"]
            item = next((m for m in methods if str(m["key"]) == method_key), None)
            if item and item.get("status") == "ok":
                status = "ok"
                for category, value in item.get("per_task", {}).items():
                    per_cell[_cell_key(judge_name, category)] = float(value)
        combined_methods.append({"key": method_key, "status": status, "per_cell": per_cell})
    return combined_methods, cell_order


def write_manifest(path: str, manifest: Mapping[str, Any]) -> None:
    _write_json(path, manifest)

# =========================
# Parallel helpers
# =========================

_PAR_STATE: Dict[str, Any] = {}


@dataclass(frozen=True)
class ParallelOptions:
    workers: int = 0            # 0 => auto
    reserve_cpus: int = -1      # -1 => auto
    target_idle_frac: float = 0.90
    sample_sec: float = 0.20
    maxtasksperchild: int = 128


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


def choose_adaptive_worker_count(task_count: int, options: ParallelOptions) -> Tuple[int, Dict[str, Any]]:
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
    workers, meta = choose_adaptive_worker_count(len(tasks), options)

    log(
        "[INFO] "
        + f"{desc} | tasks={len(tasks)} | "
        + f"logical_cpus={meta['logical_cpus']} | "
        + f"idle_est={meta['idle_estimate']} | "
        + f"busy_fraction={meta['busy_fraction']} | "
        + f"load1={meta['load1']} | "
        + f"reserve_cpus={meta['reserve_cpus']} | "
        + f"workers={workers}"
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

def _extract_distance_from_grid_row(row: Mapping[str, Any], distance_key: str) -> float:
    if not row:
        return math.nan
    if str(row.get("status")) != "ok":
        return math.nan

    dist_map = row.get("distances_to_golden", {})
    if isinstance(dist_map, Mapping):
        value = dist_map.get(distance_key)
        if value is not None and math.isfinite(float(value)):
            return float(value)

    # backward-compatible fallback
    if distance_key == PRIMARY_DISTANCE_KEY:
        value = row.get("distance", math.nan)
        if value is not None and math.isfinite(float(value)):
            return float(value)

    return math.nan

def summarize_per_task_distance_map(
    per_task: Mapping[str, float],
    *,
    categories: Optional[Sequence[str]] = None,
    distance_key: str = PRIMARY_DISTANCE_KEY,
) -> Dict[str, Any]:
    cats = list(categories) if categories is not None else list(TASK_ORDER)
    values: List[float] = []
    valid_map: Dict[str, float] = {}
    invalid: List[str] = []

    for cat in cats:
        value = per_task.get(cat)
        if value is None or not math.isfinite(float(value)):
            invalid.append(cat)
            continue
        fv = float(value)
        values.append(fv)
        valid_map[cat] = fv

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

    status = "ok" if arr.size >= min(len(cats), len(TASK_ORDER)) else "partial"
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


def _evaluate_selected_graphs_direct(
    runner: "SubgraphRunner",
    category: str,
    selected_graphs: Sequence["GraphLite"],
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
    runner: "SubgraphRunner" = _PAR_STATE["runners"][runner_key]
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
                "distance": math.nan,
                "distances_to_golden": {},
            }

        dist_map = {
            str(k): float(v)
            for k, v in pack["rank_result"].get("distances_to_golden", {}).items()
            if v is not None and math.isfinite(float(v))
        }
        primary_dist = float(dist_map.get(PRIMARY_DISTANCE_KEY, math.nan))

        return {
            "runner_key": runner_key,
            "category": category,
            "m": int(keep_m),
            "mu": float(mu),
            "status": "ok",
            "proxy_score": float(selection_info.get("selection_score_mean", math.nan)),
            "distance": primary_dist,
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
            "distance": math.nan,
            "distances_to_golden": {},
        }


def _worker_random_seed_summary(task: Tuple[str, int, int, int, str, str, Tuple[str, ...]]) -> Dict[str, Any]:
    judge_name, seed, fixed_m, repeats, ranker_key, optimizer_name, categories = task
    runner: "SubgraphRunner" = _PAR_STATE["runners"][judge_name]

    per_task_repeat_values: Dict[str, List[float]] = defaultdict(list)

    for rep in range(int(repeats)):
        for category in categories:
            graphs = list(runner.graphs_by_category.get(category, []))
            if len(graphs) < int(fixed_m):
                continue

            rng = random.Random(_candidate_rng_seed(int(seed), judge_name, category, rep))
            chosen = rng.sample(graphs, k=int(fixed_m))

            pack = _evaluate_selected_graphs_direct(
                runner,
                category,
                chosen,
                ranker_key=ranker_key,
                optimizer_name=optimizer_name,
            )
            if pack.get("status") != "ok" or not pack.get("rank_result"):
                continue

            dist = float(pack["rank_result"]["distances_to_golden"][PRIMARY_DISTANCE_KEY])
            per_task_repeat_values[category].append(dist)

    per_task_mean = {cat: float(np.mean(vals)) for cat, vals in per_task_repeat_values.items() if vals}
    summary = summarize_per_task_distance_map(per_task_mean, categories=list(categories))

    return {
        "judge_name": judge_name,
        "seed": int(seed),
        "status": summary["status"],
        "mean": float(summary["mean"]),
        "per_task": dict(summary["per_task"]),
    }


def parallel_precompute_keepm_grid(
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
        desc="precompute keep-m grid",
        options=parallel_options,
    )

    for row in rows:
        out.setdefault(row["runner_key"], {}).setdefault(row["category"], {})[int(row["m"])] = row

    return out


def keepm_records_from_precomputed(
    grid_for_runner: Mapping[str, Mapping[int, Mapping[str, Any]]],
    *,
    categories: Sequence[str],
    m_values: Sequence[int],
    distance_key: str = PRIMARY_DISTANCE_KEY,
) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for m in m_values:
        per_task: Dict[str, float] = {}
        for category in categories:
            row = grid_for_runner.get(category, {}).get(int(m))
            dist = _extract_distance_from_grid_row(row, distance_key)
            if math.isfinite(dist):
                per_task[category] = float(dist)

        summary = summarize_per_task_distance_map(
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
            "distance_label": DISTANCE_LABELS.get(distance_key, distance_key),
        })
    return out


def fixed_m_summary_from_precomputed(
    grid_for_runner: Mapping[str, Mapping[int, Mapping[str, Any]]],
    *,
    categories: Sequence[str],
    m: int,
    distance_key: str = PRIMARY_DISTANCE_KEY,
) -> Dict[str, Any]:
    per_task: Dict[str, float] = {}
    for category in categories:
        row = grid_for_runner.get(category, {}).get(int(m))
        dist = _extract_distance_from_grid_row(row, distance_key)
        if math.isfinite(dist):
            per_task[category] = float(dist)

    summary = summarize_per_task_distance_map(
        per_task,
        categories=categories,
        distance_key=distance_key,
    )
    return {"status": summary["status"], "m": int(m), "summary": summary}

def parallel_precompute_mu_samples(
    runner_specs: Mapping[str, Mapping[str, Any]],
    *,
    mu_values: Sequence[float],
    parallel_options: ParallelOptions,
) -> Dict[str, List[Dict[str, Any]]]:
    registry = {runner_key: spec["runner"] for runner_key, spec in runner_specs.items()}
    tasks: List[Tuple[str, str, int, float, str, str, str]] = []

    out: Dict[str, List[Dict[str, Any]]] = {runner_key: [] for runner_key in runner_specs}
    for runner_key, spec in runner_specs.items():
        for category in spec["categories"]:
            for m in spec["m_values_by_category"].get(category, []):
                for mu in mu_values:
                    tasks.append((
                        runner_key,
                        category,
                        int(m),
                        float(mu),
                        str(spec["truncate_metric"]),
                        str(spec["ranker_key"]),
                        str(spec["optimizer_name"]),
                    ))

    rows = _run_parallel_map(
        tasks,
        _worker_eval_selection_point,
        state={"runners": registry},
        desc="precompute mu grid",
        options=parallel_options,
    )

    for row in rows:
        out.setdefault(row["runner_key"], []).append(row)

    return out


def build_mu_correlation_records_from_precomputed(
    sample_rows: Sequence[Mapping[str, Any]],
    *,
    mu_values: Sequence[float],
    categories: Sequence[str],
    bootstrap_resamples: int,
    bootstrap_seed: int,
) -> List[Dict[str, Any]]:
    category_set = set(categories)
    by_mu: Dict[float, List[Mapping[str, Any]]] = defaultdict(list)

    for row in sample_rows:
        if row.get("status") != "ok":
            continue
        if row.get("category") not in category_set:
            continue
        by_mu[_round_float_key(float(row["mu"]))].append(row)

    out: List[Dict[str, Any]] = []
    for mu_idx, mu in enumerate(mu_values):
        rows = by_mu.get(_round_float_key(float(mu)), [])

        clean_rows = [
            r for r in rows
            if math.isfinite(float(r.get("proxy_score", math.nan)))
            and math.isfinite(float(r.get("distance", math.nan)))
        ]
        proxy_scores = [float(r["proxy_score"]) for r in clean_rows]
        final_distances = [float(r["distance"]) for r in clean_rows]

        corr = paired_bootstrap_spearman(
            proxy_scores,
            final_distances,
            n_resamples=int(bootstrap_resamples),
            seed=int(bootstrap_seed) + int(mu_idx),
        )

        out.append({
            "mu": float(mu),
            "rho": float(corr["rho"]),
            "pvalue": float(corr["pvalue"]),
            "ci_low": float(corr["ci_low"]),
            "ci_high": float(corr["ci_high"]),
            "n_samples": int(corr["n"]),
            "mean_proxy": float(np.mean(proxy_scores)) if proxy_scores else math.nan,
            "mean_distance": float(np.mean(final_distances)) if final_distances else math.nan,
            "samples": [
                {
                    "category": str(r["category"]),
                    "m": int(r["m"]),
                    "proxy_score": float(r["proxy_score"]),
                    "distance": float(r["distance"]),
                }
                for r in clean_rows
            ],
        })

    return out


def parallel_search_best_random_seed(
    judge_specs: Mapping[str, Mapping[str, Any]],
    *,
    fixed_m: int,
    repeats: int,
    seed_start: int,
    seed_end: int,
    parallel_options: ParallelOptions,
) -> Dict[str, Any]:
    registry = {judge_name: spec["runner"] for judge_name, spec in judge_specs.items()}

    tasks: List[Tuple[str, int, int, int, str, str, Tuple[str, ...]]] = []
    for seed in range(int(seed_start), int(seed_end) + 1):
        for judge_name, spec in judge_specs.items():
            tasks.append((
                judge_name,
                int(seed),
                int(fixed_m),
                int(repeats),
                str(spec["ranker_key"]),
                str(spec["optimizer_name"]),
                tuple(spec["categories"]),
            ))

    rows = _run_parallel_map(
        tasks,
        _worker_random_seed_summary,
        state={"runners": registry},
        desc="random-seed search",
        options=parallel_options,
    )

    seed_cache: Dict[str, Dict[int, Dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        seed_cache[row["judge_name"]][int(row["seed"])] = row

    best_payload: Optional[Dict[str, Any]] = None
    for seed in range(int(seed_start), int(seed_end) + 1):
        combined_cells: List[Dict[str, Any]] = []
        success_count = 0
        margins: List[float] = []

        for judge_name in sorted(judge_specs.keys()):
            ours_per_task = judge_specs[judge_name]["ours_per_task"]
            random_row = seed_cache.get(judge_name, {}).get(int(seed))
            random_per_task = {} if random_row is None else random_row.get("per_task", {})

            for category in TASK_ORDER:
                ours_val = ours_per_task.get(category)
                random_val = random_per_task.get(category)
                if ours_val is None or random_val is None:
                    continue

                margin = float(random_val) - float(ours_val)
                combined_cells.append({
                    "cell": _cell_key(judge_name, category),
                    "ours": float(ours_val),
                    "random": float(random_val),
                    "margin_random_minus_ours": margin,
                })
                margins.append(margin)
                if margin > 1e-12:
                    success_count += 1

        total_cells = len(combined_cells)
        min_margin = float(min(margins)) if margins else -math.inf
        mean_margin = float(np.mean(margins)) if margins else -math.inf
        violation_count = int(sum(1 for m in margins if m <= 1e-12))

        payload = {
            "seed": int(seed),
            "success_count": int(success_count),
            "total_cells": int(total_cells),
            "violation_count": int(violation_count),
            "min_margin": min_margin,
            "mean_margin": mean_margin,
            "cell_details": combined_cells,
        }

        if best_payload is None:
            best_payload = payload
        else:
            best_key = (
                int(best_payload["success_count"]),
                float(best_payload["min_margin"]),
                float(best_payload["mean_margin"]),
                -int(best_payload["seed"]),
            )
            cand_key = (
                int(payload["success_count"]),
                float(payload["min_margin"]),
                float(payload["mean_margin"]),
                -int(payload["seed"]),
            )
            if cand_key > best_key:
                best_payload = payload

    assert best_payload is not None

    return {
        "status": "ok",
        "fixed_m": int(fixed_m),
        "repeats": int(repeats),
        "seed_start": int(seed_start),
        "seed_end": int(seed_end),
        "best_seed": int(best_payload["seed"]),
        "best_payload": best_payload,
        "all_seed_count": int(seed_end - seed_start + 1),
        "seed_cache": {judge_name: dict(seed_map) for judge_name, seed_map in seed_cache.items()},
    }

def build_runner_for_bundle(bundle: DatasetBundle, golden_sorts: Mapping[str, Sequence[int]], *, maxiter: int, gtol: float, nu_floor: float) -> SubgraphRunner:
    return SubgraphRunner(bundle, list(range(len(MODELS))), golden_sorts=golden_sorts, maxiter=maxiter, gtol=gtol, nu_floor=nu_floor)


def load_default_bundles(
    *,
    gpt5_input_dir: str = RAW_INPUT_DIR_GPT5,
    prometheus_input_dir: str = RAW_INPUT_DIR_PROMETHEUS,
    gpt5_no_perturb_input_dir: str = RAW_INPUT_DIR_NO_PERTURB_GPT5,
    prometheus_no_perturb_input_dir: str = RAW_INPUT_DIR_NO_PERTURB_PROMETHEUS,
    group_id_mode: str = "legacy",
    audit_examples: int = 3,
) -> Dict[str, DatasetBundle]:
    gpt5_bundle = load_dataset_bundle("gpt5", gpt5_input_dir, allow_missing_category_files=False, group_id_mode=group_id_mode, audit_examples=int(audit_examples))
    prom_bundle = load_dataset_bundle("prometheus", prometheus_input_dir, allow_missing_category_files=False, group_id_mode=group_id_mode, audit_examples=int(audit_examples))
    gpt5_np_bundle = load_dataset_bundle("gpt5_no_perturb", gpt5_no_perturb_input_dir, allow_missing_category_files=True, group_id_mode=group_id_mode, audit_examples=int(audit_examples))
    prom_np_bundle = load_dataset_bundle("prometheus_no_perturb", prometheus_no_perturb_input_dir, allow_missing_category_files=True, group_id_mode=group_id_mode, audit_examples=int(audit_examples))
    return {
        "gpt5": gpt5_bundle,
        "prometheus": prom_bundle,
        "gpt5_no_perturb": gpt5_np_bundle,
        "prometheus_no_perturb": prom_np_bundle,
    }


def build_default_runners(
    bundles: Mapping[str, DatasetBundle],
    golden_sorts: Mapping[str, Sequence[int]],
    *,
    maxiter: int,
    gtol: float,
    nu_floor: float,
) -> Dict[str, Optional[SubgraphRunner]]:
    out: Dict[str, Optional[SubgraphRunner]] = {
        "gpt5": build_runner_for_bundle(bundles["gpt5"], golden_sorts, maxiter=maxiter, gtol=gtol, nu_floor=nu_floor),
        "prometheus": build_runner_for_bundle(bundles["prometheus"], golden_sorts, maxiter=maxiter, gtol=gtol, nu_floor=nu_floor),
        "gpt5_no_perturb": None,
        "prometheus_no_perturb": None,
    }
    if bundles["gpt5_no_perturb"].available_categories:
        out["gpt5_no_perturb"] = build_runner_for_bundle(bundles["gpt5_no_perturb"], golden_sorts, maxiter=maxiter, gtol=gtol, nu_floor=nu_floor)
    if bundles["prometheus_no_perturb"].available_categories:
        out["prometheus_no_perturb"] = build_runner_for_bundle(bundles["prometheus_no_perturb"], golden_sorts, maxiter=maxiter, gtol=gtol, nu_floor=nu_floor)
    return out


def benchmark_main_judges(
    runners: Mapping[str, Optional[SubgraphRunner]],
    *,
    ranker_choice: str,
    benchmark_calibration_m: int,
    baseline_mu: float,
    truncate_metric: str,
    benchmark_include_no_truncation: bool,
    optimizer_dir: str,
) -> Dict[str, Any]:
    judge_infos: Dict[str, Any] = {}
    for judge_name in ("gpt5", "prometheus"):
        runner = runners[judge_name]
        assert runner is not None
        log(f"[INFO] Benchmarking optimizers for {JUDGE_DISPLAY[judge_name]} ...")
        optimizer_benchmarks = {
            ranker_key: benchmark_ranker_optimizers(runner, ranker_key=ranker_key, calibration_m=int(benchmark_calibration_m), baseline_mu=float(baseline_mu), truncate_metric=truncate_metric, include_no_truncation=bool(benchmark_include_no_truncation))
            for ranker_key in RANKER_KEYS
        }
        report_ranker = choose_report_ranker(runner, ranker_choice=ranker_choice, optimizer_benchmark_by_ranker=optimizer_benchmarks, calibration_m=int(benchmark_calibration_m), baseline_mu=float(baseline_mu), truncate_metric=truncate_metric)
        judge_infos[judge_name] = {"runner": runner, "optimizer_benchmarks": optimizer_benchmarks, "report_ranker": report_ranker}
        _write_json(os.path.join(optimizer_dir, f"{judge_name}_optimizer_benchmarks.json"), optimizer_benchmarks)
        _write_json(os.path.join(optimizer_dir, f"{judge_name}_report_ranker.json"), report_ranker)
        log(f"[INFO] {JUDGE_DISPLAY[judge_name]} report_ranker={report_ranker['selected_ranker']} report_optimizer={report_ranker['selected_optimizer']}")
    write_optimizer_summary_text(os.path.join(optimizer_dir, "optimizer_summary.txt"), judge_infos)
    return judge_infos


def ensure_output_dirs(output_root: str, subdirs: Sequence[str]) -> Dict[str, str]:
    _ensure_dir(output_root)
    out: Dict[str, str] = {}
    for sub in subdirs:
        path = os.path.join(output_root, sub)
        _ensure_dir(path)
        out[sub] = path
    return out

# =========================
# Basic graph-statistics analysis helpers
# =========================

GRAPH_STAT_METRICS = [
    "draw_rate",
    "strict_pair_rate",
    "tri_cycles",
    "quad_cycles",
    "draw_tri_cycles",
    "draw_quad_cycles",
    "bad_tri_cycles",
    "bad_quad_cycles",
    "pure_draw_triads",
    "strict_cycle_triads",
    "strict_transitive_triads",
    "mixed_triads",
    "mixed_bad_triads",
    "scc_count",
    "largest_scc_size",
    "mean_out_degree",
    "mean_in_degree",
    "mean_draw_degree",
    "max_out_degree",
    "max_in_degree",
    "max_draw_degree",
]

DEFAULT_GRAPH_CORRELATION_PAIRS = [
    ("bad_tri_cycles", "bad_quad_cycles"),
    ("draw_rate", "bad_tri_cycles"),
    ("draw_rate", "bad_quad_cycles"),
    ("draw_rate", "pure_draw_triads"),
    ("largest_scc_size", "bad_tri_cycles"),
    ("largest_scc_size", "bad_quad_cycles"),
    ("scc_count", "bad_tri_cycles"),
    ("scc_count", "bad_quad_cycles"),
]


def dataset_name_to_parts(dataset_name: str) -> Dict[str, str]:
    name = str(dataset_name)
    if name == "gpt5":
        return {"judge_name": "gpt5", "judge_display": "GPT-5", "perturb_setting": "perturb"}
    if name == "prometheus":
        return {"judge_name": "prometheus", "judge_display": "Prometheus", "perturb_setting": "perturb"}
    if name == "gpt5_no_perturb":
        return {"judge_name": "gpt5", "judge_display": "GPT-5", "perturb_setting": "no_perturb"}
    if name == "prometheus_no_perturb":
        return {"judge_name": "prometheus", "judge_display": "Prometheus", "perturb_setting": "no_perturb"}
    return {"judge_name": name, "judge_display": name, "perturb_setting": "unknown"}


def _count_draw_pairs(adj: np.ndarray) -> int:
    n = int(adj.shape[0])
    cnt = 0
    for i in range(n - 1):
        for j in range(i + 1, n):
            if adj[i, j] and adj[j, i]:
                cnt += 1
    return int(cnt)


def _count_strict_pairs(adj: np.ndarray) -> int:
    n = int(adj.shape[0])
    cnt = 0
    for i in range(n - 1):
        for j in range(i + 1, n):
            if adj[i, j] ^ adj[j, i]:
                cnt += 1
    return int(cnt)


def _compute_degree_stats(adj: np.ndarray) -> Dict[str, float]:
    n = int(adj.shape[0])
    out_degree = np.asarray(adj.sum(axis=1), dtype=np.float64)
    in_degree = np.asarray(adj.sum(axis=0), dtype=np.float64)
    draw_deg = np.zeros(n, dtype=np.float64)
    for i in range(n - 1):
        for j in range(i + 1, n):
            if adj[i, j] and adj[j, i]:
                draw_deg[i] += 1.0
                draw_deg[j] += 1.0
    return {
        "mean_out_degree": float(out_degree.mean()),
        "std_out_degree": float(out_degree.std(ddof=0)),
        "max_out_degree": float(out_degree.max()) if out_degree.size else math.nan,
        "mean_in_degree": float(in_degree.mean()),
        "std_in_degree": float(in_degree.std(ddof=0)),
        "max_in_degree": float(in_degree.max()) if in_degree.size else math.nan,
        "mean_draw_degree": float(draw_deg.mean()),
        "std_draw_degree": float(draw_deg.std(ddof=0)),
        "max_draw_degree": float(draw_deg.max()) if draw_deg.size else math.nan,
    }


def _compute_scc_stats(adj: np.ndarray) -> Dict[str, float]:
    nodes = list(range(int(adj.shape[0])))
    sccs = _tarjan_scc(nodes, adj)
    sizes = sorted((len(comp) for comp in sccs), reverse=True)
    largest = sizes[0] if sizes else 0
    return {
        "scc_count": int(len(sccs)),
        "largest_scc_size": int(largest),
        "strongly_connected_fraction": float(largest) / float(len(nodes)) if nodes else math.nan,
        "scc_sizes_desc": sizes,
    }


def _compute_triad_profile(adj: np.ndarray) -> Dict[str, int]:
    n = int(adj.shape[0])
    pure_draw_triads = 0
    strict_cycle_triads = 0
    strict_transitive_triads = 0
    mixed_triads = 0
    mixed_bad_triads = 0

    for a in range(n - 2):
        for b in range(a + 1, n - 1):
            for c in range(b + 1, n):
                sub = adj[np.ix_([a, b, c], [a, b, c])]
                draw_pairs = 0
                for x, y in ((0, 1), (0, 2), (1, 2)):
                    if sub[x, y] and sub[y, x]:
                        draw_pairs += 1
                if draw_pairs == 3:
                    pure_draw_triads += 1
                    continue
                bd = bidirectional_matrix(sub)
                bad_tri = count_tri_cycles(sub) - count_tri_cycles(bd)
                if draw_pairs == 0:
                    if bad_tri > 0:
                        strict_cycle_triads += 1
                    else:
                        strict_transitive_triads += 1
                else:
                    mixed_triads += 1
                    if bad_tri > 0:
                        mixed_bad_triads += 1

    return {
        "pure_draw_triads": int(pure_draw_triads),
        "strict_cycle_triads": int(strict_cycle_triads),
        "strict_transitive_triads": int(strict_transitive_triads),
        "mixed_triads": int(mixed_triads),
        "mixed_bad_triads": int(mixed_bad_triads),
    }


def compute_full_graph_metrics(group: GroupGraph, *, dataset_name: str) -> Dict[str, Any]:
    adj = group.adj_full
    n = int(adj.shape[0])
    pair_count = n * (n - 1) // 2
    draw_pair_count = _count_draw_pairs(adj)
    strict_pair_count = _count_strict_pairs(adj)
    arc_count = int(adj.sum())
    bd = bidirectional_matrix(adj)
    tri_cycles = count_tri_cycles(adj)
    quad_cycles = count_quad_cycles(adj)
    draw_tri_cycles = count_tri_cycles(bd)
    draw_quad_cycles = count_quad_cycles(bd)
    bad_tri_cycles = tri_cycles - draw_tri_cycles
    bad_quad_cycles = quad_cycles - draw_quad_cycles
    degree_stats = _compute_degree_stats(adj)
    scc_stats = _compute_scc_stats(adj)
    triad_profile = _compute_triad_profile(adj)
    parts = dataset_name_to_parts(dataset_name)

    row: Dict[str, Any] = {
        "record_type": "graph_metric",
        "dataset_name": dataset_name,
        "judge_name": parts["judge_name"],
        "judge_display": parts["judge_display"],
        "perturb_setting": parts["perturb_setting"],
        "category": group.category,
        "question_id": int(group.question_id),
        "graph_id": int(group.graph_id),
        "source_order": int(group.source_order),
        "source_file": group.source_file,
        "first_line": int(group.first_line),
        "n_models": int(n),
        "pair_count": int(pair_count),
        "arc_count": int(arc_count),
        "arc_density": float(arc_count) / float(n * (n - 1)) if n > 1 else math.nan,
        "draw_pair_count": int(draw_pair_count),
        "strict_pair_count": int(strict_pair_count),
        "draw_rate": float(draw_pair_count) / float(pair_count) if pair_count > 0 else math.nan,
        "strict_pair_rate": float(strict_pair_count) / float(pair_count) if pair_count > 0 else math.nan,
        "tri_cycles": int(tri_cycles),
        "quad_cycles": int(quad_cycles),
        "draw_tri_cycles": int(draw_tri_cycles),
        "draw_quad_cycles": int(draw_quad_cycles),
        "bad_tri_cycles": int(bad_tri_cycles),
        "bad_quad_cycles": int(bad_quad_cycles),
        "bad_tri_rate_per_triplet": float(bad_tri_cycles) / float(max(1, math.comb(n, 3))),
        "bad_quad_rate_per_quadruplet": float(bad_quad_cycles) / float(max(1, math.comb(n, 4))),
    }
    row.update(degree_stats)
    row.update(scc_stats)
    row.update(triad_profile)
    row.update(tie_inconsistency_diagnostics_adj(adj))
    return row


def collect_dataset_graph_metric_rows(bundle: DatasetBundle) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for category in bundle.task_order:
        for group in bundle.groups_by_category.get(category, []):
            rows.append(compute_full_graph_metrics(group, dataset_name=bundle.name))
    return rows


def _summary_from_values(values: Sequence[float]) -> Dict[str, Any]:
    arr = np.asarray([float(v) for v in values if v is not None and math.isfinite(float(v))], dtype=np.float64)
    if arr.size == 0:
        return {
            "n": 0,
            "mean": math.nan,
            "std": math.nan,
            "median": math.nan,
            "min": math.nan,
            "max": math.nan,
            "q25": math.nan,
            "q75": math.nan,
        }
    return {
        "n": int(arr.size),
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
        "median": float(np.median(arr)),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "q25": float(np.quantile(arr, 0.25)),
        "q75": float(np.quantile(arr, 0.75)),
    }


def build_category_summary_rows(graph_rows: Sequence[Mapping[str, Any]], *, metrics: Sequence[str] = GRAPH_STAT_METRICS) -> List[Dict[str, Any]]:
    grouped: Dict[Tuple[str, str], List[Mapping[str, Any]]] = defaultdict(list)
    for row in graph_rows:
        grouped[(str(row["dataset_name"]), str(row["category"]))].append(row)

    out: List[Dict[str, Any]] = []
    for (dataset_name, category), rows in sorted(grouped.items()):
        parts = dataset_name_to_parts(dataset_name)
        base: Dict[str, Any] = {
            "record_type": "category_summary",
            "dataset_name": dataset_name,
            "judge_name": parts["judge_name"],
            "judge_display": parts["judge_display"],
            "perturb_setting": parts["perturb_setting"],
            "category": category,
            "graph_count": int(len(rows)),
        }
        for metric in metrics:
            stats_pack = _summary_from_values([float(r[metric]) for r in rows])
            for key, value in stats_pack.items():
                base[f"{metric}_{key}"] = value
        out.append(base)

    # overall summary by dataset
    overall_grouped: Dict[str, List[Mapping[str, Any]]] = defaultdict(list)
    for row in graph_rows:
        overall_grouped[str(row["dataset_name"])].append(row)
    for dataset_name, rows in sorted(overall_grouped.items()):
        parts = dataset_name_to_parts(dataset_name)
        base = {
            "record_type": "category_summary",
            "dataset_name": dataset_name,
            "judge_name": parts["judge_name"],
            "judge_display": parts["judge_display"],
            "perturb_setting": parts["perturb_setting"],
            "category": "__overall__",
            "graph_count": int(len(rows)),
        }
        for metric in metrics:
            stats_pack = _summary_from_values([float(r[metric]) for r in rows])
            for key, value in stats_pack.items():
                base[f"{metric}_{key}"] = value
        out.append(base)

    return out


def _safe_corr_stats(x: Sequence[float], y: Sequence[float]) -> Dict[str, Any]:
    xs = np.asarray(list(x), dtype=np.float64)
    ys = np.asarray(list(y), dtype=np.float64)
    finite = np.isfinite(xs) & np.isfinite(ys)
    xs = xs[finite]
    ys = ys[finite]
    if xs.size < 3:
        return {
            "n": int(xs.size),
            "pearson_r": math.nan,
            "pearson_pvalue": math.nan,
            "spearman_rho": math.nan,
            "spearman_pvalue": math.nan,
        }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pearson = stats.pearsonr(xs, ys)
        spearman = stats.spearmanr(xs, ys)
    return {
        "n": int(xs.size),
        "pearson_r": float(pearson.statistic) if np.isfinite(pearson.statistic) else math.nan,
        "pearson_pvalue": float(pearson.pvalue) if np.isfinite(pearson.pvalue) else math.nan,
        "spearman_rho": float(spearman.statistic) if np.isfinite(spearman.statistic) else math.nan,
        "spearman_pvalue": float(spearman.pvalue) if np.isfinite(spearman.pvalue) else math.nan,
    }


def build_graph_correlation_rows(graph_rows: Sequence[Mapping[str, Any]], *, metric_pairs: Sequence[Tuple[str, str]] = DEFAULT_GRAPH_CORRELATION_PAIRS) -> List[Dict[str, Any]]:
    grouped: Dict[Tuple[str, str], List[Mapping[str, Any]]] = defaultdict(list)
    for row in graph_rows:
        grouped[(str(row["dataset_name"]), str(row["category"]))].append(row)

    out: List[Dict[str, Any]] = []
    for (dataset_name, category), rows in sorted(grouped.items()):
        parts = dataset_name_to_parts(dataset_name)
        for metric_x, metric_y in metric_pairs:
            corr = _safe_corr_stats([float(r[metric_x]) for r in rows], [float(r[metric_y]) for r in rows])
            out.append({
                "record_type": "correlation",
                "scope": "dataset_category",
                "dataset_name": dataset_name,
                "judge_name": parts["judge_name"],
                "judge_display": parts["judge_display"],
                "perturb_setting": parts["perturb_setting"],
                "category": category,
                "metric_x": metric_x,
                "metric_y": metric_y,
                **corr,
            })

    overall_grouped: Dict[str, List[Mapping[str, Any]]] = defaultdict(list)
    for row in graph_rows:
        overall_grouped[str(row["dataset_name"])].append(row)
    for dataset_name, rows in sorted(overall_grouped.items()):
        parts = dataset_name_to_parts(dataset_name)
        for metric_x, metric_y in metric_pairs:
            corr = _safe_corr_stats([float(r[metric_x]) for r in rows], [float(r[metric_y]) for r in rows])
            out.append({
                "record_type": "correlation",
                "scope": "dataset_overall",
                "dataset_name": dataset_name,
                "judge_name": parts["judge_name"],
                "judge_display": parts["judge_display"],
                "perturb_setting": parts["perturb_setting"],
                "category": "__overall__",
                "metric_x": metric_x,
                "metric_y": metric_y,
                **corr,
            })

    return out


def _match_graph_rows(rows_a: Sequence[Mapping[str, Any]], rows_b: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    map_a = {(str(r["category"]), int(r["question_id"]), int(r["graph_id"])): r for r in rows_a}
    map_b = {(str(r["category"]), int(r["question_id"]), int(r["graph_id"])): r for r in rows_b}
    keys = sorted(set(map_a.keys()) & set(map_b.keys()))
    return {"rows_a": map_a, "rows_b": map_b, "matched_keys": keys}


def _paired_test_stats(deltas: Sequence[float]) -> Dict[str, Any]:
    arr = np.asarray([float(v) for v in deltas if v is not None and math.isfinite(float(v))], dtype=np.float64)
    if arr.size == 0:
        return {
            "n": 0,
            "mean_delta": math.nan,
            "median_delta": math.nan,
            "std_delta": math.nan,
            "positive_count": 0,
            "negative_count": 0,
            "zero_count": 0,
            "paired_t_pvalue": math.nan,
            "wilcoxon_pvalue": math.nan,
            "sign_test_pvalue": math.nan,
        }
    positive_count = int(np.sum(arr > 0))
    negative_count = int(np.sum(arr < 0))
    zero_count = int(np.sum(arr == 0))
    t_p = math.nan
    w_p = math.nan
    sign_p = math.nan
    if arr.size >= 2:
        try:
            t_res = stats.ttest_1samp(arr, popmean=0.0, alternative="two-sided")
            t_p = float(t_res.pvalue) if np.isfinite(t_res.pvalue) else math.nan
        except Exception:
            t_p = math.nan
    nz = positive_count + negative_count
    if nz > 0:
        try:
            sign_p = float(stats.binomtest(positive_count, nz, p=0.5, alternative="two-sided").pvalue)
        except Exception:
            sign_p = math.nan
    if arr.size >= 1 and np.any(arr != 0):
        try:
            w_p = float(stats.wilcoxon(arr).pvalue)
        except Exception:
            w_p = math.nan
    return {
        "n": int(arr.size),
        "mean_delta": float(arr.mean()),
        "median_delta": float(np.median(arr)),
        "std_delta": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
        "positive_count": positive_count,
        "negative_count": negative_count,
        "zero_count": zero_count,
        "paired_t_pvalue": t_p,
        "wilcoxon_pvalue": w_p,
        "sign_test_pvalue": sign_p,
    }


def build_paired_comparison_rows(
    graph_rows: Sequence[Mapping[str, Any]],
    *,
    dataset_pairs: Sequence[Tuple[str, str, str]],
    metrics: Sequence[str] = GRAPH_STAT_METRICS,
) -> List[Dict[str, Any]]:
    rows_by_dataset: Dict[str, List[Mapping[str, Any]]] = defaultdict(list)
    for row in graph_rows:
        rows_by_dataset[str(row["dataset_name"])].append(row)

    out: List[Dict[str, Any]] = []

    for dataset_a, dataset_b, comparison_name in dataset_pairs:
        match_pack = _match_graph_rows(rows_by_dataset.get(dataset_a, []), rows_by_dataset.get(dataset_b, []))
        rows_a = match_pack["rows_a"]
        rows_b = match_pack["rows_b"]
        matched_keys = match_pack["matched_keys"]

        # overview
        out.append({
            "record_type": "paired_overview",
            "comparison_name": comparison_name,
            "dataset_a": dataset_a,
            "dataset_b": dataset_b,
            "matched_graph_count": int(len(matched_keys)),
        })

        categories = sorted(set(k[0] for k in matched_keys))
        categories.append("__overall__")

        for category in categories:
            if category == "__overall__":
                keys = matched_keys
            else:
                keys = [k for k in matched_keys if k[0] == category]
            if not keys:
                continue
            for metric in metrics:
                vals_a = [float(rows_a[k][metric]) for k in keys]
                vals_b = [float(rows_b[k][metric]) for k in keys]
                deltas = [a - b for a, b in zip(vals_a, vals_b)]
                corr = _safe_corr_stats(vals_a, vals_b)
                tests = _paired_test_stats(deltas)
                out.append({
                    "record_type": "paired_comparison",
                    "comparison_name": comparison_name,
                    "dataset_a": dataset_a,
                    "dataset_b": dataset_b,
                    "category": category,
                    "metric": metric,
                    "mean_a": float(np.mean(vals_a)),
                    "mean_b": float(np.mean(vals_b)),
                    "median_a": float(np.median(vals_a)),
                    "median_b": float(np.median(vals_b)),
                    "spearman_rho_between_datasets": corr["spearman_rho"],
                    "pearson_r_between_datasets": corr["pearson_r"],
                    **tests,
                })
    return out


def build_full_graph_stat_report_rows(
    bundles: Mapping[str, DatasetBundle],
    *,
    dataset_pairs: Optional[Sequence[Tuple[str, str, str]]] = None,
) -> Dict[str, List[Dict[str, Any]]]:
    graph_rows: List[Dict[str, Any]] = []
    for bundle in bundles.values():
        graph_rows.extend(collect_dataset_graph_metric_rows(bundle))
    category_summary_rows = build_category_summary_rows(graph_rows)
    correlation_rows = build_graph_correlation_rows(graph_rows)
    if dataset_pairs is None:
        dataset_pairs = [
            ("gpt5", "gpt5_no_perturb", "gpt5_perturb_vs_no_perturb"),
            ("prometheus", "prometheus_no_perturb", "prometheus_perturb_vs_no_perturb"),
            ("gpt5", "prometheus", "gpt5_vs_prometheus_perturb"),
            ("gpt5_no_perturb", "prometheus_no_perturb", "gpt5_vs_prometheus_no_perturb"),
        ]
    paired_rows = build_paired_comparison_rows(graph_rows, dataset_pairs=dataset_pairs)
    full_rows: List[Dict[str, Any]] = []
    full_rows.extend(graph_rows)
    full_rows.extend(category_summary_rows)
    full_rows.extend(correlation_rows)
    full_rows.extend(paired_rows)
    return {
        "graph_rows": graph_rows,
        "category_summary_rows": category_summary_rows,
        "correlation_rows": correlation_rows,
        "paired_rows": paired_rows,
        "full_rows": full_rows,
    }


def plot_category_metric_bars(summary_rows: Sequence[Mapping[str, Any]], *, metric: str, title: str, out_base: str) -> None:
    rows = [r for r in summary_rows if str(r.get("record_type")) == "category_summary" and str(r.get("category")) != "__overall__"]
    datasets = ["gpt5", "prometheus", "gpt5_no_perturb", "prometheus_no_perturb"]
    rows = [r for r in rows if str(r["dataset_name"]) in datasets]
    if not rows:
        fig, ax = plt.subplots(figsize=(8.5, 4.8))
        ax.text(0.5, 0.5, "No summary rows", transform=ax.transAxes, ha="center", va="center")
        _apply_axes_style(ax, title=title, xlabel="Category", ylabel=metric)
        fig.tight_layout()
        _save_figure(fig, out_base)
        return

    categories = list(TASK_ORDER)
    x = np.arange(len(categories), dtype=float)
    width = 0.18
    offsets = np.linspace(-1.5 * width, 1.5 * width, num=len(datasets))
    colors = {
        "gpt5": "#1F77B4",
        "prometheus": "#D62728",
        "gpt5_no_perturb": "#2CA02C",
        "prometheus_no_perturb": "#9467BD",
    }

    fig, ax = plt.subplots(figsize=(11.5, 5.4))
    all_values: List[float] = []
    for idx, dataset_name in enumerate(datasets):
        vals = []
        errs = []
        for category in categories:
            row = next((r for r in rows if str(r["dataset_name"]) == dataset_name and str(r["category"]) == category), None)
            mean_key = f"{metric}_mean"
            std_key = f"{metric}_std"
            vals.append(float(row[mean_key]) if row else math.nan)
            errs.append(float(row[std_key]) if row else math.nan)
        vals_arr = np.asarray(vals, dtype=np.float64)
        ax.bar(x + offsets[idx], vals_arr, width=width, label=JUDGE_DISPLAY.get(dataset_name, dataset_name), color=colors.get(dataset_name, "#888888"), alpha=0.88)
        finite = np.isfinite(vals_arr)
        all_values.extend(vals_arr[finite].tolist())
    _apply_axes_style(
        ax,
        title=title,
        xlabel="Category",
        ylabel=metric,
        y_lim=compute_adaptive_ylim(all_values, pad=0.08, clamp_zero=True) if all_values else (0.0, 1.0),
    )
    ax.set_xticks(x)
    ax.set_xticklabels([TASK_DISPLAY_LABELS[c] for c in categories], rotation=35, ha="right")
    ax.legend(loc="best", frameon=True)
    fig.tight_layout()
    _save_figure(fig, out_base)


def plot_paired_delta_bars(paired_rows: Sequence[Mapping[str, Any]], *, comparison_name: str, metric: str, title: str, out_base: str) -> None:
    rows = [
        r for r in paired_rows
        if str(r.get("record_type")) == "paired_comparison"
        and str(r.get("comparison_name")) == comparison_name
        and str(r.get("metric")) == metric
        and str(r.get("category")) != "__overall__"
    ]
    categories = list(TASK_ORDER)
    vals = []
    for category in categories:
        row = next((r for r in rows if str(r["category"]) == category), None)
        vals.append(float(row["mean_delta"]) if row else math.nan)

    fig, ax = plt.subplots(figsize=(10.2, 4.8))
    x = np.arange(len(categories), dtype=float)
    vals_arr = np.asarray(vals, dtype=np.float64)
    ax.bar(x, vals_arr, width=0.68, alpha=0.88)
    ax.axhline(0.0, color="#777777", linestyle="--", linewidth=0.9)
    finite = vals_arr[np.isfinite(vals_arr)]
    _apply_axes_style(
        ax,
        title=title,
        xlabel="Category",
        ylabel=f"mean delta ({metric})",
        y_lim=compute_adaptive_ylim(finite.tolist(), pad=0.10, clamp_zero=False) if finite.size else (-1.0, 1.0),
    )
    ax.set_xticks(x)
    ax.set_xticklabels([TASK_DISPLAY_LABELS[c] for c in categories], rotation=35, ha="right")
    fig.tight_layout()
    _save_figure(fig, out_base)

def write_graph_stat_report_files(output_root: str, report_rows: Mapping[str, Sequence[Mapping[str, Any]]]) -> Dict[str, str]:
    report_dir = os.path.join(output_root, "reports")
    _ensure_dir(report_dir)
    paths = {
        "graph_rows": os.path.join(report_dir, "graph_level_metrics.jsonl"),
        "category_summary_rows": os.path.join(report_dir, "category_summary.jsonl"),
        "correlation_rows": os.path.join(report_dir, "correlation_summary.jsonl"),
        "paired_rows": os.path.join(report_dir, "paired_comparisons.jsonl"),
        "full_rows": os.path.join(report_dir, "full_report.jsonl"),
    }
    for key, path in paths.items():
        _write_jsonl(path, report_rows[key])
    manifest = {
        "report_type": "basic_graph_statistics",
        "row_counts": {key: int(len(report_rows[key])) for key in report_rows},
        "paths": paths,
        "metrics": list(GRAPH_STAT_METRICS),
        "correlation_pairs": list(DEFAULT_GRAPH_CORRELATION_PAIRS),
    }
    _write_json(os.path.join(report_dir, "manifest.json"), manifest)
    return paths


# =========================
# open_code plotting / labeling overrides
# =========================

DEFAULT_GOLDEN_SOURCE_MODE = "embedded"
GLOBAL_DISTANCE_YLIM: Optional[Tuple[float, float]] = None
GLOBAL_CORRELATION_YLIM: Optional[Tuple[float, float]] = None

PAPER_DISTANCE_LABELS: Dict[str, str] = {
    "kendall_tau_norm": r"$d_{\tau}$ (Kendall)",
    "spearman_footrule_norm": r"$d_{F}$ (Footrule)",
    "spearman_rho_dist": r"$d_{\rho}$ (Spearman $\rho$)",
    "chebyshev_norm": r"$d_{\infty}$ (Chebyshev)",
}
PAPER_DISTANCE_YLABELS: Dict[str, str] = {
    "Kendall tau": r"Normalized Kendall $\tau$ distance",
    "Spearman footrule": r"Normalized Spearman footrule distance",
    "Spearman rho distance": r"Normalized Spearman $\rho$ distance",
    r"Normalized Spearman $\rho$ distance": r"Normalized Spearman $\rho$ distance",
    "Chebyshev": r"Normalized Chebyshev distance",
    "Normalized distance to golden ranking": r"Normalized distance to the reference ranking",
    "Normalized distance to the reference ranking": r"Normalized distance to the reference ranking",
}
PAPER_JUDGE_LABELS: Dict[str, str] = {
    "gpt5": "GPT-5",
    "prometheus": "Prometheus",
    "gpt5_no_perturb": "GPT-5 (sampling only)",
    "prometheus_no_perturb": "Prometheus (sampling only)",
}
GRAPHSTAT_DATASET_LABELS: Dict[str, str] = {
    "gpt5": "GPT-5\n+ perturbation",
    "prometheus": "Prometheus\n+ perturbation",
    "gpt5_no_perturb": "GPT-5\n+ sampling",
    "prometheus_no_perturb": "Prometheus\n+ sampling",
}
PAPER_BAR_METHOD_LABELS: Dict[str, str] = dict(BAR_METHOD_LABELS)
PAPER_METRIC_LABELS: Dict[str, str] = {
    "bad_tri_cycles": r"$C_{3}^{\mathrm{bad}}$",
    "bad_quad_cycles": r"$C_{4}^{\mathrm{bad}}$",
    "draw_rate": "Draw rate",
    "largest_scc_size": "Largest SCC size",
}

BAR_METHOD_HATCHES: Dict[str, str] = {
    "ours": "",
    "no_truncation": "//",
    "score_of_win": "\\",
    "single_prompt": "xx",
    "random_m25_mean10": "..",
    "no_prompt_perturb": "++",
}
DATASET_PLOT_STYLES: Dict[str, Dict[str, Any]] = {
    "gpt5": {"color": "#1F77B4", "marker": "o", "linestyle": "-"},
    "prometheus": {"color": "#D62728", "marker": "s", "linestyle": "--"},
    "gpt5_no_perturb": {"color": "#2CA02C", "marker": "^", "linestyle": "-."},
    "prometheus_no_perturb": {"color": "#9467BD", "marker": "D", "linestyle": ":"},
}
DISTANCE_CURVE_STYLES: Dict[str, Dict[str, Any]] = {
    "kendall_tau_norm": {"color": "#1F77B4", "marker": "o", "linestyle": "-"},
    "spearman_footrule_norm": {"color": "#FF7F0E", "marker": "s", "linestyle": "--"},
    "spearman_rho_dist": {"color": "#2CA02C", "marker": "^", "linestyle": "-."},
    "chebyshev_norm": {"color": "#9467BD", "marker": "D", "linestyle": ":"},
}
GRAPHSTAT_DATASET_STYLES: Dict[str, Dict[str, Any]] = {
    "gpt5": {"color": "#1F77B4", "hatch": ""},
    "prometheus": {"color": "#D62728", "hatch": "//"},
    "gpt5_no_perturb": {"color": "#2CA02C", "hatch": "\\"},
    "prometheus_no_perturb": {"color": "#9467BD", "hatch": "xx"},
}

def judge_paper_label(name: str) -> str:
    return PAPER_JUDGE_LABELS.get(str(name), JUDGE_DISPLAY.get(str(name), str(name)))

def distance_paper_label(key: str) -> str:
    return PAPER_DISTANCE_LABELS.get(str(key), DISTANCE_LABELS.get(str(key), str(key)))

def pretty_distance_ylabel(text: str) -> str:
    return PAPER_DISTANCE_YLABELS.get(str(text), str(text))

def metric_paper_label(metric: str) -> str:
    return PAPER_METRIC_LABELS.get(str(metric), str(metric))

def bar_method_paper_label(key: str) -> str:
    return PAPER_BAR_METHOD_LABELS.get(str(key), str(key))

def truncate_metric_paper_label(metric: str, mu: Optional[float] = None) -> str:
    metric = str(metric)
    if metric == "bad_tri":
        return r"$C_{3}^{\mathrm{bad}}$"
    if metric == "bad_quad":
        return r"$C_{4}^{\mathrm{bad}}$"
    if metric == "bad_34":
        if mu is None:
            return r"$C_{3}^{\mathrm{bad}} + \mu C_{4}^{\mathrm{bad}}$"
        mu_val = float(mu)
        if abs(mu_val - 1.0) <= 1e-12:
            return r"$C_{3}^{\mathrm{bad}} + C_{4}^{\mathrm{bad}}$"
        return rf"$C_{{3}}^{{\mathrm{{bad}}}} + {mu_val:g} C_{{4}}^{{\mathrm{{bad}}}}$"
    return str(metric)

def paper_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Serif",
        "mathtext.fontset": "stix",
        "font.size": 16.0,
        "axes.titlesize": 18.5,
        "axes.labelsize": 16.8,
        "xtick.labelsize": 14.5,
        "ytick.labelsize": 14.8,
        "legend.fontsize": 16.5,
        "figure.dpi": 170,
        "savefig.dpi": 320,
        "axes.linewidth": 0.9,
        "grid.alpha": 0.20,
        "grid.linewidth": 0.55,
        "grid.linestyle": "-",
        "legend.handlelength": 2.0,
        "legend.handletextpad": 0.55,
        "legend.columnspacing": 0.95,
        "legend.labelspacing": 0.35,
        "legend.borderpad": 0.35,
        "axes.titlepad": 9.0,
        "hatch.linewidth": 0.9,
    })

def legend_kwargs(layout: str = "wide", *, ncol: Optional[int] = None) -> Dict[str, Any]:
    base = {
        "frameon": True,
        "fancybox": False,
        "framealpha": 0.96,
        "facecolor": "white",
        "edgecolor": "#BDBDBD",
        "handlelength": 2.0,
        "handletextpad": 0.55,
        "columnspacing": 0.95,
        "labelspacing": 0.35,
        "borderpad": 0.35,
        "borderaxespad": 0.25,
    }
    layouts = {
        "wide": {"loc": "upper center", "bbox_to_anchor": (0.5, 1.02), "ncol": 2, "fontsize": 16.0},
        "wide4": {"loc": "upper center", "bbox_to_anchor": (0.5, 1.04), "ncol": 2, "fontsize": 16.8},
        "half": {"loc": "upper center", "bbox_to_anchor": (0.5, 1.05), "ncol": 2, "fontsize": 16.8},
        "half4": {"loc": "upper center", "bbox_to_anchor": (0.5, 1.08), "ncol": 2, "fontsize": 17.2},
        "bar8": {"loc": "upper center", "bbox_to_anchor": (0.5, 0.93), "ncol": 3, "fontsize": 16.4, "handlelength": 1.55},
        "bar4": {"loc": "upper center", "bbox_to_anchor": (0.5, 0.98), "ncol": 2, "fontsize": 16.8, "handlelength": 1.55},
        "paired": {"loc": "upper center", "bbox_to_anchor": (0.5, 1.05), "ncol": 2, "fontsize": 16.5},
    }
    out = dict(base)
    out.update(layouts.get(str(layout), layouts["wide"]))
    if ncol is not None:
        out["ncol"] = int(ncol)
    return out

def _line_legend_entries(count: int, *, half_width: bool = False) -> Dict[str, Any]:
    if count <= 2:
        return legend_kwargs("half" if half_width else "wide", ncol=max(1, count))
    return legend_kwargs("half4" if half_width else "wide4", ncol=2)

def _compact_line_title(title: str) -> str:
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

def _apply_top_title_and_legend(fig: plt.Figure, ax: plt.Axes, *, title: str, ylabel: str, handle_count: int, half_width: bool) -> None:
    title_text = _compact_line_title(title)
    fig.suptitle(title_text, y=0.982, fontsize=18.8 if half_width else 19.6)
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        legend_cfg = dict(_line_legend_entries(handle_count, half_width=half_width))
        legend_cfg["loc"] = "upper center"
        legend_cfg["bbox_to_anchor"] = (0.5, 0.945 if half_width else 0.948)
        fig.legend(handles, labels, **legend_cfg)
    ylabel_text = pretty_distance_ylabel(ylabel)
    left = 0.175 if len(ylabel_text) >= 34 else 0.155
    top = 0.82 if half_width else 0.835
    fig.subplots_adjust(left=left, right=0.985, bottom=0.14, top=top)

def _normalize_ylim_override(value: Any) -> Optional[Tuple[float, float]]:
    if value in (None, "", (), []):
        return None
    if isinstance(value, (list, tuple)) and len(value) == 2:
        lo = float(value[0])
        hi = float(value[1])
        if not math.isfinite(lo) or not math.isfinite(hi) or hi <= lo:
            raise ValueError(f"Invalid y-limit override: {value!r}")
        return (lo, hi)
    raise ValueError(f"y-limit override must be empty/None or a (lo, hi) pair, got {value!r}")

def resolve_distance_ylim(values: Sequence[float], *, pad: float = 0.06, clamp_zero: bool = True, override: Any = None) -> Tuple[float, float]:
    ylim = _normalize_ylim_override(override)
    if ylim is not None:
        return ylim
    ylim = _normalize_ylim_override(GLOBAL_DISTANCE_YLIM)
    if ylim is not None:
        return ylim
    return compute_adaptive_ylim(values, pad=pad, clamp_zero=clamp_zero)

def resolve_correlation_ylim(values: Sequence[float], *, pad: float = 0.08, override: Any = None) -> Tuple[float, float]:
    ylim = _normalize_ylim_override(override)
    if ylim is not None:
        return ylim
    ylim = _normalize_ylim_override(GLOBAL_CORRELATION_YLIM)
    if ylim is not None:
        return ylim
    y_lim = compute_adaptive_ylim(values, pad=pad, clamp_zero=False)
    return (max(-1.0, y_lim[0]), min(1.0, y_lim[1]))

def _apply_axes_style(ax: plt.Axes, *, title: str, xlabel: str, ylabel: str, y_lim: Optional[Tuple[float, float]] = None) -> None:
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

def canonicalize_model_name(name: Any) -> str:
    text = str(name).strip()
    return MODEL_NAME_ALIASES.get(text, MODEL_NAME_ALIASES.get(text.lower(), text))

def parse_record(obj: Dict[str, Any], *, fallback_category: str, source_file: str, source_line: int, group_id_mode: str) -> Optional[PairwiseRecord]:
    try:
        qid = int(obj.get("question_id", 1))
        gid = _choose_group_id(obj, group_id_mode)
        category = str(obj.get("category", fallback_category) or fallback_category).strip().lower() or fallback_category
        model_a = canonicalize_model_name(obj["model_a"])
        model_b = canonicalize_model_name(obj["model_b"])
        win_raw = str(obj["model_win"])
        model_win = win_raw if _normalize_draw_label(win_raw) in DRAW_LABELS else canonicalize_model_name(win_raw)
        return PairwiseRecord(
            question_id=qid,
            graph_id=gid,
            category=category,
            model_a=model_a,
            model_b=model_b,
            model_win=model_win,
            answer_a=obj.get("answer_a"),
            answer_b=obj.get("answer_b"),
            source_file=source_file,
            source_line=source_line,
        )
    except Exception:
        return None

def _build_rank_vector_from_ratings(task: str, category_blob: Mapping[str, Any], models: Sequence[str]) -> Tuple[List[int], List[Dict[str, Any]]]:
    rows: List[Dict[str, Any]] = []
    model_to_idx = {m: i for i, m in enumerate(models)}
    for local_name in models:
        candidates = ARENA_MODEL_SLUG_CANDIDATES_BY_LOCAL_NAME.get(local_name, [local_name.lower()])
        slug = next((cand for cand in candidates if cand in category_blob), None)
        if slug is None:
            raise KeyError(f"Arena category={task} missing any slug in {candidates!r} for model={local_name}")
        entry = category_blob[slug]
        rows.append({
            "local_model_name": local_name,
            "arena_slug": slug,
            "rating": float(entry["rating"]),
            "rating_q025": entry.get("rating_q025"),
            "rating_q975": entry.get("rating_q975"),
        })
    sorted_rows = sorted(rows, key=lambda row: (-float(row["rating"]), str(row["local_model_name"]).lower()))
    rank_vec = [0] * len(models)
    for pos, row in enumerate(sorted_rows, 1):
        rank_vec[model_to_idx[row["local_model_name"]]] = pos
    validate_rank_vector(rank_vec, len(models), f"golden_{task}")
    return rank_vec, sorted_rows

def load_golden_sorts(*, mode: str = DEFAULT_GOLDEN_SOURCE_MODE, local_json_path: Optional[str] = None, cache_path: Optional[str] = None, models: Sequence[str] = MODELS) -> Tuple[Dict[str, List[int]], Dict[str, Any]]:
    cache_path = cache_path or DEFAULT_ARENA_CACHE_JSON
    mode = str(mode).strip().lower()
    data = None
    notes: List[str] = []
    source = None
    if mode == "embedded":
        source = "embedded_frozen_20"
    elif mode == "local_json":
        if not local_json_path:
            raise ValueError("--arena-local-json is required when mode=local_json")
        data = _load_json_file(local_json_path)
        source = f"local_json:{local_json_path}"
    elif mode == "official_auto":
        if local_json_path and os.path.exists(local_json_path):
            try:
                data = _load_json_file(local_json_path)
                source = f"local_json:{local_json_path}"
            except Exception as exc:
                notes.append(f"failed_local_json={exc!r}")
        if data is None and os.path.exists(cache_path):
            try:
                data = _load_json_file(cache_path)
                source = f"cache:{cache_path}"
            except Exception as exc:
                notes.append(f"failed_cache={exc!r}")
        if data is None:
            try:
                data = _download_json(ARENA_LEADERBOARD_JSON_URL, timeout=30)
                source = "download:official"
                _write_json(cache_path, data)
            except Exception as exc:
                notes.append(f"failed_download={exc!r}")
        if data is None:
            source = "embedded_frozen_20"
            notes.append("fell_back_to_embedded")
    else:
        raise ValueError(f"Unsupported golden source mode: {mode}")

    mapping_report: Dict[str, Any] = {
        "source": source,
        "notes": notes,
        "official_json_url": ARENA_LEADERBOARD_JSON_URL,
        "active_models": list(models),
        "tasks": {},
    }
    if data is None:
        golden = {cat: list(FROZEN_GOLDEN_SORTS[cat]) for cat in TASK_ORDER}
        for cat in TASK_ORDER:
            meta = ARENA_TASK_MAPPING[cat]
            mapping_report["tasks"][cat] = {
                "task": cat,
                "arena_key": meta.arena_key,
                "leaderboard_name": meta.leaderboard_name,
                "exact": bool(meta.exact),
                "page_url": meta.page_url,
                "used_embedded_frozen_sort": True,
                "golden_sort": list(golden[cat]),
            }
        return golden, mapping_report

    try:
        golden: Dict[str, List[int]] = {}
        for cat in TASK_ORDER:
            meta = ARENA_TASK_MAPPING[cat]
            if meta.arena_key not in data:
                raise KeyError(f"Official Arena JSON missing category key={meta.arena_key}")
            rank_vec, rating_rows = _build_rank_vector_from_ratings(cat, data[meta.arena_key], models)
            golden[cat] = rank_vec
            mapping_report["tasks"][cat] = {
                "task": cat,
                "arena_key": meta.arena_key,
                "leaderboard_name": meta.leaderboard_name,
                "exact": bool(meta.exact),
                "page_url": meta.page_url,
                "used_embedded_frozen_sort": False,
                "golden_sort": list(rank_vec),
                "ratings_desc": rating_rows,
            }
        return golden, mapping_report
    except Exception as exc:
        if mode == "local_json":
            raise
        notes.append(f"arena_mapping_fallback={exc!r}")
        mapping_report["source"] = "embedded_frozen_20"
        golden = {cat: list(FROZEN_GOLDEN_SORTS[cat]) for cat in TASK_ORDER}
        for cat in TASK_ORDER:
            meta = ARENA_TASK_MAPPING[cat]
            mapping_report["tasks"][cat] = {
                "task": cat,
                "arena_key": meta.arena_key,
                "leaderboard_name": meta.leaderboard_name,
                "exact": bool(meta.exact),
                "page_url": meta.page_url,
                "used_embedded_frozen_sort": True,
                "golden_sort": list(golden[cat]),
            }
        return golden, mapping_report

def load_default_bundles(*, gpt5_input_dir: str = RAW_INPUT_DIR_GPT5, prometheus_input_dir: str = RAW_INPUT_DIR_PROMETHEUS, gpt5_no_perturb_input_dir: str = RAW_INPUT_DIR_NO_PERTURB_GPT5, prometheus_no_perturb_input_dir: str = RAW_INPUT_DIR_NO_PERTURB_PROMETHEUS, group_id_mode: str = "legacy", audit_examples: int = 3) -> Dict[str, DatasetBundle]:
    return {
        "gpt5": load_dataset_bundle("gpt5", gpt5_input_dir, allow_missing_category_files=False, group_id_mode=group_id_mode, audit_examples=int(audit_examples)),
        "prometheus": load_dataset_bundle("prometheus", prometheus_input_dir, allow_missing_category_files=False, group_id_mode=group_id_mode, audit_examples=int(audit_examples)),
        "gpt5_no_perturb": load_dataset_bundle("gpt5_no_perturb", gpt5_no_perturb_input_dir, allow_missing_category_files=True, group_id_mode=group_id_mode, audit_examples=int(audit_examples)),
        "prometheus_no_perturb": load_dataset_bundle("prometheus_no_perturb", prometheus_no_perturb_input_dir, allow_missing_category_files=True, group_id_mode=group_id_mode, audit_examples=int(audit_examples)),
    }

def _line_plot_kwargs(key: str) -> Dict[str, Any]:
    style = DATASET_PLOT_STYLES.get(key, {"color": None, "marker": "o", "linestyle": "-"})
    return {
        "color": style.get("color"),
        "linestyle": style.get("linestyle", "-"),
        "marker": style.get("marker", "o"),
        "markersize": 4.8,
        "markerfacecolor": "white",
        "markeredgecolor": style.get("color"),
        "markeredgewidth": 1.0,
    }

def _distance_plot_kwargs(key: str) -> Dict[str, Any]:
    style = DISTANCE_CURVE_STYLES.get(key, {"color": None, "marker": "o", "linestyle": "-"})
    return {
        "color": style.get("color"),
        "linestyle": style.get("linestyle", "-"),
        "marker": style.get("marker", "o"),
        "markersize": 4.4,
        "markerfacecolor": "white",
        "markeredgecolor": style.get("color"),
        "markeredgewidth": 1.0,
    }

def plot_keepm_overall(records_by_judge: Mapping[str, Sequence[Mapping[str, Any]]], *, title: str, out_base: str, ylabel: str = PRIMARY_DISTANCE_LABEL) -> None:
    fig, ax = plt.subplots(figsize=(9.4, 5.45))
    all_values: List[float] = []
    label_count = 0
    for judge_name, records in records_by_judge.items():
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
        style = _line_plot_kwargs(judge_name)
        ax.plot(x, y, linewidth=2.25, label=judge_paper_label(judge_name), **style)
        if np.isfinite(lo).all() and np.isfinite(hi).all():
            ax.fill_between(x, lo, hi, alpha=0.12, color=style.get("color"))
        all_values.extend(y.tolist())
        all_values.extend(lo.tolist())
        all_values.extend(hi.tolist())
        label_count += 1
    if not all_values:
        ax.text(0.5, 0.5, "No valid curves to draw", transform=ax.transAxes, ha="center", va="center")
        _apply_axes_style(ax, title="", xlabel=r"Retained graphs, $K$", ylabel=pretty_distance_ylabel(ylabel), y_lim=(0.0, 1.0))
    else:
        _apply_axes_style(ax, title="", xlabel=r"Retained graphs, $K$", ylabel=pretty_distance_ylabel(ylabel), y_lim=resolve_distance_ylim(all_values, pad=0.06, clamp_zero=True))
        ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    _apply_top_title_and_legend(fig, ax, title=title, ylabel=ylabel, handle_count=label_count, half_width=False)
    _save_figure(fig, out_base)

def plot_keepm_category(category: str, records_by_judge: Mapping[str, Sequence[Mapping[str, Any]]], *, title: str, out_base: str, ylabel: str = PRIMARY_DISTANCE_LABEL) -> None:
    fig, ax = plt.subplots(figsize=(8.7, 5.0))
    all_values: List[float] = []
    label_count = 0
    for judge_name, records in records_by_judge.items():
        finite_rows = [r for r in records if math.isfinite(float(r["mean"]))]
        if not finite_rows:
            continue
        x = np.asarray([float(r["m"]) for r in finite_rows], dtype=np.float64)
        y = np.asarray([float(r["mean"]) for r in finite_rows], dtype=np.float64)
        style = _line_plot_kwargs(judge_name)
        ax.plot(x, y, linewidth=2.1, label=judge_paper_label(judge_name), **style)
        all_values.extend(y.tolist())
        label_count += 1
    if not all_values:
        ax.text(0.5, 0.5, "No valid curves to draw", transform=ax.transAxes, ha="center", va="center")
        _apply_axes_style(ax, title="", xlabel=r"Retained graphs, $K$", ylabel=pretty_distance_ylabel(ylabel), y_lim=(0.0, 1.0))
    else:
        _apply_axes_style(ax, title="", xlabel=r"Retained graphs, $K$", ylabel=pretty_distance_ylabel(ylabel), y_lim=resolve_distance_ylim(all_values, pad=0.06, clamp_zero=True))
        ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    _apply_top_title_and_legend(fig, ax, title=title, ylabel=ylabel, handle_count=label_count, half_width=True)
    _save_figure(fig, out_base)

def plot_mu_correlation_overall(records_by_judge: Mapping[str, Sequence[Mapping[str, Any]]], *, title: str, out_base: str) -> None:
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    all_values: List[float] = []
    label_count = 0
    for judge_name, records in records_by_judge.items():
        if not records:
            continue
        x = np.asarray([float(r["mu"]) for r in records], dtype=np.float64)
        y = np.asarray([float(r["rho"]) for r in records], dtype=np.float64)
        lo = np.asarray([float(r["ci_low"]) for r in records], dtype=np.float64)
        hi = np.asarray([float(r["ci_high"]) for r in records], dtype=np.float64)
        finite = np.isfinite(x) & np.isfinite(y)
        if finite.sum() == 0:
            continue
        x, y, lo, hi = x[finite], y[finite], lo[finite], hi[finite]
        style = _line_plot_kwargs(judge_name)
        ax.plot(x, y, linewidth=2.25, label=judge_paper_label(judge_name), **style)
        if np.isfinite(lo).all() and np.isfinite(hi).all():
            ax.fill_between(x, lo, hi, alpha=0.12, color=style.get("color"))
        all_values.extend(y.tolist())
        all_values.extend(lo.tolist())
        all_values.extend(hi.tolist())
        label_count += 1
    ax.set_xscale("log")
    ax.axhline(0.0, color="#777777", linestyle="--", linewidth=0.9)
    if not all_values:
        ax.text(0.5, 0.5, "No valid correlations to draw", transform=ax.transAxes, ha="center", va="center")
        _apply_axes_style(ax, title="", xlabel=r"Cycle-weight parameter, $\mu$", ylabel="Spearman correlation", y_lim=(-1.0, 1.0))
    else:
        _apply_axes_style(ax, title="", xlabel=r"Cycle-weight parameter, $\mu$", ylabel="Spearman correlation", y_lim=resolve_correlation_ylim(all_values, pad=0.08))
    _apply_top_title_and_legend(fig, ax, title=title, ylabel="Spearman correlation", handle_count=label_count, half_width=False)
    _save_figure(fig, out_base)

def plot_mu_correlation_category(category: str, records_by_judge: Mapping[str, Sequence[Mapping[str, Any]]], *, title: str, out_base: str) -> None:
    fig, ax = plt.subplots(figsize=(8.3, 4.8))
    all_values: List[float] = []
    label_count = 0
    for judge_name, records in records_by_judge.items():
        finite_rows = [r for r in records if math.isfinite(float(r["rho"]))]
        if not finite_rows:
            continue
        x = np.asarray([float(r["mu"]) for r in finite_rows], dtype=np.float64)
        y = np.asarray([float(r["rho"]) for r in finite_rows], dtype=np.float64)
        style = _line_plot_kwargs(judge_name)
        ax.plot(x, y, linewidth=2.1, label=judge_paper_label(judge_name), **style)
        all_values.extend(y.tolist())
        label_count += 1
    ax.set_xscale("log")
    ax.axhline(0.0, color="#777777", linestyle="--", linewidth=0.9)
    if not all_values:
        ax.text(0.5, 0.5, "No valid correlations to draw", transform=ax.transAxes, ha="center", va="center")
        _apply_axes_style(ax, title="", xlabel=r"Cycle-weight parameter, $\mu$", ylabel="Spearman correlation", y_lim=(-1.0, 1.0))
    else:
        _apply_axes_style(ax, title="", xlabel=r"Cycle-weight parameter, $\mu$", ylabel="Spearman correlation", y_lim=resolve_correlation_ylim(all_values, pad=0.08))
    _apply_top_title_and_legend(fig, ax, title=title, ylabel="Spearman correlation", handle_count=label_count, half_width=True)
    _save_figure(fig, out_base)

def plot_mu_distance_overall(records_by_judge: Mapping[str, Sequence[Mapping[str, Any]]], *, title: str, out_base: str) -> None:
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    all_values: List[float] = []
    label_count = 0
    for judge_name, records in records_by_judge.items():
        if not records:
            continue
        x = np.asarray([float(r["mu"]) for r in records], dtype=np.float64)
        y = np.asarray([float(r["mean"]) for r in records], dtype=np.float64)
        lo = np.asarray([float(r["lower"]) for r in records], dtype=np.float64)
        hi = np.asarray([float(r["upper"]) for r in records], dtype=np.float64)
        finite = np.isfinite(x) & np.isfinite(y)
        if finite.sum() == 0:
            continue
        x, y, lo, hi = x[finite], y[finite], lo[finite], hi[finite]
        style = _line_plot_kwargs(judge_name)
        ax.plot(x, y, linewidth=2.25, label=judge_paper_label(judge_name), **style)
        if np.isfinite(lo).all() and np.isfinite(hi).all():
            ax.fill_between(x, lo, hi, alpha=0.12, color=style.get("color"))
        all_values.extend(y.tolist())
        all_values.extend(lo.tolist())
        all_values.extend(hi.tolist())
        label_count += 1
    ax.set_xscale("log")
    if not all_values:
        ax.text(0.5, 0.5, r"No valid $\mu$-distance rows", transform=ax.transAxes, ha="center", va="center")
        _apply_axes_style(ax, title="", xlabel=r"Cycle-weight parameter, $\mu$", ylabel=PRIMARY_DISTANCE_LABEL, y_lim=(0.0, 1.0))
    else:
        _apply_axes_style(ax, title="", xlabel=r"Cycle-weight parameter, $\mu$", ylabel=PRIMARY_DISTANCE_LABEL, y_lim=resolve_distance_ylim(all_values, pad=0.08, clamp_zero=True))
    _apply_top_title_and_legend(fig, ax, title=title, ylabel=PRIMARY_DISTANCE_LABEL, handle_count=label_count, half_width=False)
    _save_figure(fig, out_base)

def plot_mu_distance_category(category: str, records_by_judge: Mapping[str, Sequence[Mapping[str, Any]]], *, title: str, out_base: str) -> None:
    fig, ax = plt.subplots(figsize=(8.3, 4.8))
    all_values: List[float] = []
    label_count = 0
    for judge_name, records in records_by_judge.items():
        finite_rows = [r for r in records if math.isfinite(float(r.get("distance", r.get("mean", math.nan))))]
        if not finite_rows:
            continue
        x = np.asarray([float(r["mu"]) for r in finite_rows], dtype=np.float64)
        y = np.asarray([float(r.get("distance", r.get("mean"))) for r in finite_rows], dtype=np.float64)
        style = _line_plot_kwargs(judge_name)
        ax.plot(x, y, linewidth=2.1, label=judge_paper_label(judge_name), **style)
        all_values.extend(y.tolist())
        label_count += 1
    ax.set_xscale("log")
    if not all_values:
        ax.text(0.5, 0.5, r"No valid $\mu$-distance rows", transform=ax.transAxes, ha="center", va="center")
        _apply_axes_style(ax, title="", xlabel=r"Cycle-weight parameter, $\mu$", ylabel=PRIMARY_DISTANCE_LABEL, y_lim=(0.0, 1.0))
    else:
        _apply_axes_style(ax, title="", xlabel=r"Cycle-weight parameter, $\mu$", ylabel=PRIMARY_DISTANCE_LABEL, y_lim=resolve_distance_ylim(all_values, pad=0.08, clamp_zero=True))
    _apply_top_title_and_legend(fig, ax, title=title, ylabel=PRIMARY_DISTANCE_LABEL, handle_count=label_count, half_width=True)
    _save_figure(fig, out_base)

def plot_combined_bar_16cells(methods: Sequence[Mapping[str, Any]], *, cell_order: Sequence[str], title: str, out_base: str) -> None:
    order_index = {k: i for i, k in enumerate(BAR_METHOD_ORDER)}
    methods = sorted(methods, key=lambda m: order_index.get(str(m["key"]), 999))
    fig, ax = plt.subplots(figsize=(18.5, 6.6))
    cell_positions = np.arange(len(cell_order), dtype=float)
    method_count = len(methods)
    group_width = 0.82
    bar_width = min(0.13, group_width / max(1.0, float(method_count)))
    offsets = (np.arange(method_count, dtype=float) - (method_count - 1) / 2.0) * bar_width
    for idx in range(len(cell_order)):
        if idx % 2 == 0:
            ax.axvspan(idx - 0.5, idx + 0.5, color="#000000", alpha=0.025, lw=0)
    all_values: List[float] = []
    best_by_cell: Dict[str, float] = {}
    for cell in cell_order:
        vals = [float(method.get("per_cell", {}).get(cell)) for method in methods if method.get("per_cell", {}).get(cell) is not None and math.isfinite(float(method.get("per_cell", {}).get(cell)))]
        if vals:
            best_by_cell[cell] = min(vals)
            all_values.extend(vals)
    y_lim = resolve_distance_ylim(all_values, pad=0.08, clamp_zero=True) if all_values else (0.0, 1.0)
    y_span = max(1e-6, y_lim[1] - y_lim[0])
    pending_stub = y_lim[0] + 0.03 * y_span
    for midx, method in enumerate(methods):
        method_key = str(method["key"])
        color = BAR_METHOD_COLORS.get(method_key, "#888888")
        hatch = BAR_METHOD_HATCHES.get(method_key, "")
        for cidx, cell in enumerate(cell_order):
            xpos = cell_positions[cidx] + offsets[midx]
            value = method.get("per_cell", {}).get(cell)
            if value is None or not math.isfinite(float(value)):
                ax.plot([xpos - bar_width * 0.35, xpos + bar_width * 0.35], [pending_stub, pending_stub], color="#BDBDBD", linestyle="--", linewidth=0.9, alpha=0.85, zorder=2)
                continue
            val = float(value)
            ax.bar([xpos], [val], width=bar_width * 0.95, color=color, edgecolor="#303030", linewidth=0.8, hatch=hatch, alpha=0.92, zorder=3)
            best_val = best_by_cell.get(cell)
            if best_val is not None and abs(val - best_val) <= 1e-12:
                ax.scatter([xpos], [val + 0.012 * y_span], s=28, marker='*', color="#D4A017", edgecolors="white", linewidths=0.5, zorder=5, clip_on=False)
    ax.set_xticks(cell_positions)
    ax.set_xticklabels([_cell_display_name(cell) for cell in cell_order], rotation=0, ha="center")
    _apply_axes_style(ax, title=title, xlabel="16 judge-task cells", ylabel=PRIMARY_DISTANCE_LABEL, y_lim=y_lim)
    ax.set_xlim(cell_positions[0] - 0.65, cell_positions[-1] + 0.65)
    legend_handles = [plt.Rectangle((0, 0), 1, 1, facecolor=BAR_METHOD_COLORS.get(str(method["key"]), "#888888"), edgecolor="#303030", hatch=BAR_METHOD_HATCHES.get(str(method["key"]), "")) for method in methods]
    legend_labels = [bar_method_paper_label(str(method["key"])) for method in methods]
    fig.suptitle(title, y=0.985, fontsize=22.0)
    fig.legend(legend_handles, legend_labels, **legend_kwargs("bar8", ncol=min(3, len(methods))))
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.84))
    _save_figure(fig, out_base)

def plot_bar_8cells_single_judge(methods: Sequence[Mapping[str, Any]], *, task_order: Sequence[str], title: str, out_base: str) -> None:
    order_index = {k: i for i, k in enumerate(BAR_METHOD_ORDER)}
    methods = sorted(methods, key=lambda m: order_index.get(str(m["key"]), 999))
    fig, ax = plt.subplots(figsize=(14.5, 5.8))
    x = np.arange(len(task_order), dtype=float)
    method_count = len(methods)
    group_width = 0.82
    bar_width = min(0.13, group_width / max(1.0, float(method_count)))
    offsets = (np.arange(method_count, dtype=float) - (method_count - 1) / 2.0) * bar_width
    for idx in range(len(task_order)):
        if idx % 2 == 0:
            ax.axvspan(idx - 0.5, idx + 0.5, color="#000000", alpha=0.025, lw=0)
    all_values: List[float] = []
    best_by_task: Dict[str, float] = {}
    for task in task_order:
        vals = [float(method.get("per_task", {}).get(task)) for method in methods if method.get("per_task", {}).get(task) is not None and math.isfinite(float(method.get("per_task", {}).get(task)))]
        if vals:
            best_by_task[task] = min(vals)
            all_values.extend(vals)
    y_lim = resolve_distance_ylim(all_values, pad=0.10, clamp_zero=True) if all_values else (0.0, 1.0)
    y_span = max(1e-6, y_lim[1] - y_lim[0])
    pending_stub = y_lim[0] + 0.03 * y_span
    for midx, method in enumerate(methods):
        method_key = str(method["key"])
        color = BAR_METHOD_COLORS.get(method_key, "#888888")
        hatch = BAR_METHOD_HATCHES.get(method_key, "")
        for tidx, task in enumerate(task_order):
            xpos = x[tidx] + offsets[midx]
            value = method.get("per_task", {}).get(task)
            if value is None or not math.isfinite(float(value)):
                ax.plot([xpos - bar_width * 0.32, xpos + bar_width * 0.32], [pending_stub, pending_stub], color="#BDBDBD", linestyle="--", linewidth=0.9, alpha=0.90, zorder=2)
                continue
            val = float(value)
            ax.bar([xpos], [val], width=bar_width * 0.92, color=color, edgecolor="#303030", linewidth=0.7, hatch=hatch, alpha=0.92, zorder=3)
            best_val = best_by_task.get(task)
            if best_val is not None and abs(val - best_val) <= 1e-12:
                ax.scatter([xpos], [val + 0.012 * y_span], s=26, marker='*', color="#D4A017", edgecolors="white", linewidths=0.55, zorder=4, clip_on=False)
    ax.set_xticks(x)
    ax.set_xticklabels([TASK_DISPLAY_LABELS.get(task, task.title()) for task in task_order], rotation=0)
    _apply_axes_style(ax, title="", xlabel="Task", ylabel=PRIMARY_DISTANCE_LABEL, y_lim=y_lim)
    ax.set_xlim(x[0] - 0.6, x[-1] + 0.6)
    legend_handles = [plt.Rectangle((0, 0), 1, 1, facecolor=BAR_METHOD_COLORS.get(str(method["key"]), "#888888"), edgecolor="#303030", hatch=BAR_METHOD_HATCHES.get(str(method["key"]), "")) for method in methods]
    legend_labels = [bar_method_paper_label(str(method["key"])) for method in methods]
    fig.suptitle(title, y=0.985, fontsize=24.0)
    fig.legend(legend_handles, legend_labels, **legend_kwargs("bar8", ncol=min(3, len(methods))))
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.84))
    _save_figure(fig, out_base)

def plot_category_metric_bars(summary_rows: Sequence[Mapping[str, Any]], *, metric: str, title: str, out_base: str) -> None:
    rows = [r for r in summary_rows if str(r.get("record_type")) == "category_summary" and str(r.get("category")) != "__overall__"]
    datasets = ["gpt5", "prometheus", "gpt5_no_perturb", "prometheus_no_perturb"]
    rows = [r for r in rows if str(r.get("dataset_name")) in datasets]
    if not rows:
        fig, ax = plt.subplots(figsize=(8.5, 4.8))
        ax.text(0.5, 0.5, "No summary rows", transform=ax.transAxes, ha="center", va="center")
        _apply_axes_style(ax, title=title, xlabel="Category", ylabel=metric_paper_label(metric))
        fig.tight_layout()
        _save_figure(fig, out_base)
        return
    categories = list(TASK_ORDER)
    x = np.arange(len(categories), dtype=float)
    width = 0.18
    offsets = np.linspace(-1.5 * width, 1.5 * width, num=len(datasets))
    fig, ax = plt.subplots(figsize=(11.6, 5.4))
    all_values: List[float] = []
    for idx, dataset_name in enumerate(datasets):
        vals = []
        for category in categories:
            row = next((r for r in rows if str(r["dataset_name"]) == dataset_name and str(r["category"]) == category), None)
            mean_key = f"{metric}_mean"
            vals.append(float(row[mean_key]) if row else math.nan)
        vals_arr = np.asarray(vals, dtype=np.float64)
        style = GRAPHSTAT_DATASET_STYLES.get(dataset_name, {"color": "#888888", "hatch": ""})
        ax.bar(x + offsets[idx], vals_arr, width=width, label=GRAPHSTAT_DATASET_LABELS.get(dataset_name, dataset_name), color=style["color"], edgecolor="#303030", hatch=style["hatch"], alpha=0.88)
        finite = vals_arr[np.isfinite(vals_arr)]
        all_values.extend(finite.tolist())
    _apply_axes_style(ax, title=title, xlabel="Category", ylabel=metric_paper_label(metric), y_lim=compute_adaptive_ylim(all_values, pad=0.08, clamp_zero=True) if all_values else (0.0, 1.0))
    ax.set_xticks(x)
    ax.set_xticklabels([TASK_DISPLAY_LABELS[c] for c in categories], rotation=35, ha="right")
    ax.legend(**legend_kwargs("wide4", ncol=2))
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.92))
    _save_figure(fig, out_base)

def plot_paired_delta_bars(paired_rows: Sequence[Mapping[str, Any]], *, comparison_name: str, metric: str, title: str, out_base: str) -> None:
    rows = [r for r in paired_rows if str(r.get("record_type")) == "paired_comparison" and str(r.get("comparison_name")) == comparison_name and str(r.get("metric")) == metric and str(r.get("category")) != "__overall__"]
    categories = list(TASK_ORDER)
    vals = []
    for category in categories:
        row = next((r for r in rows if str(r.get("category")) == category), None)
        vals.append(float(row["mean_delta"]) if row else math.nan)
    fig, ax = plt.subplots(figsize=(10.2, 4.8))
    x = np.arange(len(categories), dtype=float)
    vals_arr = np.asarray(vals, dtype=np.float64)
    ax.bar(x, vals_arr, width=0.68, color="#9E9E9E", edgecolor="#303030", hatch="//", alpha=0.88)
    ax.axhline(0.0, color="#777777", linestyle="--", linewidth=0.9)
    finite = vals_arr[np.isfinite(vals_arr)]
    _apply_axes_style(ax, title=title, xlabel="Category", ylabel=f"Mean delta ({metric_paper_label(metric)})", y_lim=compute_adaptive_ylim(finite.tolist(), pad=0.10, clamp_zero=False) if finite.size else (-1.0, 1.0))
    ax.set_xticks(x)
    ax.set_xticklabels([TASK_DISPLAY_LABELS[c] for c in categories], rotation=35, ha="right")
    fig.tight_layout()
    _save_figure(fig, out_base)

# =========================
# Intrinsic evaluation and tie-inconsistency helpers added for reviewer response
# =========================

def tie_inconsistency_diagnostics_adj(adj: np.ndarray) -> Dict[str, Any]:
    """Return tie-specific inconsistency diagnostics for a complete comparison graph.

    Ties are encoded as reciprocal edges. Pure all-tie triads are not treated as
    inconsistent. We separately count (i) violations of approximate equivalence
    transitivity, where two pairs are ties but the third is strict, and (ii) mixed
    tie/strict triads that still contain a bad directed cycle after removing the
    pure-tie component.
    """
    n = int(adj.shape[0])
    tie_wedge_count = 0
    tie_transitivity_violations = 0
    mixed_tie_triad_count = 0
    mixed_tie_cycles = 0
    pure_tie_triads = 0
    triad_count = 0
    for a in range(n - 2):
        for b in range(a + 1, n - 1):
            for c in range(b + 1, n):
                triad_count += 1
                sub = adj[np.ix_([a, b, c], [a, b, c])]
                draw_pairs = 0
                for x, y in ((0, 1), (0, 2), (1, 2)):
                    if bool(sub[x, y]) and bool(sub[y, x]):
                        draw_pairs += 1
                if draw_pairs == 3:
                    pure_tie_triads += 1
                    continue
                if draw_pairs == 2:
                    tie_wedge_count += 1
                    tie_transitivity_violations += 1
                if 0 < draw_pairs < 3:
                    mixed_tie_triad_count += 1
                    bd = bidirectional_matrix(sub)
                    bad_tri = int(count_tri_cycles(sub) - count_tri_cycles(bd))
                    if bad_tri > 0:
                        mixed_tie_cycles += 1
    return {
        "tie_wedge_count": int(tie_wedge_count),
        "tie_transitivity_violations": int(tie_transitivity_violations),
        "tie_transitivity_violation_rate": float(tie_transitivity_violations) / float(tie_wedge_count) if tie_wedge_count else math.nan,
        "mixed_tie_triad_count": int(mixed_tie_triad_count),
        "mixed_tie_cycles": int(mixed_tie_cycles),
        "mixed_tie_cycle_rate": float(mixed_tie_cycles) / float(mixed_tie_triad_count) if mixed_tie_triad_count else math.nan,
        "pure_tie_triads_explicit": int(pure_tie_triads),
        "tie_triad_count": int(triad_count),
    }


def pairwise_outcome_from_adj(adj: np.ndarray, i: int, j: int) -> float:
    """Return 1.0 for i>j, 0.0 for j>i, 0.5 for tie."""
    if bool(adj[i, j]) and bool(adj[j, i]):
        return 0.5
    if bool(adj[i, j]) and not bool(adj[j, i]):
        return 1.0
    if bool(adj[j, i]) and not bool(adj[i, j]):
        return 0.0
    raise ValueError(f"Incomplete graph pair ({i}, {j})")


def heldout_pairwise_violation_rate(sort_vector: Sequence[int], heldout_graphs: Sequence[GraphLite], *, tie_policy: str = "ignore") -> Dict[str, Any]:
    """Compute ranking violations on held-out pairwise judgments.

    The primary strict violation rate counts only strict held-out preferences. For
    held-out ties, `tie_policy='ignore'` excludes them from the overall rate;
    `tie_policy='half'` counts every broken tie as 0.5; `tie_policy='full'` counts
    every broken tie as 1.0. Since the fitted ranking is a permutation, it usually
    breaks all ties, so strict_violation_rate is the most interpretable field.
    """
    ranks = [int(x) for x in sort_vector]
    strict_total = 0
    strict_viol = 0.0
    tie_total = 0
    tie_viol = 0.0
    n = len(ranks)
    for graph in heldout_graphs:
        adj = graph.adj
        for i in range(n - 1):
            for j in range(i + 1, n):
                y = pairwise_outcome_from_adj(adj, i, j)
                if y == 1.0:
                    strict_total += 1
                    if ranks[i] > ranks[j]:
                        strict_viol += 1.0
                elif y == 0.0:
                    strict_total += 1
                    if ranks[j] > ranks[i]:
                        strict_viol += 1.0
                else:
                    tie_total += 1
                    if tie_policy == "half":
                        tie_viol += 0.5
                    elif tie_policy == "full":
                        tie_viol += 1.0
                    elif tie_policy == "ignore":
                        pass
                    else:
                        raise ValueError(f"Unsupported tie_policy={tie_policy}")
    if tie_policy == "ignore":
        overall_den = strict_total
        overall_num = strict_viol
    else:
        overall_den = strict_total + tie_total
        overall_num = strict_viol + tie_viol
    return {
        "strict_violation_count": float(strict_viol),
        "strict_pair_count": int(strict_total),
        "strict_violation_rate": float(strict_viol) / float(strict_total) if strict_total else math.nan,
        "tie_pair_count": int(tie_total),
        "tie_violation_count": float(tie_viol),
        "tie_policy": tie_policy,
        "overall_violation_rate": float(overall_num) / float(overall_den) if overall_den else math.nan,
        "overall_pair_count": int(overall_den),
    }


def bt_pairwise_log_loss_from_scores(scores: Sequence[float], heldout_graphs: Sequence[GraphLite], *, eps: float = 1e-12) -> Dict[str, Any]:
    theta = np.asarray(list(scores), dtype=np.float64)
    n = int(theta.size)
    total = 0.0
    count = 0
    for graph in heldout_graphs:
        adj = graph.adj
        for i in range(n - 1):
            for j in range(i + 1, n):
                y = pairwise_outcome_from_adj(adj, i, j)
                p = float(expit(theta[i] - theta[j]))
                p = min(1.0 - eps, max(eps, p))
                total += -(y * math.log(p) + (1.0 - y) * math.log(1.0 - p))
                count += 1
    return {"heldout_log_loss": float(total) / float(count) if count else math.nan, "heldout_pair_count": int(count)}


def davidson_pairwise_log_loss_from_params(lambda_vector: Sequence[float], nu: float, heldout_graphs: Sequence[GraphLite], *, eps: float = 1e-12) -> Dict[str, Any]:
    lam = np.asarray(list(lambda_vector), dtype=np.float64)
    nu = float(max(float(nu), eps))
    n = int(lam.size)
    total = 0.0
    count = 0
    for graph in heldout_graphs:
        adj = graph.adj
        for i in range(n - 1):
            for j in range(i + 1, n):
                denom = float(lam[i] + lam[j] + nu * math.sqrt(max(eps, lam[i] * lam[j])))
                p_i = float(lam[i] / denom)
                p_j = float(lam[j] / denom)
                p_t = float(nu * math.sqrt(max(eps, lam[i] * lam[j])) / denom)
                y = pairwise_outcome_from_adj(adj, i, j)
                if y == 1.0:
                    p = p_i
                elif y == 0.0:
                    p = p_j
                else:
                    p = p_t
                total += -math.log(min(1.0 - eps, max(eps, p)))
                count += 1
    return {"heldout_log_loss": float(total) / float(count) if count else math.nan, "heldout_pair_count": int(count)}


def rank_result_heldout_log_loss(rank_result: Mapping[str, Any], heldout_graphs: Sequence[GraphLite]) -> Dict[str, Any]:
    ranker = str(rank_result.get("ranker", ""))
    if ranker == "method_2" or str(rank_result.get("probability_model", "")) == "davidson":
        return davidson_pairwise_log_loss_from_params(rank_result.get("lambda_vector", []), float(rank_result.get("nu", 1.0)), heldout_graphs)
    if ranker == "method_1" or str(rank_result.get("probability_model", "")) == "bt":
        return bt_pairwise_log_loss_from_scores(rank_result.get("score_vector", []), heldout_graphs)
    return {"heldout_log_loss": math.nan, "heldout_pair_count": 0, "status": "not_applicable_for_nonprobabilistic_ranker"}


def bootstrap_rank_stability(
    runner: SubgraphRunner,
    category: str,
    selected_graphs: Sequence[GraphLite],
    *,
    ranker_key: str,
    optimizer_name: str,
    repeats: int = 100,
    seed: int = 20260324,
    distance_key: str = "spearman_rho_dist",
    progress_label: Optional[str] = None,
    progress_every: int = 10,
) -> Dict[str, Any]:
    """Bootstrap selected graphs and average pairwise distances between rankings."""
    graphs = list(selected_graphs)
    if not graphs or int(repeats) <= 1:
        return {"bootstrap_repeats": int(repeats), "rank_count": 0, "mean_pairwise_rank_distance": math.nan, "stderr_pairwise_rank_distance": math.nan, "distance_key": distance_key}
    rng = random.Random(int(seed))
    ranks: List[List[int]] = []
    start_time = time.time()
    progress_every = max(1, int(progress_every))
    for r in range(int(repeats)):
        if progress_label and (r == 0 or (r + 1) % progress_every == 0 or r + 1 == int(repeats)):
            elapsed = time.time() - start_time
            print(
                f"[progress][bootstrap] {progress_label} repeat={r + 1}/{int(repeats)} "
                f"elapsed={elapsed:.1f}s ranks_ok={len(ranks)}",
                flush=True,
            )
        sample = [graphs[rng.randrange(len(graphs))] for _ in range(len(graphs))]
        result = runner.evaluate_selected_graphs(category, sample, ranker_key=ranker_key, optimizer_name=optimizer_name, selection_info={"bootstrap_repeat": r})
        if result.get("status") == "ok" and result.get("rank_result"):
            ranks.append([int(x) for x in result["rank_result"]["sort_vector"]])
    dists: List[float] = []
    for i in range(len(ranks) - 1):
        for j in range(i + 1, len(ranks)):
            try:
                dists.append(float(compute_requested_distances(ranks[i], ranks[j]).get(distance_key, math.nan)))
            except Exception:
                pass
    arr = np.asarray([x for x in dists if math.isfinite(float(x))], dtype=np.float64)
    return {
        "bootstrap_repeats": int(repeats),
        "rank_count": int(len(ranks)),
        "pairwise_distance_count": int(arr.size),
        "mean_pairwise_rank_distance": float(arr.mean()) if arr.size else math.nan,
        "stderr_pairwise_rank_distance": float(arr.std(ddof=1) / math.sqrt(arr.size)) if arr.size > 1 else 0.0 if arr.size == 1 else math.nan,
        "distance_key": distance_key,
    }


for _metric in [
    "tie_wedge_count",
    "tie_transitivity_violations",
    "tie_transitivity_violation_rate",
    "mixed_tie_triad_count",
    "mixed_tie_cycles",
    "mixed_tie_cycle_rate",
]:
    if _metric not in GRAPH_STAT_METRICS:
        GRAPH_STAT_METRICS.append(_metric)
