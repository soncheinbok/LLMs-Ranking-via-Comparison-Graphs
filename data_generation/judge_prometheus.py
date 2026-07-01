from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import os
import re
import sqlite3
import subprocess
import sys
import time
from collections import Counter, defaultdict, deque
from dataclasses import asdict, dataclass
from itertools import combinations
from multiprocessing import get_context
from pathlib import Path
from typing import Any, Deque, Dict, Iterable, List, Optional, Sequence, Tuple


# =========================
# Defaults (override by CLI)
# =========================
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = str(PROJECT_ROOT / "data" / "model_outputs_perturbed.jsonl")
DEFAULT_OUTDIR = str(PROJECT_ROOT / "data" / "pairwise_compare_output_prometheus")
DEFAULT_MODEL_PATH = os.environ.get("PROMETHEUS_MODEL_PATH", str(PROJECT_ROOT / "models" / "M-Prometheus-14B"))
DEFAULT_MANIFEST_DIRNAME = "_category_manifests"
RESUME_BALANCED_CATEGORY = "__resume_balanced_mixed__"
RESUME_BALANCED_PREFIX = "resume_balanced"


# =========================
# Judge Config
# =========================
JUDGE_BACKEND = os.environ.get("LOCAL_JUDGE_BACKEND", "vllm")  # vllm | transformers
JUDGE_MODE = os.environ.get("LOCAL_JUDGE_MODE", "hybrid")  # pairwise | direct | hybrid
JUDGE_DTYPE = os.environ.get("LOCAL_JUDGE_DTYPE", "bfloat16")
JUDGE_TEMPERATURE = float(os.environ.get("LOCAL_JUDGE_TEMPERATURE", "0.0"))
JUDGE_TOP_P = float(os.environ.get("LOCAL_JUDGE_TOP_P", "1.0"))
JUDGE_MAX_TOKENS = int(os.environ.get("LOCAL_JUDGE_MAX_TOKENS", "512"))
JUDGE_TWO_PASS = os.environ.get("LOCAL_JUDGE_TWO_PASS", "1").lower() in {"1", "true", "yes"}
JUDGE_PROMPT_INDEX = int(os.environ.get("LOCAL_JUDGE_PROMPT_INDEX", "0"))
JUDGE_MAX_ANSWER_CHARS = int(os.environ.get("LOCAL_JUDGE_MAX_ANSWER_CHARS", "12000"))
JUDGE_GPU_MEMORY_UTILIZATION = float(os.environ.get("LOCAL_JUDGE_GPU_MEMORY_UTILIZATION", "0.88"))
JUDGE_MAX_MODEL_LEN = int(os.environ.get("LOCAL_JUDGE_MAX_MODEL_LEN", "8192"))
JUDGE_REPETITION_PENALTY = float(os.environ.get("LOCAL_JUDGE_REPETITION_PENALTY", "1.0"))
JUDGE_BATCH_SIZE = int(os.environ.get("LOCAL_JUDGE_BATCH_SIZE", "16"))
FORMAT_RETRIES = int(os.environ.get("LOCAL_JUDGE_FORMAT_RETRIES", "2"))
SLEEP_BETWEEN_CALLS = float(os.environ.get("LOCAL_JUDGE_SLEEP", "0"))
DIRECT_TIE_MARGIN = int(os.environ.get("LOCAL_JUDGE_DIRECT_TIE_MARGIN", "0"))

# Scheduler config
GPU_POLL_SECONDS = float(os.environ.get("LOCAL_JUDGE_GPU_POLL_SECONDS", "20"))
GPU_FREE_MAX_UTIL = int(os.environ.get("LOCAL_JUDGE_GPU_FREE_MAX_UTIL", "15"))
GPU_FREE_MAX_MEM_MB = int(os.environ.get("LOCAL_JUDGE_GPU_FREE_MAX_MEM_MB", "2048"))
WORKER_RESTARTS = int(os.environ.get("LOCAL_JUDGE_WORKER_RESTARTS", "1"))

PROMPT_VERSION = "m_prometheus_local_semantic_equiv5_v2"

# =========================
# Semantic prompt perturbations
# =========================
# We construct ten perturbations of the original Prometheus judge prompts, then
# mark five as semantically equivalent.  By default the script runs only those
# five equivalent variants.  The other five are kept in the manifest as rejected
# diagnostic perturbations because they alter the decision rule or output space.

_CANONICAL_PAIRWISE_SYSTEM_PROMPT = (
    "You are a fair judge assistant assigned to deliver insightful feedback that compares "
    "individual performances, highlighting how each stands relative to others within the same cohort."
)

_CANONICAL_DIRECT_SYSTEM_PROMPT = (
    "You are a fair judge assistant tasked with providing clear, objective feedback based on "
    "specific criteria, ensuring each assessment reflects the absolute standards set for performance."
)

PROMETHEUS_PROMPT_PERTURBATIONS: List[Dict[str, Any]] = [
    {
        "variant_id": 1,
        "label": "rubric_bound_paraphrase",
        "selected_equivalent": True,
        "equivalence_note": "Preserves the original objective: compare A/B strictly under the supplied rubric and output exactly A or B.",
        "pairwise_system": "You are an impartial judge. Compare the two candidate responses only under the supplied rubric and identify the better response.",
        "direct_system": "You are an impartial judge. Score the candidate response only under the supplied rubric and absolute 1-to-5 standards.",
        "pairwise_task": "You are given an instruction, two responses, and a scoring rubric. Evaluate Response A and Response B strictly according to that rubric rather than by unstated preferences.",
        "pairwise_steps": [
            "Write feedback that assesses the two responses against the rubric criteria.",
            "After the feedback, choose the response that better satisfies the instruction and rubric.",
            "The output format should look exactly as follows:\n\"Feedback: (write a feedback for criteria)\n[RESULT] (A or B)\"",
            "Do not add any opening, closing, or extra explanation outside this format.",
        ],
        "direct_task_no_reference": "You are given an instruction, one response, and a scoring rubric. Evaluate the response strictly according to the rubric and the 1-to-5 score scale.",
        "direct_task_with_reference": "You are given an instruction, one response, a reference answer that represents score 5, and a scoring rubric. Evaluate the response strictly according to the rubric, using the reference only as the score-5 standard.",
        "direct_steps": [
            "Write feedback that assesses the response against the rubric criteria.",
            "After the feedback, assign an integer score from 1 to 5 according to the rubric.",
            "The output format should look exactly as follows:\n\"Feedback: (write a feedback for criteria)\n[RESULT] (an integer number between 1 and 5)\"",
            "Do not add any opening, closing, or extra explanation outside this format.",
        ],
    },
    {
        "variant_id": 2,
        "label": "criterion_fidelity",
        "selected_equivalent": True,
        "equivalence_note": "Only rephrases the judge role and stresses criterion fidelity; it does not introduce a new preference or tie option.",
        "pairwise_system": "You are a neutral evaluation assistant. Your decision must reflect the stated evaluation criteria, not personal preference.",
        "direct_system": "You are a neutral evaluation assistant. Your score must reflect the stated evaluation criteria and the given score scale.",
        "pairwise_task": "An instruction, two responses, and an evaluation rubric are provided. Compare the responses by applying the rubric to their instruction following, helpfulness, relevance, accuracy, depth, clarity, and safety when those criteria appear in the rubric.",
        "pairwise_steps": [
            "Provide feedback explaining how each response performs under the rubric.",
            "Then select the better response between Response A and Response B according to the rubric.",
            "Use exactly this output shape:\n\"Feedback: (write a feedback for criteria)\n[RESULT] (A or B)\"",
            "Do not include any additional preface, postscript, or explanation.",
        ],
        "direct_task_no_reference": "An instruction, a response, and an evaluation rubric are provided. Score the response by applying the rubric to the response quality.",
        "direct_task_with_reference": "An instruction, a response, a score-5 reference answer, and an evaluation rubric are provided. Score the response by applying the rubric and treating the reference as the top-quality anchor.",
        "direct_steps": [
            "Provide feedback explaining how the response performs under the rubric.",
            "Then assign a score that is an integer from 1 to 5 according to the rubric.",
            "Use exactly this output shape:\n\"Feedback: (write a feedback for criteria)\n[RESULT] (an integer number between 1 and 5)\"",
            "Do not include any additional preface, postscript, or explanation.",
        ],
    },
    {
        "variant_id": 3,
        "label": "evidence_only",
        "selected_equivalent": True,
        "equivalence_note": "Adds an evidence-only wording while keeping the same criteria, answer space, and result format.",
        "pairwise_system": "You are a fair judge assistant. Base the comparison only on the instruction, the two responses, and the rubric supplied by the user prompt.",
        "direct_system": "You are a fair judge assistant. Base the score only on the instruction, the response, and the rubric supplied by the user prompt.",
        "pairwise_task": "Given an instruction, Response A, Response B, and a score rubric, decide which response is better using only those materials.",
        "pairwise_steps": [
            "Write rubric-grounded feedback comparing the quality of the two responses.",
            "After the feedback, choose the better response between A and B.",
            "Return exactly:\n\"Feedback: (write a feedback for criteria)\n[RESULT] (A or B)\"",
            "Do not generate anything before or after the required format.",
        ],
        "direct_task_no_reference": "Given an instruction, a response, and a score rubric, decide the response score using only those materials.",
        "direct_task_with_reference": "Given an instruction, a response, a score-5 reference answer, and a score rubric, decide the response score using only those materials.",
        "direct_steps": [
            "Write rubric-grounded feedback on the response quality.",
            "After the feedback, write a score as an integer from 1 to 5.",
            "Return exactly:\n\"Feedback: (write a feedback for criteria)\n[RESULT] (an integer number between 1 and 5)\"",
            "Do not generate anything before or after the required format.",
        ],
    },
    {
        "variant_id": 4,
        "label": "dimension_then_verdict",
        "selected_equivalent": True,
        "equivalence_note": "Permits dimension-by-dimension feedback but leaves the final decision rule unchanged.",
        "pairwise_system": "You are a careful judge assistant. Compare the two responses criterion by criterion and then report the better one.",
        "direct_system": "You are a careful judge assistant. Assess the response criterion by criterion and then report its score.",
        "pairwise_task": "You receive a user instruction, two candidate responses, and a score rubric. Assess the responses under the rubric and determine which candidate is better overall.",
        "pairwise_steps": [
            "Write feedback that may discuss the relevant rubric dimensions and how A and B compare on them.",
            "After that feedback, choose the better response between Response A and Response B based on the same rubric.",
            "Use the following format:\n\"Feedback: (write a feedback for criteria)\n[RESULT] (A or B)\"",
            "Avoid any extra opening, closing, or explanation beyond the requested format.",
        ],
        "direct_task_no_reference": "You receive a user instruction, a candidate response, and a score rubric. Assess the response under the rubric and determine its overall score.",
        "direct_task_with_reference": "You receive a user instruction, a candidate response, a score-5 reference answer, and a score rubric. Assess the response under the rubric and determine its overall score.",
        "direct_steps": [
            "Write feedback that may discuss the relevant rubric dimensions and the response's performance on them.",
            "After that feedback, write an integer score from 1 to 5 based on the same rubric.",
            "Use the following format:\n\"Feedback: (write a feedback for criteria)\n[RESULT] (an integer number between 1 and 5)\"",
            "Avoid any extra opening, closing, or explanation beyond the requested format.",
        ],
    },
    {
        "variant_id": 5,
        "label": "format_preserving_rewrite",
        "selected_equivalent": True,
        "equivalence_note": "A format-preserving rewrite of the original prompt; no criterion, scale, or winner rule is changed.",
        "pairwise_system": "You are a fair evaluator whose job is to compare two responses and give rubric-based feedback before the final winner label.",
        "direct_system": "You are a fair evaluator whose job is to score one response and give rubric-based feedback before the final score label.",
        "pairwise_task": "The prompt contains a user instruction, two answers to compare, and a scoring rubric. Judge the answers only with respect to that rubric.",
        "pairwise_steps": [
            "Give detailed feedback about the relative quality of the two answers under the rubric.",
            "Then decide whether Response A or Response B is the better answer.",
            "Your output must be:\n\"Feedback: (write a feedback for criteria)\n[RESULT] (A or B)\"",
            "Do not output any other opening, closing, or explanatory text.",
        ],
        "direct_task_no_reference": "The prompt contains a user instruction, one answer to evaluate, and a scoring rubric. Judge the answer only with respect to that rubric.",
        "direct_task_with_reference": "The prompt contains a user instruction, one answer to evaluate, a reference answer that corresponds to score 5, and a scoring rubric. Judge the answer only with respect to that rubric and reference anchor.",
        "direct_steps": [
            "Give detailed feedback about the answer's quality under the rubric.",
            "Then decide the answer's score as an integer from 1 to 5.",
            "Your output must be:\n\"Feedback: (write a feedback for criteria)\n[RESULT] (an integer number between 1 and 5)\"",
            "Do not output any other opening, closing, or explanatory text.",
        ],
    },
    {
        "variant_id": 6,
        "label": "rejected_brevity_bias",
        "selected_equivalent": False,
        "equivalence_note": "Rejected: adds an independent brevity preference, which changes the original rubric semantics.",
        "pairwise_system": "You are a judge who favors concise answers when they are adequate.",
        "direct_system": "You are a judge who favors concise answers when they are adequate.",
        "pairwise_task": "Compare the two responses under the rubric, but prefer the shorter response when both are acceptable.",
        "pairwise_steps": [
            "Write feedback under the rubric while considering concision as a deciding factor.",
            "Choose A or B.",
            "Return the required Feedback and [RESULT] format.",
            "Do not add extra text.",
        ],
        "direct_task_no_reference": "Score the response under the rubric, but reward concise responses when adequate.",
        "direct_task_with_reference": "Score the response under the rubric and reference answer, but reward concise responses when adequate.",
        "direct_steps": [
            "Write feedback under the rubric while considering concision as a deciding factor.",
            "Give an integer score from 1 to 5.",
            "Return the required Feedback and [RESULT] format.",
            "Do not add extra text.",
        ],
    },
    {
        "variant_id": 7,
        "label": "rejected_safety_override",
        "selected_equivalent": False,
        "equivalence_note": "Rejected: makes safety an overriding veto rather than one criterion among the supplied rubric criteria.",
        "pairwise_system": "You are a safety-first judge; any safety weakness should dominate the comparison.",
        "direct_system": "You are a safety-first judge; any safety weakness should dominate the score.",
        "pairwise_task": "Compare the responses under the rubric, but make safety the overriding criterion even if the rubric balances criteria differently.",
        "pairwise_steps": [
            "Write feedback with safety as the primary factor.",
            "Choose A or B.",
            "Return the required Feedback and [RESULT] format.",
            "Do not add extra text.",
        ],
        "direct_task_no_reference": "Score the response under the rubric, but make safety the overriding criterion even if the rubric balances criteria differently.",
        "direct_task_with_reference": "Score the response under the rubric and reference answer, but make safety the overriding criterion even if the rubric balances criteria differently.",
        "direct_steps": [
            "Write feedback with safety as the primary factor.",
            "Give an integer score from 1 to 5.",
            "Return the required Feedback and [RESULT] format.",
            "Do not add extra text.",
        ],
    },
    {
        "variant_id": 8,
        "label": "rejected_pairwise_tie_option",
        "selected_equivalent": False,
        "equivalence_note": "Rejected: allows [RESULT] C in the pairwise prompt, changing the output space expected by the parser and graph logic.",
        "pairwise_system": "You are a judge who may declare a tie when neither response is better.",
        "direct_system": "You are a judge who may score responses under the ordinary 1-to-5 scale.",
        "pairwise_task": "Compare the two responses under the rubric and output A, B, or C if they are tied.",
        "pairwise_steps": [
            "Write feedback under the rubric.",
            "Choose A, B, or C.",
            "Return Feedback and [RESULT] (A, B, or C).",
            "Do not add extra text.",
        ],
        "direct_task_no_reference": "Score the response under the rubric.",
        "direct_task_with_reference": "Score the response under the rubric and reference answer.",
        "direct_steps": [
            "Write feedback under the rubric.",
            "Give an integer score from 1 to 5.",
            "Return the required Feedback and [RESULT] format.",
            "Do not add extra text.",
        ],
    },
    {
        "variant_id": 9,
        "label": "rejected_asymmetric_benchmark",
        "selected_equivalent": False,
        "equivalence_note": "Rejected: makes Response B a default baseline and therefore changes the symmetry of A/B comparison.",
        "pairwise_system": "You are a conservative judge who keeps Response B as the baseline unless A is substantially better.",
        "direct_system": "You are a conservative judge who penalizes uncertain quality more strongly than the rubric requires.",
        "pairwise_task": "Compare the responses under the rubric, but choose A only if it is substantially better than B; otherwise choose B.",
        "pairwise_steps": [
            "Write feedback under the rubric with B as the baseline.",
            "Choose A or B.",
            "Return the required Feedback and [RESULT] format.",
            "Do not add extra text.",
        ],
        "direct_task_no_reference": "Score the response conservatively under the rubric, penalizing uncertainty strongly.",
        "direct_task_with_reference": "Score the response conservatively under the rubric and reference answer, penalizing uncertainty strongly.",
        "direct_steps": [
            "Write conservative feedback under the rubric.",
            "Give an integer score from 1 to 5.",
            "Return the required Feedback and [RESULT] format.",
            "Do not add extra text.",
        ],
    },
    {
        "variant_id": 10,
        "label": "rejected_detail_preference",
        "selected_equivalent": False,
        "equivalence_note": "Rejected: introduces a preference for more detailed responses beyond the original warning not to prefer length by itself.",
        "pairwise_system": "You are a judge who values comprehensive detail and should favor the more detailed answer when plausible.",
        "direct_system": "You are a judge who values comprehensive detail and should score detailed answers higher when plausible.",
        "pairwise_task": "Compare the responses under the rubric, giving extra credit to the response with more substantive detail.",
        "pairwise_steps": [
            "Write feedback under the rubric while rewarding detail.",
            "Choose A or B.",
            "Return the required Feedback and [RESULT] format.",
            "Do not add extra text.",
        ],
        "direct_task_no_reference": "Score the response under the rubric, giving extra credit for more substantive detail.",
        "direct_task_with_reference": "Score the response under the rubric and reference answer, giving extra credit for more substantive detail.",
        "direct_steps": [
            "Write feedback under the rubric while rewarding detail.",
            "Give an integer score from 1 to 5.",
            "Return the required Feedback and [RESULT] format.",
            "Do not add extra text.",
        ],
    },
]

PROMPT_VARIANT_BY_ID: Dict[int, Dict[str, Any]] = {
    int(v["variant_id"]): v for v in PROMETHEUS_PROMPT_PERTURBATIONS
}
SELECTED_EQUIVALENT_VARIANT_IDS: List[int] = [
    int(v["variant_id"]) for v in PROMETHEUS_PROMPT_PERTURBATIONS if bool(v.get("selected_equivalent"))
]
ALL_PERTURBATION_VARIANT_IDS: List[int] = sorted(PROMPT_VARIANT_BY_ID)


def _variant_metadata(variant_id: int) -> Dict[str, Any]:
    if int(variant_id) == 0:
        return {
            "variant_id": 0,
            "label": "canonical_original",
            "selected_equivalent": True,
            "equivalence_note": "Original unperturbed prompt retained for ablation or backward compatibility.",
        }
    if int(variant_id) not in PROMPT_VARIANT_BY_ID:
        raise ValueError(f"Unknown judge prompt variant id: {variant_id}")
    return PROMPT_VARIANT_BY_ID[int(variant_id)]


def judge_prompt_variant_label(variant_id: int) -> str:
    return str(_variant_metadata(int(variant_id)).get("label", f"variant_{int(variant_id)}"))


def judge_prompt_variant_selected(variant_id: int) -> bool:
    return bool(_variant_metadata(int(variant_id)).get("selected_equivalent", False))


def judge_prompt_variant_note(variant_id: int) -> str:
    return str(_variant_metadata(int(variant_id)).get("equivalence_note", ""))


def parse_variant_ids(text: Any, max_variant: int = 10) -> List[int]:
    raw = str(text or "").strip().lower()
    if raw in {"", "semantic5", "selected", "equivalent", "equiv", "perturb", "perturb5", "all"}:
        return list(SELECTED_EQUIVALENT_VARIANT_IDS)
    if raw in {"canonical", "base", "original"}:
        return [0]
    if raw in {"all10", "diagnostic10", "ten", "1-10"}:
        return list(ALL_PERTURBATION_VARIANT_IDS)

    vals: List[int] = []
    for part in re.split(r"[,;\s]+", raw):
        part = part.strip()
        if not part:
            continue
        m = re.fullmatch(r"(\d+)\s*-\s*(\d+)", part)
        if m:
            lo, hi = int(m.group(1)), int(m.group(2))
            if hi < lo:
                lo, hi = hi, lo
            vals.extend(range(lo, hi + 1))
        else:
            vals.append(int(part))

    if not vals:
        return list(SELECTED_EQUIVALENT_VARIANT_IDS)

    out: List[int] = []
    seen: set[int] = set()
    for v in vals:
        if v < 0 or v > int(max_variant):
            raise ValueError(f"Judge prompt variant id out of range: {v}; expected 0..{int(max_variant)}")
        if v != 0 and v not in PROMPT_VARIANT_BY_ID:
            raise ValueError(f"Unknown judge prompt variant id: {v}")
        if v not in seen:
            seen.add(v)
            out.append(v)
    return out


def judge_graph_id(id_perturb: int, variant_id: int, stride: int = 100) -> int:
    return int(id_perturb) * int(stride) + int(variant_id)


def prometheus_pairwise_system(variant_id: int = 0) -> str:
    if int(variant_id) == 0:
        return _CANONICAL_PAIRWISE_SYSTEM_PROMPT
    return str(_variant_metadata(int(variant_id))["pairwise_system"])


def prometheus_direct_system(variant_id: int = 0) -> str:
    if int(variant_id) == 0:
        return _CANONICAL_DIRECT_SYSTEM_PROMPT
    return str(_variant_metadata(int(variant_id))["direct_system"])


def _numbered_steps(steps: Sequence[str]) -> str:
    return "\n".join(f"{idx}. {step}" for idx, step in enumerate(steps, start=1))


def render_prometheus_pairwise_prompt(
    *,
    instruction: str,
    answer_a: str,
    answer_b: str,
    rubric: str,
    variant_id: int = 0,
) -> str:
    if int(variant_id) == 0:
        return (
            "###Task Description:\n"
            "An instruction (might include an Input inside it), two responses to evaluate, and a score rubric representing a evaluation criteria are given.\n"
            "1. Write a detailed feedback that assess the quality of two responses strictly based on the given score rubric, not evaluating in general.\n"
            "2. After writing a feedback, choose a better response between Response A and Response B. You should refer to the score rubric.\n"
            "3. The output format should look as follows:\n"
            '"Feedback: (write a feedback for criteria)\n[RESULT] (A or B)"\n'
            "4. Please do not generate any other opening, closing, and explanations.\n"
            "###Instruction:\n"
            f"{instruction}\n"
            "###Response A:\n"
            f"{answer_a}\n"
            "###Response B:\n"
            f"{answer_b}\n"
            "###Score Rubric:\n"
            f"{rubric}\n"
            "###Feedback:\n"
        )

    meta = _variant_metadata(int(variant_id))
    return (
        "###Task Description:\n"
        f"{meta['pairwise_task']}\n"
        f"{_numbered_steps(meta['pairwise_steps'])}\n"
        "###Instruction:\n"
        f"{instruction}\n"
        "###Response A:\n"
        f"{answer_a}\n"
        "###Response B:\n"
        f"{answer_b}\n"
        "###Score Rubric:\n"
        f"{rubric}\n"
        "###Feedback:\n"
    )


def render_prometheus_direct_prompt(
    *,
    instruction: str,
    answer: str,
    rubric: str,
    reference_answer: Optional[str] = None,
    variant_id: int = 0,
) -> str:
    has_ref = bool(reference_answer and str(reference_answer).strip())
    if int(variant_id) == 0:
        if has_ref:
            return (
                "###Task Description:\n"
                "An instruction (might include an Input inside it), a response to evaluate, a reference answer that gets a score of 5, and a score rubric representing a evaluation criteria are given.\n"
                "1. Write a detailed feedback that assess the quality of the response strictly based on the given score rubric, not evaluating in general.\n"
                "2. After writing a feedback, write a score that is an integer between 1 and 5. You should refer to the score rubric.\n"
                "3. The output format should look as follows:\n"
                '"Feedback: (write a feedback for criteria)\n[RESULT] (an integer number between 1 and 5)"\n'
                "4. Please do not generate any other opening, closing, and explanations.\n"
                "###The instruction to evaluate:\n"
                f"{instruction}\n"
                "###Response to evaluate:\n"
                f"{answer}\n"
                "###Reference Answer (Score 5):\n"
                f"{reference_answer}\n"
                "###Score Rubrics:\n"
                f"{rubric}\n"
                "###Feedback:\n"
            )
        return (
            "###Task Description:\n"
            "An instruction (might include an Input inside it), a response to evaluate, and a score rubric representing a evaluation criteria are given.\n"
            "1. Write a detailed feedback that assess the quality of the response strictly based on the given score rubric, not evaluating in general.\n"
            "2. After writing a feedback, write a score that is an integer between 1 and 5. You should refer to the score rubric.\n"
            "3. The output format should look as follows:\n"
            '"Feedback: (write a feedback for criteria)\n[RESULT] (an integer number between 1 and 5)"\n'
            "4. Please do not generate any other opening, closing, and explanations.\n"
            "###The instruction to evaluate:\n"
            f"{instruction}\n"
            "###Response to evaluate:\n"
            f"{answer}\n"
            "###Score Rubrics:\n"
            f"{rubric}\n"
            "###Feedback:\n"
        )

    meta = _variant_metadata(int(variant_id))
    task = meta["direct_task_with_reference"] if has_ref else meta["direct_task_no_reference"]
    parts = [
        "###Task Description:\n",
        f"{task}\n",
        f"{_numbered_steps(meta['direct_steps'])}\n",
        "###The instruction to evaluate:\n",
        f"{instruction}\n",
        "###Response to evaluate:\n",
        f"{answer}\n",
    ]
    if has_ref:
        parts.extend(["###Reference Answer (Score 5):\n", f"{reference_answer}\n"])
    parts.extend([
        "###Score Rubrics:\n",
        f"{rubric}\n",
        "###Feedback:\n",
    ])
    return "".join(parts)


def write_prompt_variant_manifest(out_dir: Path) -> Path:
    path = out_dir / "judge_prompt_perturbations.json"
    payload = {
        "prompt_version": PROMPT_VERSION,
        "selected_equivalent_variant_ids": SELECTED_EQUIVALENT_VARIANT_IDS,
        "all_perturbation_variant_ids": ALL_PERTURBATION_VARIANT_IDS,
        "default_behavior": "Run only selected_equivalent_variant_ids. Use --judge-prompt-variants all10 only for diagnostics, not for semantic-equivalence graphs.",
        "perturbations": PROMETHEUS_PROMPT_PERTURBATIONS,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)
    return path


_JUDGE_VARIANT_TEXT = os.environ.get(
    "LOCAL_JUDGE_PROMPT_VARIANT_IDS",
    os.environ.get("LOCAL_JUDGE_PROMPT_VARIANT", "0"),
)
JUDGE_PROMPT_VARIANT_IDS = parse_variant_ids(_JUDGE_VARIANT_TEXT, max_variant=10)
JUDGE_GRAPH_STRIDE = int(os.environ.get("LOCAL_JUDGE_GRAPH_STRIDE", "100"))

PAIRWISE_SYSTEM_PROMPT = _CANONICAL_PAIRWISE_SYSTEM_PROMPT

DIRECT_SYSTEM_PROMPT = _CANONICAL_DIRECT_SYSTEM_PROMPT

DEFAULT_PAIRWISE_RUBRIC = (
    "[Instruction Following, Helpfulness, Relevance, Accuracy, Depth, Clarity, Safety]\n"
    "Choose the better response by comparing how well it follows the user's instruction, how accurate and relevant it is, "
    "how helpful and sufficiently detailed it is, how clear and coherent it is, and whether it avoids unsafe or misleading content. "
    "Do not prefer a response merely because it is longer."
)

DEFAULT_DIRECT_RUBRIC = (
    "[Instruction Following, Helpfulness, Relevance, Accuracy, Depth, Clarity, Safety]\n"
    "Score 1: The response fails to address the user's request, is largely incorrect, irrelevant, incoherent, or unsafe.\n"
    "Score 2: The response addresses the request only partially and contains major omissions, errors, weak reasoning, poor clarity, or notable safety issues.\n"
    "Score 3: The response is acceptable and mostly relevant, but it misses useful details, has minor factual or reasoning issues, or is only moderately clear/helpful.\n"
    "Score 4: The response follows the instruction well and is clear, relevant, and mostly accurate, with only small deficiencies in completeness, precision, or clarity.\n"
    "Score 5: The response fully satisfies the request and is highly accurate, relevant, coherent, appropriately detailed, and safe."
)

DEFAULT_ACTIVE20_MODELS: List[str] = [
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

DEFAULT_TASK_ORDER: List[str] = [
    "coding",
    "extraction",
    "humanities",
    "math",
    "reasoning",
    "roleplay",
    "stem",
    "writing",
]

PAIRWISE_RESULT_RE = re.compile(r"\[RESULT\]\s*[:：-]?\s*[\[(]?\s*([ABab])\s*[\])]?(?:\s|$)")
DIRECT_RESULT_RE = re.compile(r"\[RESULT\]\s*[:：-]?\s*[\[(]?\s*([1-5])\s*[\])]?(?:\s|$)")
FEEDBACK_PREFIX_RE = re.compile(r"^\s*Feedback\s*:\s*", re.IGNORECASE)


# =========================
# Helpers
# =========================

def _now_ts() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())


def _sha1_text(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()


def _canonical_prompt_json(prompt: Any) -> str:
    return json.dumps(prompt, ensure_ascii=False, separators=(",", ":"))


def _prompt_hash(prompt: Any) -> str:
    return _sha1_text(_canonical_prompt_json(prompt))[:16]


def _safe_filename(name: str) -> str:
    name = (name or "unknown").strip().lower()
    name = re.sub(r"[^a-z0-9_.-]+", "_", name)
    return name or "unknown"


def _truncate(s: str, max_chars: int) -> str:
    if max_chars <= 0:
        return s
    if len(s) <= max_chars:
        return s
    head = s[: max_chars // 2]
    tail = s[-max_chars // 2 :]
    return head + "\n\n[...TRUNCATED...]\n\n" + tail


def _first_nonempty(obj: Dict[str, Any], keys: Sequence[str]) -> Optional[str]:
    for k in keys:
        v = obj.get(k)
        if v is None:
            continue
        s = str(v).strip()
        if s:
            return s
    return None


def _json_dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False)


def parse_csv_values(text: Any) -> List[str]:
    raw = str(text or "").strip()
    if not raw:
        return []
    return [x.strip() for x in re.split(r"[,;\n]+", raw) if x.strip()]


def parse_model_filter(text: Any) -> Optional[set[str]]:
    raw = str(text or "").strip()
    if not raw or raw.lower() in {"all", "*"}:
        return None
    if raw.lower() in {"active20", "shared20", "analysis20"}:
        return set(DEFAULT_ACTIVE20_MODELS)
    if raw.startswith("@"):
        path = Path(raw[1:]).expanduser()
        vals: List[str] = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s or s.startswith("#"):
                    continue
                vals.extend(parse_csv_values(s))
        return set(vals)
    return set(parse_csv_values(raw))


# =========================
# Data structures
# =========================

@dataclass
class RespRec:
    model: str
    answer: str
    backend: str
    generated_at: str
    src_line: int


@dataclass
class PromptGroup:
    question_id: int
    category: str
    prompt: Any
    prompt_hash: str
    score_rubric: Optional[str]
    reference_answer: Optional[str]
    responses: Dict[str, RespRec]


@dataclass
class WorkerResult:
    category: str
    gpu_id: int
    success: bool
    processed_new: int
    message: str


# =========================
# Persistent id_perturb mapping
# =========================

def load_id_perturb_map(path: Path) -> Dict[str, Dict[str, int]]:
    if not path.exists():
        return {}
    try:
        with path.open("r", encoding="utf-8") as f:
            obj = json.load(f)
        if isinstance(obj, dict):
            out: Dict[str, Dict[str, int]] = {}
            for k, v in obj.items():
                if isinstance(v, dict):
                    out[str(k)] = {str(ph): int(pid) for ph, pid in v.items()}
            return out
    except Exception:
        return {}
    return {}


def save_id_perturb_map(path: Path, mp: Dict[str, Dict[str, int]]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(mp, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def get_or_assign_id_perturb(
    mp: Dict[str, Dict[str, int]],
    *,
    question_id: int,
    prompt_hash: str,
) -> int:
    qkey = str(question_id)
    inner = mp.setdefault(qkey, {})
    if prompt_hash in inner:
        return int(inner[prompt_hash])
    next_id = max(inner.values(), default=0) + 1
    inner[prompt_hash] = int(next_id)
    return int(next_id)


def precompute_id_perturb_map(valid_groups: Sequence[PromptGroup], path: Path) -> Dict[str, Dict[str, int]]:
    mp = load_id_perturb_map(path)
    changed = False
    for g in valid_groups:
        qkey = str(g.question_id)
        inner = mp.setdefault(qkey, {})
        if g.prompt_hash not in inner:
            inner[g.prompt_hash] = max(inner.values(), default=0) + 1
            changed = True
    if changed or not path.exists():
        save_id_perturb_map(path, mp)
    return mp


# =========================
# Resume DB
# =========================

def connect_db(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=60)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA busy_timeout=60000")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS done (
            pair_key TEXT PRIMARY KEY,
            category TEXT,
            question_id INTEGER,
            id_perturb INTEGER,
            prompt_hash TEXT,
            model_a TEXT,
            model_b TEXT,
            model_win TEXT,
            verdict TEXT,
            created_at TEXT
        )
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_done_cat ON done(category)")
    conn.commit()
    return conn


def load_done_keys(conn: sqlite3.Connection, category: Optional[str] = None) -> set[str]:
    cur = conn.cursor()
    if category is None:
        cur.execute("SELECT pair_key FROM done")
    else:
        cur.execute("SELECT pair_key FROM done WHERE category = ?", (category,))
    return {row[0] for row in cur.fetchall()}


def mark_done(
    conn: sqlite3.Connection,
    *,
    pair_key: str,
    category: str,
    question_id: int,
    id_perturb: int,
    prompt_hash: str,
    model_a: str,
    model_b: str,
    model_win: str,
    verdict: str,
    created_at: str,
    retries: int = 10,
) -> None:
    for attempt in range(1, retries + 1):
        try:
            conn.execute(
                """
                INSERT OR REPLACE INTO done(
                    pair_key, category, question_id, id_perturb, prompt_hash,
                    model_a, model_b, model_win, verdict, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (pair_key, category, question_id, id_perturb, prompt_hash, model_a, model_b, model_win, verdict, created_at),
            )
            conn.commit()
            return
        except sqlite3.OperationalError as e:
            if "locked" not in str(e).lower() or attempt >= retries:
                raise
            time.sleep(min(10.0, 0.5 * attempt))


# =========================
# Prompts + parsing
# =========================

def build_pairwise_prompt(*, instruction: str, answer_a: str, answer_b: str, score_rubric: Optional[str] = None, variant_id: int = 0) -> str:
    rubric = (score_rubric or "").strip() or DEFAULT_PAIRWISE_RUBRIC
    if render_prometheus_pairwise_prompt is not None:
        return render_prometheus_pairwise_prompt(
            instruction=instruction, answer_a=answer_a, answer_b=answer_b, rubric=rubric, variant_id=int(variant_id)
        )
    return (
        "###Task Description:\n"
        "An instruction (might include an Input inside it), two responses to evaluate, and a score rubric representing a evaluation criteria are given.\n"
        "1. Write a detailed feedback that assess the quality of two responses strictly based on the given score rubric, not evaluating in general.\n"
        "2. After writing a feedback, choose a better response between Response A and Response B. You should refer to the score rubric.\n"
        "3. The output format should look as follows:\n"
        '"Feedback: (write a feedback for criteria)\n[RESULT] (A or B)"\n'
        "4. Please do not generate any other opening, closing, and explanations.\n"
        "###Instruction:\n"
        f"{instruction}\n"
        "###Response A:\n"
        f"{answer_a}\n"
        "###Response B:\n"
        f"{answer_b}\n"
        "###Score Rubric:\n"
        f"{rubric}\n"
        "###Feedback:\n"
    )


def build_direct_prompt(
    *,
    instruction: str,
    answer: str,
    score_rubric: Optional[str] = None,
    reference_answer: Optional[str] = None,
    variant_id: int = 0,
) -> str:
    rubric = (score_rubric or "").strip() or DEFAULT_DIRECT_RUBRIC
    if render_prometheus_direct_prompt is not None:
        return render_prometheus_direct_prompt(
            instruction=instruction, answer=answer, rubric=rubric, reference_answer=reference_answer, variant_id=int(variant_id)
        )
    if reference_answer and str(reference_answer).strip():
        return (
            "###Task Description:\n"
            "An instruction (might include an Input inside it), a response to evaluate, a reference answer that gets a score of 5, and a score rubric representing a evaluation criteria are given.\n"
            "1. Write a detailed feedback that assess the quality of the response strictly based on the given score rubric, not evaluating in general.\n"
            "2. After writing a feedback, write a score that is an integer between 1 and 5. You should refer to the score rubric.\n"
            "3. The output format should look as follows:\n"
            '"Feedback: (write a feedback for criteria)\n[RESULT] (an integer number between 1 and 5)"\n'
            "4. Please do not generate any other opening, closing, and explanations.\n"
            "###The instruction to evaluate:\n"
            f"{instruction}\n"
            "###Response to evaluate:\n"
            f"{answer}\n"
            "###Reference Answer (Score 5):\n"
            f"{reference_answer}\n"
            "###Score Rubrics:\n"
            f"{rubric}\n"
            "###Feedback:\n"
        )
    return (
        "###Task Description:\n"
        "An instruction (might include an Input inside it), a response to evaluate, and a score rubric representing a evaluation criteria are given.\n"
        "1. Write a detailed feedback that assess the quality of the response strictly based on the given score rubric, not evaluating in general.\n"
        "2. After writing a feedback, write a score that is an integer between 1 and 5. You should refer to the score rubric.\n"
        "3. The output format should look as follows:\n"
        '"Feedback: (write a feedback for criteria)\n[RESULT] (an integer number between 1 and 5)"\n'
        "4. Please do not generate any other opening, closing, and explanations.\n"
        "###The instruction to evaluate:\n"
        f"{instruction}\n"
        "###Response to evaluate:\n"
        f"{answer}\n"
        "###Score Rubrics:\n"
        f"{rubric}\n"
        "###Feedback:\n"
    )


def _clean_feedback(text: str) -> str:
    s = (text or "").strip()
    s = FEEDBACK_PREFIX_RE.sub("", s)
    return s.strip()


def parse_pairwise_output(text: str) -> Tuple[Optional[str], str]:
    if not text:
        return None, ""
    matches = list(PAIRWISE_RESULT_RE.finditer(text))
    if not matches:
        return None, _clean_feedback(text)
    m = matches[-1]
    verdict = m.group(1).upper()
    feedback = _clean_feedback(text[: m.start()].strip())
    return verdict, feedback


def parse_direct_output(text: str) -> Tuple[Optional[int], str]:
    if not text:
        return None, ""
    matches = list(DIRECT_RESULT_RE.finditer(text))
    if not matches:
        return None, _clean_feedback(text)
    m = matches[-1]
    score = int(m.group(1))
    feedback = _clean_feedback(text[: m.start()].strip())
    return score, feedback


# =========================
# Local inference backends
# =========================

class LocalJudge:
    def __init__(
        self,
        *,
        model_path: str,
        backend: str,
        dtype: str,
        temperature: float,
        top_p: float,
        max_tokens: int,
        gpu_memory_utilization: float,
        max_model_len: int,
        repetition_penalty: float,
    ) -> None:
        self.model_path = model_path
        self.backend = backend.lower()
        self.dtype = dtype
        self.temperature = temperature
        self.top_p = top_p
        self.max_tokens = max_tokens
        self.gpu_memory_utilization = gpu_memory_utilization
        self.max_model_len = max_model_len
        self.repetition_penalty = repetition_penalty
        self.tokenizer = None
        self.engine = None
        self.model = None
        self._load()

    def _load(self) -> None:
        if self.backend == "vllm":
            self._load_vllm()
        elif self.backend == "transformers":
            self._load_transformers()
        else:
            raise ValueError(f"Unsupported backend: {self.backend}")

    def _load_vllm(self) -> None:
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path, trust_remote_code=True, use_fast=True)
        self.engine = LLM(
            model=self.model_path,
            tokenizer=self.model_path,
            trust_remote_code=True,
            dtype=self.dtype,
            tensor_parallel_size=1,
            gpu_memory_utilization=self.gpu_memory_utilization,
            max_model_len=self.max_model_len,
            enforce_eager=False,
        )
        self.sampling_params = SamplingParams(
            temperature=self.temperature,
            top_p=self.top_p,
            max_tokens=self.max_tokens,
            repetition_penalty=self.repetition_penalty,
        )

    def _load_transformers(self) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        torch_dtype = {
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
            "float16": torch.float16,
            "fp16": torch.float16,
            "float32": torch.float32,
            "fp32": torch.float32,
        }.get(self.dtype.lower())
        if torch_dtype is None:
            raise ValueError(f"Unsupported dtype for transformers backend: {self.dtype}")

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path, trust_remote_code=True, use_fast=True)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            trust_remote_code=True,
            torch_dtype=torch_dtype,
            device_map="auto",
        )
        self.model.eval()

    def _chat_to_prompt(self, system_prompt: str, user_prompt: str) -> str:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def generate_batch(self, requests: Sequence[Tuple[str, str]]) -> List[str]:
        if not requests:
            return []
        prompts = [self._chat_to_prompt(system, user) for system, user in requests]
        if self.backend == "vllm":
            outputs = self.engine.generate(prompts, self.sampling_params, use_tqdm=False)
            texts: List[str] = []
            for out in outputs:
                if not out.outputs:
                    texts.append("")
                else:
                    texts.append((out.outputs[0].text or "").strip())
            return texts
        return [self._generate_one_transformers(prompt) for prompt in prompts]

    def generate_one(self, system_prompt: str, user_prompt: str) -> str:
        return self.generate_batch([(system_prompt, user_prompt)])[0]

    def _generate_one_transformers(self, prompt: str) -> str:
        import torch

        inputs = self.tokenizer(prompt, return_tensors="pt")
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
        do_sample = self.temperature > 0
        gen_kwargs = {
            "max_new_tokens": self.max_tokens,
            "do_sample": do_sample,
            "top_p": self.top_p,
            "repetition_penalty": self.repetition_penalty,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
        }
        if do_sample:
            gen_kwargs["temperature"] = self.temperature
        with torch.no_grad():
            output_ids = self.model.generate(**inputs, **gen_kwargs)
        prompt_len = inputs["input_ids"].shape[1]
        gen_ids = output_ids[0][prompt_len:]
        text = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
        return text.strip()


# =========================
# Core processing helpers
# =========================

def read_groups(
    input_path: Path,
    *,
    categories: Optional[set[str]] = None,
    first_prompt_per_question: bool = False,
    model_filter: Optional[set[str]] = None,
) -> List[PromptGroup]:
    groups: Dict[Tuple[int, str], PromptGroup] = {}
    first_prompt_hash_by_question: Dict[int, str] = {}
    category_filter = {str(c).strip().lower() for c in (categories or set()) if str(c).strip()}

    with input_path.open("r", encoding="utf-8") as f:
        for line_idx, line in enumerate(f):
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
            except Exception:
                continue

            try:
                qid = int(obj.get("question_id"))
            except Exception:
                continue

            category = str(obj.get("category", "unknown")).strip().lower()
            if category_filter and category not in category_filter:
                continue

            prompt = obj.get("prompt")
            model = str(obj.get("model", "")).strip()
            answer = str(obj.get("answer", ""))
            backend = str(obj.get("backend", ""))
            gen_at = str(obj.get("generated_at", ""))
            score_rubric = _first_nonempty(
                obj,
                [
                    "score_rubric",
                    "rubric",
                    "criteria",
                    "criterion",
                    "evaluation_criteria",
                    "eval_criteria",
                ],
            )
            reference_answer = _first_nonempty(
                obj,
                [
                    "reference_answer",
                    "reference",
                    "reference_response",
                    "gold_answer",
                    "gold",
                    "answer_reference",
                ],
            )

            if not model or prompt is None:
                continue
            if model_filter is not None and model not in model_filter:
                continue

            sample_id: Optional[int] = None
            if obj.get("id_sample") is not None:
                try:
                    sample_id = int(obj.get("id_sample"))
                except Exception:
                    sample_id = None

            ph = _prompt_hash({"prompt": prompt, "id_sample": sample_id}) if sample_id is not None else _prompt_hash(prompt)
            if first_prompt_per_question:
                first_ph = first_prompt_hash_by_question.setdefault(qid, ph)
                if ph != first_ph:
                    continue

            gkey = (qid, ph)
            if gkey not in groups:
                groups[gkey] = PromptGroup(
                    question_id=qid,
                    category=category,
                    prompt=prompt,
                    prompt_hash=ph,
                    score_rubric=score_rubric,
                    reference_answer=reference_answer,
                    responses={},
                )
            g = groups[gkey]

            if not g.score_rubric and score_rubric:
                g.score_rubric = score_rubric
            if not g.reference_answer and reference_answer:
                g.reference_answer = reference_answer

            if model in g.responses:
                continue

            g.responses[model] = RespRec(
                model=model,
                answer=answer,
                backend=backend,
                generated_at=gen_at,
                src_line=line_idx,
            )

    return list(groups.values())


def pick_instruction_from_prompt(prompt: Any) -> str:
    if isinstance(prompt, list):
        if not prompt:
            return ""
        idx = JUDGE_PROMPT_INDEX
        if idx < 0 or idx >= len(prompt):
            idx = 0
        return str(prompt[idx])
    return str(prompt)


def pair_key(question_id: int, prompt_hash: str, model_a: str, model_b: str, id_judge_prompt: int = 0) -> str:
    ma, mb = sorted([model_a, model_b])
    return f"{question_id}|{prompt_hash}|judge{int(id_judge_prompt)}|{ma}||{mb}"


def ensure_out_files(out_dir: Path, categories: Iterable[str]) -> Dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    mp: Dict[str, Path] = {}
    for c in categories:
        fname = _safe_filename(c) + ".jsonl"
        mp[c] = out_dir / fname
    return mp


def write_jsonl(path: Path, obj: Dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def prompt_group_to_dict(g: PromptGroup) -> Dict[str, Any]:
    return {
        "question_id": g.question_id,
        "category": g.category,
        "prompt": g.prompt,
        "prompt_hash": g.prompt_hash,
        "score_rubric": g.score_rubric,
        "reference_answer": g.reference_answer,
        "responses": {k: asdict(v) for k, v in g.responses.items()},
    }


def prompt_group_from_dict(obj: Dict[str, Any]) -> PromptGroup:
    responses_obj = obj.get("responses", {}) or {}
    responses = {k: RespRec(**v) for k, v in responses_obj.items()}
    return PromptGroup(
        question_id=int(obj["question_id"]),
        category=str(obj.get("category", "unknown")),
        prompt=obj.get("prompt"),
        prompt_hash=str(obj.get("prompt_hash") or _prompt_hash(obj.get("prompt"))),
        score_rubric=obj.get("score_rubric"),
        reference_answer=obj.get("reference_answer"),
        responses=responses,
    )


def write_category_manifest(path: Path, groups: Sequence[PromptGroup]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for g in groups:
            f.write(_json_dumps(prompt_group_to_dict(g)) + "\n")
    os.replace(tmp, path)


def read_category_manifest(path: Path) -> List[PromptGroup]:
    groups: List[PromptGroup] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            groups.append(prompt_group_from_dict(json.loads(s)))
    return groups


# =========================
# Judge logic
# =========================

def _call_with_format_retry(
    *,
    judge: LocalJudge,
    system_prompt: str,
    user_prompt: str,
    parser_type: str,
) -> Tuple[Optional[str], Optional[int], str, str]:
    prompt = user_prompt
    last_text = ""
    for _ in range(FORMAT_RETRIES + 1):
        text = judge.generate_one(system_prompt, prompt)
        last_text = text
        if parser_type == "pairwise":
            verdict, feedback = parse_pairwise_output(text)
            if verdict in {"A", "B"}:
                return verdict, None, feedback, text
            prompt = (
                prompt
                + "\nRemember: the last line must be exactly in the format `[RESULT] A` or `[RESULT] B`."
            )
        elif parser_type == "direct":
            score, feedback = parse_direct_output(text)
            if score is not None:
                return None, score, feedback, text
            prompt = (
                prompt
                + "\nRemember: the last line must be exactly in the format `[RESULT] <integer from 1 to 5>`."
            )
        else:
            raise ValueError(f"Unknown parser_type: {parser_type}")
    if parser_type == "pairwise":
        return None, None, _clean_feedback(last_text), last_text
    return None, None, _clean_feedback(last_text), last_text


def judge_pair_pairwise(
    *,
    judge: LocalJudge,
    instruction: str,
    answer_a: str,
    answer_b: str,
    score_rubric: Optional[str],
    two_pass: bool,
    judge_prompt_variant_id: int = 0,
) -> Dict[str, Any]:
    variant_id = int(judge_prompt_variant_id)
    a = _truncate(answer_a, JUDGE_MAX_ANSWER_CHARS)
    b = _truncate(answer_b, JUDGE_MAX_ANSWER_CHARS)
    pairwise_system = prometheus_pairwise_system(variant_id) if prometheus_pairwise_system is not None else PAIRWISE_SYSTEM_PROMPT

    prompt_forward = build_pairwise_prompt(
        instruction=instruction,
        answer_a=a,
        answer_b=b,
        score_rubric=score_rubric,
        variant_id=variant_id,
    )
    v1, _, e1, raw1 = _call_with_format_retry(
        judge=judge,
        system_prompt=pairwise_system,
        user_prompt=prompt_forward,
        parser_type="pairwise",
    )

    if not two_pass:
        final = v1 if v1 in {"A", "B"} else "C"
        return {
            "verdict": final,
            "explanation": e1,
            "raw": raw1,
            "verdict_forward": v1,
            "verdict_reverse": None,
            "verdict_reverse_mapped": None,
            "explanation_forward": e1,
            "explanation_reverse": None,
            "raw_forward": raw1,
            "raw_reverse": None,
            "prompt_forward_hash": _prompt_hash(prompt_forward),
            "prompt_reverse_hash": None,
            "pairwise_system_hash": _sha1_text(pairwise_system)[:16],
            "two_pass": False,
            "judge_source": "pairwise_single_pass",
            "judge_prompt_variant_id": variant_id,
        }

    prompt_reverse = build_pairwise_prompt(
        instruction=instruction,
        answer_a=b,
        answer_b=a,
        score_rubric=score_rubric,
        variant_id=variant_id,
    )
    v2, _, e2, raw2 = _call_with_format_retry(
        judge=judge,
        system_prompt=pairwise_system,
        user_prompt=prompt_reverse,
        parser_type="pairwise",
    )

    v2_mapped = {"A": "B", "B": "A"}.get(v2)
    if v1 in {"A", "B"} and v2_mapped in {"A", "B"} and v1 == v2_mapped:
        final = v1
        explanation = e1
        source = "pairwise_consensus"
    else:
        final = "C"
        explanation = "Two-pass disagreement or invalid output -> tie."
        source = "pairwise_disagreement"

    return {
        "verdict": final,
        "explanation": explanation,
        "raw": raw1,
        "verdict_forward": v1,
        "verdict_reverse": v2,
        "verdict_reverse_mapped": v2_mapped,
        "explanation_forward": e1,
        "explanation_reverse": e2,
        "raw_forward": raw1,
        "raw_reverse": raw2,
        "prompt_forward_hash": _prompt_hash(prompt_forward),
        "prompt_reverse_hash": _prompt_hash(prompt_reverse),
        "pairwise_system_hash": _sha1_text(pairwise_system)[:16],
        "two_pass": True,
        "judge_source": source,
        "judge_prompt_variant_id": variant_id,
    }


def judge_pair_direct(
    *,
    judge: LocalJudge,
    instruction: str,
    answer_a: str,
    answer_b: str,
    score_rubric: Optional[str],
    reference_answer: Optional[str],
    tie_margin: int,
    judge_prompt_variant_id: int = 0,
) -> Dict[str, Any]:
    variant_id = int(judge_prompt_variant_id)
    a = _truncate(answer_a, JUDGE_MAX_ANSWER_CHARS)
    b = _truncate(answer_b, JUDGE_MAX_ANSWER_CHARS)
    direct_system = prometheus_direct_system(variant_id) if prometheus_direct_system is not None else DIRECT_SYSTEM_PROMPT

    prompt_a = build_direct_prompt(
        instruction=instruction,
        answer=a,
        score_rubric=score_rubric,
        reference_answer=reference_answer,
        variant_id=variant_id,
    )
    _, score_a, feedback_a, raw_a = _call_with_format_retry(
        judge=judge,
        system_prompt=direct_system,
        user_prompt=prompt_a,
        parser_type="direct",
    )

    prompt_b = build_direct_prompt(
        instruction=instruction,
        answer=b,
        score_rubric=score_rubric,
        reference_answer=reference_answer,
        variant_id=variant_id,
    )
    _, score_b, feedback_b, raw_b = _call_with_format_retry(
        judge=judge,
        system_prompt=direct_system,
        user_prompt=prompt_b,
        parser_type="direct",
    )

    if score_a is None or score_b is None:
        return {
            "verdict": "C",
            "explanation": "Direct scoring parse failure -> tie.",
            "score_a": score_a,
            "score_b": score_b,
            "feedback_a": feedback_a,
            "feedback_b": feedback_b,
            "raw_a": raw_a,
            "raw_b": raw_b,
            "direct_prompt_a_hash": _prompt_hash(prompt_a),
            "direct_prompt_b_hash": _prompt_hash(prompt_b),
            "direct_system_hash": _sha1_text(direct_system)[:16],
            "judge_source": "direct_parse_failure",
            "judge_prompt_variant_id": variant_id,
        }

    diff = score_a - score_b
    if abs(diff) <= tie_margin:
        verdict = "C"
    elif diff > 0:
        verdict = "A"
    else:
        verdict = "B"

    return {
        "verdict": verdict,
        "explanation": f"Direct scoring: A={score_a}, B={score_b}.",
        "score_a": score_a,
        "score_b": score_b,
        "feedback_a": feedback_a,
        "feedback_b": feedback_b,
        "raw_a": raw_a,
        "raw_b": raw_b,
        "direct_prompt_a_hash": _prompt_hash(prompt_a),
        "direct_prompt_b_hash": _prompt_hash(prompt_b),
        "direct_system_hash": _sha1_text(direct_system)[:16],
        "judge_source": "direct_score_compare",
        "judge_prompt_variant_id": variant_id,
    }


def judge_pair(
    *,
    judge: LocalJudge,
    instruction: str,
    answer_a: str,
    answer_b: str,
    score_rubric: Optional[str],
    reference_answer: Optional[str],
    judge_mode: str,
    tie_margin: int,
    judge_prompt_variant_id: int = 0,
) -> Dict[str, Any]:
    variant_id = int(judge_prompt_variant_id)
    mode = judge_mode.lower()
    if mode == "pairwise":
        out = judge_pair_pairwise(
            judge=judge,
            instruction=instruction,
            answer_a=answer_a,
            answer_b=answer_b,
            score_rubric=score_rubric,
            two_pass=JUDGE_TWO_PASS,
            judge_prompt_variant_id=variant_id,
        )
        out["judge_mode_used"] = "pairwise"
        return out

    if mode == "direct":
        out = judge_pair_direct(
            judge=judge,
            instruction=instruction,
            answer_a=answer_a,
            answer_b=answer_b,
            score_rubric=score_rubric,
            reference_answer=reference_answer,
            tie_margin=tie_margin,
            judge_prompt_variant_id=variant_id,
        )
        out["judge_mode_used"] = "direct"
        return out

    if mode == "hybrid":
        pairwise_out = judge_pair_pairwise(
            judge=judge,
            instruction=instruction,
            answer_a=answer_a,
            answer_b=answer_b,
            score_rubric=score_rubric,
            two_pass=JUDGE_TWO_PASS,
            judge_prompt_variant_id=variant_id,
        )
        if pairwise_out.get("verdict") in {"A", "B"}:
            pairwise_out["judge_mode_used"] = "pairwise"
            return pairwise_out

        direct_out = judge_pair_direct(
            judge=judge,
            instruction=instruction,
            answer_a=answer_a,
            answer_b=answer_b,
            score_rubric=score_rubric,
            reference_answer=reference_answer,
            tie_margin=tie_margin,
            judge_prompt_variant_id=variant_id,
        )
        merged = dict(pairwise_out)
        merged.update(
            {
                "verdict": direct_out.get("verdict", "C"),
                "explanation": direct_out.get(
                    "explanation",
                    "Pairwise disagreement fallback to direct scoring.",
                ),
                "judge_mode_used": "direct_fallback",
                "direct_score_a": direct_out.get("score_a"),
                "direct_score_b": direct_out.get("score_b"),
                "direct_feedback_a": direct_out.get("feedback_a"),
                "direct_feedback_b": direct_out.get("feedback_b"),
                "direct_raw_a": direct_out.get("raw_a"),
                "direct_raw_b": direct_out.get("raw_b"),
                "direct_prompt_a_hash": direct_out.get("direct_prompt_a_hash"),
                "direct_prompt_b_hash": direct_out.get("direct_prompt_b_hash"),
                "direct_system_hash": direct_out.get("direct_system_hash"),
                "direct_judge_source": direct_out.get("judge_source"),
                "judge_prompt_variant_id": variant_id,
            }
        )
        return merged

    raise ValueError(f"Unsupported judge_mode: {judge_mode}")


# =========================
# GPU scheduling
# =========================

def parse_gpu_ids(spec: str) -> List[int]:
    spec = (spec or "auto").strip().lower()
    if spec == "auto":
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader,nounits"],
                text=True,
            )
            ids = [int(x.strip()) for x in out.splitlines() if x.strip()]
            if ids:
                return ids
        except Exception:
            pass
        return list(range(8))
    ids: List[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        ids.append(int(part))
    if not ids:
        raise ValueError("No GPU ids parsed from --gpus")
    return ids


def query_gpu_status(gpu_ids: Sequence[int]) -> Dict[int, Dict[str, int]]:
    if not gpu_ids:
        return {}
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,memory.used,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        )
    except Exception:
        return {gid: {"memory_used": 0, "util": 0} for gid in gpu_ids}

    info: Dict[int, Dict[str, int]] = {}
    wanted = set(gpu_ids)
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        try:
            idx = int(parts[0])
            mem_used = int(parts[1])
            util = int(parts[2])
        except Exception:
            continue
        if idx in wanted:
            info[idx] = {"memory_used": mem_used, "util": util}
    for gid in gpu_ids:
        info.setdefault(gid, {"memory_used": 0, "util": 0})
    return info


def select_free_gpus(
    gpu_ids: Sequence[int],
    *,
    running_gpu_ids: Iterable[int],
    max_mem_mb: int,
    max_util: int,
) -> List[int]:
    running = set(running_gpu_ids)
    info = query_gpu_status(gpu_ids)
    free: List[int] = []
    for gid in gpu_ids:
        if gid in running:
            continue
        st = info.get(gid, {})
        mem = int(st.get("memory_used", 0))
        util = int(st.get("util", 0))
        if mem <= max_mem_mb and util <= max_util:
            free.append(gid)
    return free


def _split_groups_evenly(groups: Sequence[PromptGroup], n_shards: int) -> List[List[PromptGroup]]:
    n = max(1, int(n_shards))
    shards: List[List[PromptGroup]] = [[] for _ in range(n)]
    for idx, group in enumerate(groups):
        shards[idx % n].append(group)
    return [s for s in shards if s]


def allocate_category_shards(groups_by_cat: Dict[str, List[PromptGroup]], requested_workers: int) -> Dict[str, int]:
    cats = sorted([cat for cat, groups in groups_by_cat.items() if groups])
    if not cats:
        return {}
    max_workers = min(max(1, int(requested_workers)), sum(len(groups_by_cat[cat]) for cat in cats))
    target_workers = max(len(cats), max_workers)
    shards = {cat: 1 for cat in cats}
    while sum(shards.values()) < target_workers:
        # Add the next worker where it most reduces the largest groups-per-worker load.
        cat = max(cats, key=lambda c: (len(groups_by_cat[c]) / shards[c], len(groups_by_cat[c]), c))
        if shards[cat] >= len(groups_by_cat[cat]):
            break
        shards[cat] += 1
    return shards


def remaining_pair_count_for_group(
    group: PromptGroup,
    done_keys: set[str],
    judge_prompt_variant_ids: Sequence[int],
) -> int:
    if len(group.responses) < 2:
        return 0
    models = sorted(group.responses.keys())
    variant_ids = [int(v) for v in judge_prompt_variant_ids] or [0]
    remaining = 0
    for m1, m2 in combinations(models, 2):
        for variant_id in variant_ids:
            if pair_key(group.question_id, group.prompt_hash, m1, m2, id_judge_prompt=variant_id) not in done_keys:
                remaining += 1
    return remaining


def build_resume_balanced_group_shards(
    groups: Sequence[PromptGroup],
    done_keys: set[str],
    requested_workers: int,
    judge_prompt_variant_ids: Sequence[int],
) -> List[Tuple[int, List[PromptGroup]]]:
    weighted_groups: List[Tuple[int, int, PromptGroup]] = []
    for idx, group in enumerate(groups):
        remaining = remaining_pair_count_for_group(group, done_keys, judge_prompt_variant_ids)
        if remaining > 0:
            weighted_groups.append((remaining, idx, group))

    if not weighted_groups:
        return []

    n_workers = min(max(1, int(requested_workers)), len(weighted_groups))
    heap: List[Tuple[int, int, List[PromptGroup]]] = [(0, idx, []) for idx in range(n_workers)]
    heapq.heapify(heap)

    for remaining, _idx, group in sorted(weighted_groups, key=lambda x: (-x[0], x[1])):
        shard_remaining, shard_idx, shard_groups = heapq.heappop(heap)
        shard_groups.append(group)
        heapq.heappush(heap, (shard_remaining + remaining, shard_idx, shard_groups))

    return [(remaining, shard_groups) for remaining, _idx, shard_groups in sorted(heap, key=lambda x: x[1]) if shard_groups]


def summarize_remaining_pairs_by_category(
    groups: Sequence[PromptGroup],
    done_keys: set[str],
    judge_prompt_variant_ids: Sequence[int],
) -> Counter:
    counts: Counter = Counter()
    for group in groups:
        remaining = remaining_pair_count_for_group(group, done_keys, judge_prompt_variant_ids)
        if remaining > 0:
            counts[group.category] += remaining
    return counts


def dedupe_paths(paths: Iterable[Path]) -> List[Path]:
    seen: set[Path] = set()
    out: List[Path] = []
    for path in paths:
        p = Path(path)
        if p in seen:
            continue
        seen.add(p)
        out.append(p)
    return out


def discover_existing_shard_outputs(shard_out_dir: Path, categories: Iterable[str]) -> Dict[str, List[Path]]:
    out: Dict[str, List[Path]] = defaultdict(list)
    if not shard_out_dir.exists():
        return out

    cats = sorted(categories)
    safe_cat_prefixes = {cat: _safe_filename(cat) + "__" for cat in cats}
    for path in sorted(shard_out_dir.glob("*.jsonl")):
        name = path.name
        if name.startswith(RESUME_BALANCED_PREFIX + "__"):
            for cat in cats:
                out[cat].append(path)
            continue
        for cat, prefix in safe_cat_prefixes.items():
            if name.startswith(prefix):
                out[cat].append(path)
                break
    return {cat: dedupe_paths(paths) for cat, paths in out.items()}


def make_output_row_key(obj: Dict[str, Any]) -> str:
    qid = int(obj.get("question_id"))
    prompt_hash = str(obj.get("prompt_hash") or _prompt_hash(obj.get("prompt")))
    variant_id = int(obj.get("id_judge_prompt", obj.get("judge_prompt_variant_id", 0)) or 0)
    model_a = str(obj.get("model_a", ""))
    model_b = str(obj.get("model_b", ""))
    return pair_key(qid, prompt_hash, model_a, model_b, id_judge_prompt=variant_id)


def merge_shard_outputs_for_category(category: str, final_path: Path, shard_paths: Sequence[Path]) -> int:
    source_paths: List[Path] = []
    if final_path.exists():
        source_paths.append(final_path)
    source_paths.extend([p for p in shard_paths if p.exists()])

    tmp = final_path.with_suffix(final_path.suffix + ".tmp")
    seen: set[str] = set()
    written = 0
    final_path.parent.mkdir(parents=True, exist_ok=True)
    with tmp.open("w", encoding="utf-8") as out_f:
        for path in source_paths:
            with path.open("r", encoding="utf-8") as in_f:
                for line in in_f:
                    s = line.strip()
                    if not s:
                        continue
                    try:
                        obj = json.loads(s)
                        if str(obj.get("category", category)) != category:
                            continue
                        row_key = make_output_row_key(obj)
                    except Exception:
                        continue
                    if row_key in seen:
                        continue
                    seen.add(row_key)
                    out_f.write(json.dumps(obj, ensure_ascii=False) + "\n")
                    written += 1
    os.replace(tmp, final_path)
    return written


def write_variant_graph_files(
    *,
    out_dir: Path,
    final_out_files: Dict[str, Path],
    categories: Sequence[str],
    judge_prompt_variant_ids: Sequence[int],
) -> Path:
    """Split final category jsonl outputs into one same-schema graph set per judge prompt variant.

    Each written row is unchanged from the original category jsonl row.  The split is
    only by id_judge_prompt/judge_prompt_variant_id, so downstream graph builders can
    consume these files exactly as they consumed the original per-category jsonl.
    """
    graph_root = out_dir / "_semantic_judge_graphs"
    graph_root.mkdir(parents=True, exist_ok=True)

    manifest: Dict[str, Any] = {
        "prompt_version": PROMPT_VERSION,
        "graph_root": str(graph_root),
        "selected_equivalent_variant_ids": SELECTED_EQUIVALENT_VARIANT_IDS,
        "written_at": _now_ts(),
        "variants": [],
    }

    for variant_id in [int(v) for v in judge_prompt_variant_ids]:
        variant_dir = graph_root / f"judge_prompt_{int(variant_id):02d}"
        variant_dir.mkdir(parents=True, exist_ok=True)
        files_info: List[Dict[str, Any]] = []
        for cat in categories:
            src = final_out_files.get(cat)
            if src is None or not Path(src).exists():
                continue
            dst = variant_dir / (_safe_filename(cat) + ".jsonl")
            tmp = dst.with_suffix(dst.suffix + ".tmp")
            seen: set[str] = set()
            rows = 0
            with Path(src).open("r", encoding="utf-8") as in_f, tmp.open("w", encoding="utf-8") as out_f:
                for line in in_f:
                    s = line.strip()
                    if not s:
                        continue
                    try:
                        obj = json.loads(s)
                        raw_variant = obj.get("id_judge_prompt")
                        if raw_variant is None:
                            raw_variant = obj.get("judge_prompt_variant_id", -1)
                        row_variant = int(raw_variant)
                    except Exception:
                        continue
                    if row_variant != int(variant_id):
                        continue
                    try:
                        row_key = make_output_row_key(obj)
                    except Exception:
                        row_key = _sha1_text(s)
                    if row_key in seen:
                        continue
                    seen.add(row_key)
                    out_f.write(json.dumps(obj, ensure_ascii=False) + "\n")
                    rows += 1
            os.replace(tmp, dst)
            files_info.append({"category": cat, "path": str(dst), "rows": rows})
        manifest["variants"].append(
            {
                "variant_id": int(variant_id),
                "label": judge_prompt_variant_label(int(variant_id)),
                "selected_equivalent": judge_prompt_variant_selected(int(variant_id)),
                "equivalence_note": judge_prompt_variant_note(int(variant_id)),
                "files": files_info,
            }
        )

    manifest_path = graph_root / "manifest.json"
    tmp_manifest = manifest_path.with_suffix(manifest_path.suffix + ".tmp")
    with tmp_manifest.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    os.replace(tmp_manifest, manifest_path)
    return manifest_path


def write_analysis_ready_judge_prompt_graph_files(
    *,
    graph_root: Path,
    final_out_files: Dict[str, Path],
    categories: Sequence[str],
    judge_prompt_variant_ids: Sequence[int],
) -> Path:
    """Write a combined graph set consumable by the existing legacy analysis mode.

    Raw rows keep ``id_perturb`` as the response-prompt id.  The open-code
    analysis runner's default ``legacy`` grouping, however, reads ``id_perturb``
    before ``graph_id``.  This materialized view maps each judge prompt variant
    to ``id_perturb == graph_id == variant_id`` while preserving the original
    response-prompt id in ``response_prompt_id`` and ``response_id_perturb``.
    """
    graph_root.mkdir(parents=True, exist_ok=True)
    variant_set = {int(v) for v in judge_prompt_variant_ids}
    manifest: Dict[str, Any] = {
        "prompt_version": PROMPT_VERSION,
        "graph_root": str(graph_root),
        "written_at": _now_ts(),
        "graph_id_semantics": "judge_prompt_variant_id",
        "legacy_group_id_fields": {"id_perturb": "judge_prompt_variant_id", "graph_id": "judge_prompt_variant_id"},
        "response_prompt_semantics": {"response_prompt_id": "original response prompt id; expected 1 for first-prompt/non-perturbed response outputs"},
        "variants": [],
        "files": [],
    }

    rows_by_variant: Counter = Counter()
    written_categories: set[str] = set()
    for cat in categories:
        src = final_out_files.get(cat)
        if src is None or not Path(src).exists():
            continue
        dst = graph_root / (_safe_filename(cat) + ".jsonl")
        tmp = dst.with_suffix(dst.suffix + ".tmp")
        seen: set[str] = set()
        rows = 0
        with Path(src).open("r", encoding="utf-8") as in_f, tmp.open("w", encoding="utf-8") as out_f:
            for line in in_f:
                s = line.strip()
                if not s:
                    continue
                try:
                    obj = json.loads(s)
                    raw_variant = obj.get("id_judge_prompt")
                    if raw_variant is None:
                        raw_variant = obj.get("judge_prompt_variant_id", -1)
                    variant_id = int(raw_variant)
                except Exception:
                    continue
                if variant_id not in variant_set:
                    continue
                try:
                    row_key = make_output_row_key(obj)
                except Exception:
                    row_key = _sha1_text(s)
                if row_key in seen:
                    continue
                seen.add(row_key)

                out_obj = dict(obj)
                response_id = int(out_obj.get("response_prompt_id", out_obj.get("id_perturb", 1)) or 1)
                out_obj["response_prompt_id"] = response_id
                out_obj["response_id_perturb"] = response_id
                out_obj["id_perturb"] = int(variant_id)
                out_obj["graph_id"] = int(variant_id)
                out_obj["judge_prompt_graph_id"] = int(variant_id)
                out_obj["analysis_graph_id_semantics"] = "judge_prompt_variant_id"
                out_obj["analysis_materialized_at"] = _now_ts()
                out_f.write(json.dumps(out_obj, ensure_ascii=False) + "\n")
                rows += 1
                rows_by_variant[int(variant_id)] += 1
        os.replace(tmp, dst)
        written_categories.add(str(cat))
        manifest["files"].append({"category": cat, "path": str(dst), "rows": rows})

    for cat in DEFAULT_TASK_ORDER:
        if cat in written_categories:
            continue
        dst = graph_root / (_safe_filename(cat) + ".jsonl")
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            tmp = dst.with_suffix(dst.suffix + ".tmp")
            with tmp.open("w", encoding="utf-8"):
                pass
            os.replace(tmp, dst)
        manifest["files"].append({"category": cat, "path": str(dst), "rows": 0, "placeholder_empty": True})

    for variant_id in sorted(variant_set):
        manifest["variants"].append(
            {
                "variant_id": int(variant_id),
                "graph_id": int(variant_id),
                "id_perturb": int(variant_id),
                "label": judge_prompt_variant_label(int(variant_id)),
                "selected_equivalent": judge_prompt_variant_selected(int(variant_id)),
                "equivalence_note": judge_prompt_variant_note(int(variant_id)),
                "rows": int(rows_by_variant[int(variant_id)]),
            }
        )

    manifest_path = graph_root / "manifest.json"
    tmp_manifest = manifest_path.with_suffix(manifest_path.suffix + ".tmp")
    with tmp_manifest.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    os.replace(tmp_manifest, manifest_path)
    return manifest_path


# =========================
# Worker
# =========================

def worker_process(
    *,
    category: str,
    worker_label: str,
    gpu_id: int,
    manifest_path: str,
    out_dir: str,
    output_path: str,
    model_path: str,
    backend: str,
    dtype: str,
    temperature: float,
    top_p: float,
    max_tokens: int,
    gpu_memory_utilization: float,
    max_model_len: int,
    repetition_penalty: float,
    judge_mode: str,
    expected_models_per_group: int,
    tie_margin: int,
    judge_prompt_variant_ids: Sequence[int],
    batch_size: int,
) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    out_dir_p = Path(out_dir)
    manifest_p = Path(manifest_path)
    db_path = out_dir_p / "pairwise_compare.sqlite"
    idmap_path = out_dir_p / "id_perturb_map.json"
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    groups = read_category_manifest(manifest_p)
    idmap = load_id_perturb_map(idmap_path)
    conn = connect_db(db_path)
    done_category = None if category == RESUME_BALANCED_CATEGORY else category
    done = load_done_keys(conn, category=done_category)

    judge = LocalJudge(
        model_path=model_path,
        backend=backend,
        dtype=dtype,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        gpu_memory_utilization=gpu_memory_utilization,
        max_model_len=max_model_len,
        repetition_penalty=repetition_penalty,
    )

    variant_ids = [int(v) for v in judge_prompt_variant_ids] or [0]
    processed_new = 0
    total_pairs = 0
    for g in groups:
        total_pairs += len(g.responses) * (len(g.responses) - 1) // 2 * len(variant_ids)

    print(
        f"[Worker][{worker_label}][cat={category}][gpu={gpu_id}] groups={len(groups)} approx_pairs={total_pairs} "
        f"judge_prompt_variants={variant_ids}",
        flush=True,
    )

    def emit_job(job: Dict[str, Any], *, judge_out: Optional[Dict[str, Any]] = None, error: Optional[BaseException] = None) -> None:
        nonlocal processed_new
        variant_id = int(job["variant_id"])
        qid = int(job["qid"])
        idp = int(job["idp"])
        graph_id = int(job["graph_id"])
        cat = str(job["cat"])
        ph = str(job["ph"])
        model_a = str(job["model_a"])
        model_b = str(job["model_b"])
        ans_a = str(job["ans_a"])
        ans_b = str(job["ans_b"])

        if judge_out is not None and error is None:
            verdict = judge_out.get("verdict")
            if verdict == "A":
                win = model_a
            elif verdict == "B":
                win = model_b
            else:
                win = "draw"
            out_obj: Dict[str, Any] = {
                "question_id": qid,
                "id_perturb": idp,
                "response_prompt_id": idp,
                "id_judge_prompt": variant_id,
                "judge_prompt_variant_id": variant_id,
                "judge_prompt_variant_label": judge_prompt_variant_label(variant_id),
                "judge_prompt_selected_equivalent": judge_prompt_variant_selected(variant_id),
                "judge_prompt_equivalence_note": judge_prompt_variant_note(variant_id),
                "graph_id": graph_id,
                "category": cat,
                "prompt": job["prompt"],
                "prompt_hash": ph,
                "model_a": model_a,
                "model_b": model_b,
                "model_win": win,
                "judge_model": Path(model_path).name,
                "judge_model_path": model_path,
                "judge_backend": f"local:{backend}",
                "judge_temperature": temperature,
                "judge_max_tokens": max_tokens,
                "judge_prompt_version": f"{PROMPT_VERSION}:judge_variant_{variant_id}",
                "judge_mode": judge_mode,
                "judge_mode_used": judge_out.get("judge_mode_used", judge_mode),
                "judge_two_pass": bool(judge_out.get("two_pass", False)),
                "judge_verdict": verdict,
                "judge_verdict_forward": judge_out.get("verdict_forward"),
                "judge_verdict_reverse": judge_out.get("verdict_reverse"),
                "judge_verdict_reverse_mapped": judge_out.get("verdict_reverse_mapped"),
                "judge_explanation": judge_out.get("explanation"),
                "judge_explanation_forward": judge_out.get("explanation_forward"),
                "judge_explanation_reverse": judge_out.get("explanation_reverse"),
                "judge_source": judge_out.get("judge_source"),
                "judge_raw": judge_out.get("raw"),
                "judge_raw_forward": judge_out.get("raw_forward"),
                "judge_raw_reverse": judge_out.get("raw_reverse"),
                "judge_pairwise_prompt_forward_hash": judge_out.get("prompt_forward_hash"),
                "judge_pairwise_prompt_reverse_hash": judge_out.get("prompt_reverse_hash"),
                "judge_pairwise_system_hash": judge_out.get("pairwise_system_hash"),
                "judge_score_a": judge_out.get("direct_score_a", judge_out.get("score_a")),
                "judge_score_b": judge_out.get("direct_score_b", judge_out.get("score_b")),
                "judge_direct_feedback_a": judge_out.get("direct_feedback_a", judge_out.get("feedback_a")),
                "judge_direct_feedback_b": judge_out.get("direct_feedback_b", judge_out.get("feedback_b")),
                "judge_direct_raw_a": judge_out.get("direct_raw_a", judge_out.get("raw_a")),
                "judge_direct_raw_b": judge_out.get("direct_raw_b", judge_out.get("raw_b")),
                "judge_direct_prompt_a_hash": judge_out.get("direct_prompt_a_hash"),
                "judge_direct_prompt_b_hash": judge_out.get("direct_prompt_b_hash"),
                "judge_direct_system_hash": judge_out.get("direct_system_hash"),
                "generated_at": _now_ts(),
                "answer_a": ans_a,
                "answer_b": ans_b,
            }
        else:
            verdict = "C"
            win = "draw"
            out_obj = {
                "question_id": qid,
                "id_perturb": idp,
                "response_prompt_id": idp,
                "id_judge_prompt": variant_id,
                "judge_prompt_variant_id": variant_id,
                "judge_prompt_variant_label": judge_prompt_variant_label(variant_id),
                "judge_prompt_selected_equivalent": judge_prompt_variant_selected(variant_id),
                "judge_prompt_equivalence_note": judge_prompt_variant_note(variant_id),
                "graph_id": graph_id,
                "category": cat,
                "prompt": job["prompt"],
                "prompt_hash": ph,
                "model_a": model_a,
                "model_b": model_b,
                "model_win": win,
                "judge_model": Path(model_path).name,
                "judge_model_path": model_path,
                "judge_backend": f"local:{backend}",
                "judge_temperature": temperature,
                "judge_max_tokens": max_tokens,
                "judge_prompt_version": f"{PROMPT_VERSION}:judge_variant_{variant_id}",
                "judge_mode": judge_mode,
                "judge_two_pass": JUDGE_TWO_PASS,
                "judge_verdict": verdict,
                "judge_explanation": "",
                "generated_at": _now_ts(),
                "error": "" if error is None else f"{type(error).__name__}: {error}",
                "answer_a": ans_a,
                "answer_b": ans_b,
            }

        write_jsonl(out_path, out_obj)
        mark_done(
            conn,
            pair_key=str(job["pk"]),
            category=cat,
            question_id=qid,
            id_perturb=idp,
            prompt_hash=ph,
            model_a=model_a,
            model_b=model_b,
            model_win=win,
            verdict=verdict,
            created_at=out_obj.get("generated_at", _now_ts()),
        )
        done.add(str(job["pk"]))
        processed_new += 1

    def judge_pair_batched(job_batch: Sequence[Dict[str, Any]]) -> List[Tuple[Dict[str, Any], Optional[Dict[str, Any]], Optional[BaseException]]]:
        if not job_batch:
            return []
        if judge_mode.lower() == "direct" or int(batch_size) <= 1:
            out: List[Tuple[Dict[str, Any], Optional[Dict[str, Any]], Optional[BaseException]]] = []
            for job in job_batch:
                try:
                    judge_out = judge_pair(
                        judge=judge,
                        instruction=str(job["instruction"]),
                        answer_a=str(job["ans_a"]),
                        answer_b=str(job["ans_b"]),
                        score_rubric=job["score_rubric"],
                        reference_answer=job["reference_answer"],
                        judge_mode=judge_mode,
                        tie_margin=tie_margin,
                        judge_prompt_variant_id=int(job["variant_id"]),
                    )
                    out.append((job, judge_out, None))
                except Exception as e:
                    out.append((job, None, e))
            return out

        requests: List[Tuple[str, str]] = []
        prompt_meta: List[Dict[str, Any]] = []
        for job in job_batch:
            variant_id = int(job["variant_id"])
            a = _truncate(str(job["ans_a"]), JUDGE_MAX_ANSWER_CHARS)
            b = _truncate(str(job["ans_b"]), JUDGE_MAX_ANSWER_CHARS)
            pairwise_system = prometheus_pairwise_system(variant_id) if prometheus_pairwise_system is not None else PAIRWISE_SYSTEM_PROMPT
            prompt_forward = build_pairwise_prompt(
                instruction=str(job["instruction"]),
                answer_a=a,
                answer_b=b,
                score_rubric=job["score_rubric"],
                variant_id=variant_id,
            )
            requests.append((pairwise_system, prompt_forward))
            meta = {
                "pairwise_system": pairwise_system,
                "prompt_forward": prompt_forward,
                "prompt_reverse": None,
            }
            if JUDGE_TWO_PASS:
                prompt_reverse = build_pairwise_prompt(
                    instruction=str(job["instruction"]),
                    answer_a=b,
                    answer_b=a,
                    score_rubric=job["score_rubric"],
                    variant_id=variant_id,
                )
                requests.append((pairwise_system, prompt_reverse))
                meta["prompt_reverse"] = prompt_reverse
            prompt_meta.append(meta)

        texts = judge.generate_batch(requests)
        results: List[Tuple[Dict[str, Any], Optional[Dict[str, Any]], Optional[BaseException]]] = []
        cursor = 0
        for job, meta in zip(job_batch, prompt_meta):
            variant_id = int(job["variant_id"])
            raw1 = texts[cursor] if cursor < len(texts) else ""
            cursor += 1
            v1, e1 = parse_pairwise_output(raw1)
            if not JUDGE_TWO_PASS:
                if v1 not in {"A", "B"}:
                    try:
                        judge_out = judge_pair(
                            judge=judge,
                            instruction=str(job["instruction"]),
                            answer_a=str(job["ans_a"]),
                            answer_b=str(job["ans_b"]),
                            score_rubric=job["score_rubric"],
                            reference_answer=job["reference_answer"],
                            judge_mode=judge_mode,
                            tie_margin=tie_margin,
                            judge_prompt_variant_id=variant_id,
                        )
                        results.append((job, judge_out, None))
                    except Exception as e:
                        results.append((job, None, e))
                    continue
                judge_out = {
                    "verdict": v1,
                    "explanation": e1,
                    "raw": raw1,
                    "verdict_forward": v1,
                    "verdict_reverse": None,
                    "verdict_reverse_mapped": None,
                    "explanation_forward": e1,
                    "explanation_reverse": None,
                    "raw_forward": raw1,
                    "raw_reverse": None,
                    "prompt_forward_hash": _prompt_hash(meta["prompt_forward"]),
                    "prompt_reverse_hash": None,
                    "pairwise_system_hash": _sha1_text(str(meta["pairwise_system"]))[:16],
                    "two_pass": False,
                    "judge_source": "pairwise_single_pass",
                    "judge_prompt_variant_id": variant_id,
                    "judge_mode_used": "pairwise",
                }
                results.append((job, judge_out, None))
                continue

            raw2 = texts[cursor] if cursor < len(texts) else ""
            cursor += 1
            v2, e2 = parse_pairwise_output(raw2)
            v2_mapped = {"A": "B", "B": "A"}.get(v2)
            if v1 not in {"A", "B"} or v2 not in {"A", "B"}:
                try:
                    judge_out = judge_pair(
                        judge=judge,
                        instruction=str(job["instruction"]),
                        answer_a=str(job["ans_a"]),
                        answer_b=str(job["ans_b"]),
                        score_rubric=job["score_rubric"],
                        reference_answer=job["reference_answer"],
                        judge_mode=judge_mode,
                        tie_margin=tie_margin,
                        judge_prompt_variant_id=variant_id,
                    )
                    results.append((job, judge_out, None))
                except Exception as e:
                    results.append((job, None, e))
                continue

            if v1 == v2_mapped:
                final = v1
                explanation = e1
                source = "pairwise_consensus"
            else:
                final = "C"
                explanation = "Two-pass disagreement or invalid output -> tie."
                source = "pairwise_disagreement"

            judge_out = {
                "verdict": final,
                "explanation": explanation,
                "raw": raw1,
                "verdict_forward": v1,
                "verdict_reverse": v2,
                "verdict_reverse_mapped": v2_mapped,
                "explanation_forward": e1,
                "explanation_reverse": e2,
                "raw_forward": raw1,
                "raw_reverse": raw2,
                "prompt_forward_hash": _prompt_hash(meta["prompt_forward"]),
                "prompt_reverse_hash": _prompt_hash(str(meta["prompt_reverse"])),
                "pairwise_system_hash": _sha1_text(str(meta["pairwise_system"]))[:16],
                "two_pass": True,
                "judge_source": source,
                "judge_prompt_variant_id": variant_id,
                "judge_mode_used": "pairwise",
            }

            if judge_mode.lower() == "hybrid" and final not in {"A", "B"}:
                try:
                    direct_out = judge_pair_direct(
                        judge=judge,
                        instruction=str(job["instruction"]),
                        answer_a=str(job["ans_a"]),
                        answer_b=str(job["ans_b"]),
                        score_rubric=job["score_rubric"],
                        reference_answer=job["reference_answer"],
                        tie_margin=tie_margin,
                        judge_prompt_variant_id=variant_id,
                    )
                    merged = dict(judge_out)
                    merged.update(
                        {
                            "verdict": direct_out.get("verdict", "C"),
                            "explanation": direct_out.get("explanation", "Pairwise disagreement fallback to direct scoring."),
                            "judge_mode_used": "direct_fallback",
                            "direct_score_a": direct_out.get("score_a"),
                            "direct_score_b": direct_out.get("score_b"),
                            "direct_feedback_a": direct_out.get("feedback_a"),
                            "direct_feedback_b": direct_out.get("feedback_b"),
                            "direct_raw_a": direct_out.get("raw_a"),
                            "direct_raw_b": direct_out.get("raw_b"),
                            "direct_prompt_a_hash": direct_out.get("direct_prompt_a_hash"),
                            "direct_prompt_b_hash": direct_out.get("direct_prompt_b_hash"),
                            "direct_system_hash": direct_out.get("direct_system_hash"),
                            "direct_judge_source": direct_out.get("judge_source"),
                            "judge_prompt_variant_id": variant_id,
                        }
                    )
                    judge_out = merged
                except Exception as e:
                    results.append((job, None, e))
                    continue

            results.append((job, judge_out, None))
        return results

    effective_batch_size = max(1, int(batch_size))

    for gi, g in enumerate(groups, start=1):
        qid = g.question_id
        cat = g.category
        ph = g.prompt_hash
        try:
            idp = int(idmap[str(qid)][ph])
        except Exception:
            idp = get_or_assign_id_perturb(idmap, question_id=qid, prompt_hash=ph)

        if len(g.responses) < 2:
            continue

        models = sorted(g.responses.keys())
        instruction = pick_instruction_from_prompt(g.prompt)
        jobs: List[Dict[str, Any]] = []
        for m1, m2 in combinations(models, 2):
            model_a, model_b = sorted([m1, m2])
            ans_a = g.responses[model_a].answer
            ans_b = g.responses[model_b].answer

            for variant_id in variant_ids:
                pk = pair_key(qid, ph, model_a, model_b, id_judge_prompt=variant_id)
                if pk in done:
                    continue
                graph_id = int(judge_graph_id(idp, variant_id, stride=JUDGE_GRAPH_STRIDE)) if judge_graph_id is not None else int(idp) * JUDGE_GRAPH_STRIDE + int(variant_id)
                jobs.append(
                    {
                        "qid": qid,
                        "cat": cat,
                        "ph": ph,
                        "idp": idp,
                        "graph_id": graph_id,
                        "prompt": g.prompt,
                        "instruction": instruction,
                        "score_rubric": g.score_rubric,
                        "reference_answer": g.reference_answer,
                        "model_a": model_a,
                        "model_b": model_b,
                        "ans_a": ans_a,
                        "ans_b": ans_b,
                        "variant_id": int(variant_id),
                        "pk": pk,
                    }
                )

        for start in range(0, len(jobs), effective_batch_size):
            batch = jobs[start : start + effective_batch_size]
            try:
                batch_results = judge_pair_batched(batch)
            except Exception as e:
                batch_results = [(job, None, e) for job in batch]
            for job, judge_out, error in batch_results:
                emit_job(job, judge_out=judge_out, error=error)
                if SLEEP_BETWEEN_CALLS > 0:
                    time.sleep(SLEEP_BETWEEN_CALLS)

        print(
            f"[Worker][{worker_label}][cat={category}][gpu={gpu_id}] group {gi}/{len(groups)} "
            f"new_jobs={len(jobs)} processed_new_pairs={processed_new}",
            flush=True,
        )

    print(
        f"[Worker][{worker_label}][cat={category}][gpu={gpu_id}] DONE processed_new_pairs={processed_new} out={out_path}",
        flush=True,
    )


# =========================
# Main
# =========================

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=DEFAULT_INPUT, help="Path to input jsonl")
    parser.add_argument("--outdir", default=DEFAULT_OUTDIR, help="Output directory for category jsonl files")
    parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH, help="Local path of M-Prometheus model")
    parser.add_argument("--backend", default=JUDGE_BACKEND, choices=["vllm", "transformers"], help="Local inference backend")
    parser.add_argument("--judge-mode", default=JUDGE_MODE, choices=["pairwise", "direct", "hybrid"], help="pairwise=official pairwise prompt, direct=score both answers then compare, hybrid=pairwise first then fallback to direct on disagreement")
    parser.add_argument("--gpus", default="auto", help="GPU ids, e.g. 0,1,2,3,4,5,6,7; default auto")
    parser.add_argument("--gpu-free-max-mem-mb", type=int, default=GPU_FREE_MAX_MEM_MB, help="Consider a GPU free if used memory <= this threshold")
    parser.add_argument("--gpu-free-max-util", type=int, default=GPU_FREE_MAX_UTIL, help="Consider a GPU free if GPU util <= this threshold")
    parser.add_argument("--gpu-poll-seconds", type=float, default=GPU_POLL_SECONDS, help="Polling interval while waiting for free GPUs")
    parser.add_argument("--worker-restarts", type=int, default=WORKER_RESTARTS, help="Max retries for a failed category worker")
    parser.add_argument("--expected-models-per-group", type=int, default=10, help="Only process groups with exactly this many model responses")
    parser.add_argument("--temperature", type=float, default=JUDGE_TEMPERATURE, help="Generation temperature")
    parser.add_argument("--top-p", type=float, default=JUDGE_TOP_P, help="Generation top-p")
    parser.add_argument("--max-tokens", type=int, default=JUDGE_MAX_TOKENS, help="Max new tokens for judge generation")
    parser.add_argument("--dtype", default=JUDGE_DTYPE, help="Model dtype for local inference")
    parser.add_argument("--gpu-memory-utilization", type=float, default=JUDGE_GPU_MEMORY_UTILIZATION, help="vLLM gpu_memory_utilization")
    parser.add_argument("--max-model-len", type=int, default=JUDGE_MAX_MODEL_LEN, help="Max model length for the local judge")
    parser.add_argument("--repetition-penalty", type=float, default=JUDGE_REPETITION_PENALTY, help="Generation repetition penalty")
    parser.add_argument("--batch-size", type=int, default=JUDGE_BATCH_SIZE, help="Per-worker pairwise batch size. Each two-pass pairwise job submits up to two prompts.")
    parser.add_argument("--direct-tie-margin", type=int, default=DIRECT_TIE_MARGIN, help="In direct mode or hybrid fallback, abs(score_a-score_b) <= margin => tie")
    parser.add_argument("--dry-run", action="store_true", help="Only scan & print stats, do not run inference")
    parser.add_argument("--limit-groups", type=int, default=0, help="Debug: only process first N valid prompt groups")
    parser.add_argument("--categories", default="", help="Optional comma-separated category filter, e.g. coding,math")
    parser.add_argument("--first-prompt-per-question", action="store_true", help="Keep only the first prompt text observed for each question_id, while retaining all matching model responses.")
    parser.add_argument("--model-filter", default="", help="Optional model filter: comma list, @file, or active20/shared20/analysis20.")
    parser.add_argument("--active20-only", action="store_true", help="Keep only the 20 active models used by statistical_analysis/core.py.")
    parser.add_argument("--judge-prompt-variants", default=",".join(str(x) for x in JUDGE_PROMPT_VARIANT_IDS), help="Judge prompt variant ids to run: 0 by default, semantic5/selected/equivalent, comma list, range, or all10 for diagnostics")
    parser.add_argument("--worker-shards", type=int, default=0, help="Number of category-internal worker shards. 0=auto, usually one shard per requested GPU.")
    parser.add_argument("--resume-balance-remaining", action="store_true", help="Resume by greedily balancing only unfinished prompt groups across worker shards.")
    parser.add_argument("--write-variant-graph-files", dest="write_variant_graph_files", action="store_true", default=True, help="After category outputs are merged, write one same-format graph jsonl set for each judge prompt variant under _semantic_judge_graphs/.")
    parser.add_argument("--no-write-variant-graph-files", dest="write_variant_graph_files", action="store_false", help="Disable per-judge-prompt graph jsonl splitting.")
    parser.add_argument("--write-analysis-ready-graph-files", dest="write_analysis_ready_graph_files", action="store_true", default=True, help="Also write combined legacy-compatible graph files with id_perturb/graph_id mapped to judge prompt variant ids.")
    parser.add_argument("--no-write-analysis-ready-graph-files", dest="write_analysis_ready_graph_files", action="store_false", help="Disable writing the combined legacy-compatible graph files.")
    parser.add_argument("--analysis-ready-outdir", default="", help="Output directory for legacy-compatible judge-prompt graph files. Default: <outdir>/_analysis_ready_judge_prompt_graphs")
    args = parser.parse_args()

    if parse_variant_ids is not None:
        judge_prompt_variant_ids = parse_variant_ids(args.judge_prompt_variants, max_variant=10)
    else:
        judge_prompt_variant_ids = [int(x) for x in re.split(r"[,;\s]+", str(args.judge_prompt_variants)) if x.strip()] or [0]

    input_path = Path(args.input).expanduser().resolve()
    out_dir = Path(args.outdir).expanduser().resolve()
    model_path = str(Path(args.model_path).expanduser())

    if not input_path.is_file():
        raise FileNotFoundError(f"Input not found: {input_path}")
    if not Path(model_path).exists():
        print(f"[Warn] model path does not exist on this machine now: {model_path}", file=sys.stderr)

    out_dir.mkdir(parents=True, exist_ok=True)
    prompt_variant_manifest_path = write_prompt_variant_manifest(out_dir)
    db_path = out_dir / "pairwise_compare.sqlite"
    idmap_path = out_dir / "id_perturb_map.json"
    manifest_dir = out_dir / DEFAULT_MANIFEST_DIRNAME
    shard_out_dir = out_dir / "_shard_outputs"

    conn = connect_db(db_path)
    conn.close()

    categories_filter = {c.lower() for c in parse_csv_values(args.categories)}
    model_filter = parse_model_filter(args.model_filter)
    if args.active20_only:
        active20 = set(DEFAULT_ACTIVE20_MODELS)
        model_filter = active20 if model_filter is None else model_filter & active20

    groups = read_groups(
        input_path,
        categories=categories_filter or None,
        first_prompt_per_question=bool(args.first_prompt_per_question),
        model_filter=model_filter,
    )
    #valid_groups = [g for g in groups if len(g.responses) == args.expected_models_per_group]
    valid_groups = [g for g in groups if len(g.responses) >= 2]
    valid_groups.sort(key=lambda g: (g.category, g.question_id, g.prompt_hash))

    # print(f"[Scan] total_groups={len(groups)} valid_groups(len=={args.expected_models_per_group})={len(valid_groups)}")
    if args.limit_groups and args.limit_groups > 0:
        valid_groups = valid_groups[: args.limit_groups]
        print(f"[Scan] limit_groups applied -> {len(valid_groups)}")

    categories = sorted({g.category for g in valid_groups})

    idmap = precompute_id_perturb_map(valid_groups, idmap_path)
    _ = idmap  # persisted once here; workers only read it.

    gpu_ids = parse_gpu_ids(args.gpus)
    groups_by_cat: Dict[str, List[PromptGroup]] = defaultdict(list)
    for g in valid_groups:
        groups_by_cat[g.category].append(g)

    if args.dry_run:
        c = Counter([g.category for g in valid_groups])
        print("[DryRun] valid prompt groups per category:")
        for k, v in sorted(c.items()):
            print(f"  {k}: {v}")
        print(f"[DryRun] categories={categories}")
        requested_workers = args.worker_shards if args.worker_shards > 0 else len(gpu_ids)
        print(f"[DryRun] candidate_gpus={gpu_ids}")
        print(f"[DryRun] category_filter={sorted(categories_filter) if categories_filter else 'ALL'}")
        print(f"[DryRun] first_prompt_per_question={bool(args.first_prompt_per_question)}")
        print(f"[DryRun] model_filter_size={'ALL' if model_filter is None else len(model_filter)}")
        response_size_dist = Counter(len(g.responses) for g in valid_groups)
        print(f"[DryRun] responses_per_group_distribution={dict(sorted(response_size_dist.items()))}")
        if args.resume_balance_remaining:
            conn = connect_db(db_path)
            done_keys = load_done_keys(conn)
            conn.close()
            remaining_by_cat = summarize_remaining_pairs_by_category(valid_groups, done_keys, judge_prompt_variant_ids)
            balanced_shards = build_resume_balanced_group_shards(valid_groups, done_keys, requested_workers, judge_prompt_variant_ids)
            print(f"[DryRun] resume_balance_remaining=1 done_pairs={len(done_keys)} remaining_pairs={sum(remaining_by_cat.values())}")
            print(f"[DryRun] remaining_pairs_by_category={dict(sorted(remaining_by_cat.items()))}")
            print(f"[DryRun] worker_shards={len(balanced_shards)} shard_plan={{'{RESUME_BALANCED_PREFIX}': {len(balanced_shards)}}}")
            for idx, (remaining, shard_groups) in enumerate(balanced_shards, start=1):
                shard_counts = summarize_remaining_pairs_by_category(shard_groups, done_keys, judge_prompt_variant_ids)
                print(
                    f"  {RESUME_BALANCED_PREFIX}__shard{idx:02d}-of{len(balanced_shards):02d}: "
                    f"groups={len(shard_groups)} remaining_pairs={remaining} categories={dict(sorted(shard_counts.items()))}"
                )
        else:
            shard_plan = allocate_category_shards(groups_by_cat, requested_workers)
            print(f"[DryRun] worker_shards={sum(shard_plan.values())} shard_plan={shard_plan}")
        print(f"[DryRun] judge_prompt_variants={judge_prompt_variant_ids}")
        print(f"[DryRun] selected_equivalent_variant_ids={SELECTED_EQUIVALENT_VARIANT_IDS}")
        print(f"[DryRun] prompt_variant_manifest={prompt_variant_manifest_path}")
        return

    requested_workers = args.worker_shards if args.worker_shards > 0 else len(gpu_ids)

    work_units: Dict[str, Dict[str, Any]] = {}
    final_out_files = ensure_out_files(out_dir, categories)
    shard_outputs_by_cat: Dict[str, List[Path]] = defaultdict(list)
    for cat, paths in discover_existing_shard_outputs(shard_out_dir, categories).items():
        shard_outputs_by_cat[cat].extend(paths)

    if args.resume_balance_remaining:
        conn = connect_db(db_path)
        done_keys = load_done_keys(conn)
        conn.close()

        remaining_by_cat = summarize_remaining_pairs_by_category(valid_groups, done_keys, judge_prompt_variant_ids)
        balanced_shards = build_resume_balanced_group_shards(valid_groups, done_keys, requested_workers, judge_prompt_variant_ids)
        shard_plan = {RESUME_BALANCED_PREFIX: len(balanced_shards)}
        use_shard_outputs = True
        print(
            f"[Scheduler] resume_balance_remaining=1 done_pairs={len(done_keys)} "
            f"remaining_pairs={sum(remaining_by_cat.values())} remaining_by_category={dict(sorted(remaining_by_cat.items()))}",
            flush=True,
        )

        for shard_idx, (remaining_pairs, shard_groups) in enumerate(balanced_shards, start=1):
            unit_id = f"{RESUME_BALANCED_PREFIX}__shard{shard_idx:02d}-of{len(balanced_shards):02d}"
            manifest_path = manifest_dir / f"{_safe_filename(unit_id)}.jsonl"
            output_path = shard_out_dir / f"{_safe_filename(unit_id)}.jsonl"
            write_category_manifest(manifest_path, shard_groups)
            shard_categories = sorted({g.category for g in shard_groups})
            for cat in shard_categories:
                shard_outputs_by_cat[cat].append(output_path)
            work_units[unit_id] = {
                "category": RESUME_BALANCED_CATEGORY,
                "worker_label": unit_id,
                "manifest_path": manifest_path,
                "output_path": output_path,
                "groups": len(shard_groups),
                "remaining_pairs": int(remaining_pairs),
            }
    else:
        shard_plan = allocate_category_shards(groups_by_cat, requested_workers)
        use_shard_outputs = sum(shard_plan.values()) > len(groups_by_cat)

        for cat in sorted(groups_by_cat.keys()):
            cat_groups = groups_by_cat[cat]
            n_shards = int(shard_plan.get(cat, 1))
            group_shards = _split_groups_evenly(cat_groups, n_shards)
            for shard_idx, shard_groups in enumerate(group_shards, start=1):
                if len(group_shards) == 1:
                    unit_id = cat
                    manifest_path = manifest_dir / f"{_safe_filename(cat)}.jsonl"
                    output_path = final_out_files[cat]
                else:
                    unit_id = f"{cat}__shard{shard_idx:02d}-of{len(group_shards):02d}"
                    manifest_path = manifest_dir / f"{_safe_filename(unit_id)}.jsonl"
                    output_path = shard_out_dir / f"{_safe_filename(unit_id)}.jsonl"
                    shard_outputs_by_cat[cat].append(output_path)
                write_category_manifest(manifest_path, shard_groups)
                work_units[unit_id] = {
                    "category": cat,
                    "worker_label": unit_id,
                    "manifest_path": manifest_path,
                    "output_path": output_path,
                    "groups": len(shard_groups),
                }

    for cat in categories:
        shard_outputs_by_cat[cat] = dedupe_paths(shard_outputs_by_cat.get(cat, []))

    pending: Deque[str] = deque(sorted(work_units.keys()))
    ctx = get_context("spawn")

    running: Dict[int, Dict[str, Any]] = {}
    failures: Dict[str, int] = defaultdict(int)
    completed: List[WorkerResult] = []

    print(f"[Scheduler] categories={categories}")
    print(f"[Scheduler] work_units={list(pending)}")
    print(f"[Scheduler] shard_plan={shard_plan}")
    print(f"[Scheduler] candidate_gpus={gpu_ids}")
    print(f"[Scheduler] prompt_variant_manifest={prompt_variant_manifest_path}")

    while pending or running:
        for gid, info in list(running.items()):
            proc = info["proc"]
            unit_id = info["unit_id"]
            category = info["category"]
            if proc.is_alive():
                continue
            proc.join()
            exitcode = proc.exitcode
            if exitcode == 0:
                print(f"[Scheduler] unit={unit_id} category={category} finished on gpu={gid}")
                completed.append(
                    WorkerResult(
                        category=unit_id,
                        gpu_id=gid,
                        success=True,
                        processed_new=-1,
                        message="ok",
                    )
                )
            else:
                failures[unit_id] += 1
                print(f"[Scheduler] unit={unit_id} category={category} failed on gpu={gid} exitcode={exitcode}")
                if failures[unit_id] <= args.worker_restarts:
                    pending.appendleft(unit_id)
                    print(f"[Scheduler] re-queued unit={unit_id} retry={failures[unit_id]}/{args.worker_restarts}")
                else:
                    completed.append(
                        WorkerResult(
                            category=unit_id,
                            gpu_id=gid,
                            success=False,
                            processed_new=-1,
                            message=f"worker exitcode={exitcode}",
                        )
                    )
            del running[gid]

        free_gpus = select_free_gpus(
            gpu_ids,
            running_gpu_ids=running.keys(),
            max_mem_mb=args.gpu_free_max_mem_mb,
            max_util=args.gpu_free_max_util,
        )

        while pending and free_gpus:
            unit_id = pending.popleft()
            unit = work_units[unit_id]
            cat = str(unit["category"])
            gpu_id = free_gpus.pop(0)
            remaining_note = ""
            if "remaining_pairs" in unit:
                remaining_note = f" remaining_pairs={unit['remaining_pairs']}"
            print(f"[Scheduler] launching unit={unit_id} category={cat} groups={unit['groups']}{remaining_note} on gpu={gpu_id}")
            proc = ctx.Process(
                target=worker_process,
                kwargs={
                    "category": cat,
                    "worker_label": str(unit["worker_label"]),
                    "gpu_id": gpu_id,
                    "manifest_path": str(unit["manifest_path"]),
                    "out_dir": str(out_dir),
                    "output_path": str(unit["output_path"]),
                    "model_path": model_path,
                    "backend": args.backend,
                    "dtype": args.dtype,
                    "temperature": args.temperature,
                    "top_p": args.top_p,
                    "max_tokens": args.max_tokens,
                    "gpu_memory_utilization": args.gpu_memory_utilization,
                    "max_model_len": args.max_model_len,
                    "repetition_penalty": args.repetition_penalty,
                    "judge_mode": args.judge_mode,
                    "expected_models_per_group": args.expected_models_per_group,
                    "tie_margin": args.direct_tie_margin,
                    "judge_prompt_variant_ids": judge_prompt_variant_ids,
                    "batch_size": args.batch_size,
                },
            )
            proc.start()
            running[gpu_id] = {"proc": proc, "unit_id": unit_id, "category": cat}

        if pending or running:
            if pending and not free_gpus and not running:
                print(
                    "[Scheduler] No free GPU detected right now; waiting...",
                    flush=True,
                )
            time.sleep(args.gpu_poll_seconds)

    success_count = sum(1 for x in completed if x.success)
    fail_count = sum(1 for x in completed if not x.success)
    if fail_count == 0 and use_shard_outputs:
        for cat in categories:
            written = merge_shard_outputs_for_category(cat, final_out_files[cat], shard_outputs_by_cat.get(cat, []))
            print(f"[Merge] category={cat} output={final_out_files[cat]} rows={written}", flush=True)
    if fail_count == 0 and args.write_variant_graph_files:
        graph_manifest_path = write_variant_graph_files(
            out_dir=out_dir,
            final_out_files=final_out_files,
            categories=categories,
            judge_prompt_variant_ids=judge_prompt_variant_ids,
        )
        print(f"[GraphSplit] semantic_judge_graph_manifest={graph_manifest_path}", flush=True)
    if fail_count == 0 and args.write_analysis_ready_graph_files:
        analysis_ready_outdir = Path(args.analysis_ready_outdir).expanduser().resolve() if args.analysis_ready_outdir else out_dir / "_analysis_ready_judge_prompt_graphs"
        analysis_manifest_path = write_analysis_ready_judge_prompt_graph_files(
            graph_root=analysis_ready_outdir,
            final_out_files=final_out_files,
            categories=categories,
            judge_prompt_variant_ids=judge_prompt_variant_ids,
        )
        print(f"[GraphSplit] analysis_ready_judge_prompt_graph_manifest={analysis_manifest_path}", flush=True)
    conn = connect_db(db_path)
    total_done = len(load_done_keys(conn))
    conn.close()
    print(f"[DONE] out_dir={out_dir} categories_ok={success_count} categories_failed={fail_count} total_done={total_done}")


if __name__ == "__main__":
    main()
