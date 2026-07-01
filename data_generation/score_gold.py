#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Score generated model answers against gold-answer benchmark labels.

Supports GSM8K exact final-number matching and optional HumanEval execution.
HumanEval execution is disabled by default for safety; use only in a sandbox with
--allow-unsafe-code-execution.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple


def iter_jsonl(path: str) -> Iterable[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def canonical_prompt_json(prompt: Any) -> str:
    return json.dumps(prompt, ensure_ascii=False, separators=(",", ":"))


def prompt_hash(prompt: Any) -> str:
    return hashlib.sha1(canonical_prompt_json(prompt).encode("utf-8")).hexdigest()[:16]


def load_gold(path: str) -> Dict[int, Dict[str, Any]]:
    out: Dict[int, Dict[str, Any]] = {}
    for obj in iter_jsonl(path):
        out[int(obj["question_id"])] = obj
    return out


def extract_prompt0(obj: Mapping[str, Any]) -> str:
    p = obj.get("prompt")
    if isinstance(p, list):
        return str(p[0]) if p else ""
    return str(p or "")


def extract_final_number(text: str) -> Optional[str]:
    if text is None:
        return None
    s = str(text).replace(",", "")
    if "####" in s:
        s = s.split("####")[-1]
    matches = re.findall(r"[-+]?\d*\.?\d+(?:/[1-9]\d*)?", s)
    if not matches:
        return None
    val = matches[-1]
    # normalize trailing .0 where possible
    try:
        if "/" in val:
            num, den = val.split("/", 1)
            x = float(num) / float(den)
        else:
            x = float(val)
        if abs(x - round(x)) < 1e-9:
            return str(int(round(x)))
        return f"{x:.10g}"
    except Exception:
        return val.strip()


def gsm8k_correct(answer: str, gold: str) -> Tuple[Optional[bool], Dict[str, Any]]:
    pred = extract_final_number(answer)
    target = extract_final_number(gold)
    if pred is None or target is None:
        return None, {"predicted_final_number": pred, "gold_final_number": target, "reason": "missing_number"}
    return pred == target, {"predicted_final_number": pred, "gold_final_number": target}


def strip_markdown_code(text: str) -> str:
    s = str(text or "")
    m = re.search(r"```(?:python)?\s*(.*?)```", s, flags=re.S | re.I)
    if m:
        return m.group(1).strip()
    return s.strip()


def humaneval_correct(answer: str, gold_obj: Mapping[str, Any], *, timeout: float, allow_exec: bool) -> Tuple[Optional[bool], Dict[str, Any]]:
    meta = gold_obj.get("metadata", {}) if isinstance(gold_obj.get("metadata"), Mapping) else {}
    prompt = extract_prompt0(gold_obj)
    test = meta.get("test")
    entry_point = meta.get("entry_point")
    if not allow_exec:
        return None, {"reason": "execution_disabled", "entry_point": entry_point}
    if not test or not entry_point:
        return None, {"reason": "missing_test_or_entry_point", "entry_point": entry_point}
    completion = strip_markdown_code(answer)
    code = f"{prompt}\n{completion}\n\n{test}\n\ncheck({entry_point})\n"
    with tempfile.TemporaryDirectory(prefix="humaneval_check_") as tmp:
        path = os.path.join(tmp, "check.py")
        with open(path, "w", encoding="utf-8") as f:
            f.write(code)
        try:
            proc = subprocess.run(
                [sys.executable, path],
                cwd=tmp,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=float(timeout),
            )
            return proc.returncode == 0, {"returncode": proc.returncode, "stdout": proc.stdout[-1000:], "stderr": proc.stderr[-2000:], "entry_point": entry_point}
        except subprocess.TimeoutExpired as exc:
            return False, {"reason": "timeout", "timeout": timeout, "entry_point": entry_point}


def get_model_name(obj: Mapping[str, Any]) -> str:
    return str(obj.get("model") or obj.get("model_name") or obj.get("model_id") or obj.get("model_alias") or "")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", required=True, choices=["gsm8k", "humaneval", "generic"])
    parser.add_argument("--gold", required=True, help="Processed benchmark JSONL from adapt_benchmark.py")
    parser.add_argument("--generations", required=True, help="Model output JSONL from call_LLM_api.py or call_LLM_hf_official.py")
    parser.add_argument("--output", required=True)
    parser.add_argument("--allow-unsafe-code-execution", action="store_true")
    parser.add_argument("--execution-timeout", type=float, default=3.0)
    args = parser.parse_args()

    gold = load_gold(args.gold)
    rows: List[Dict[str, Any]] = []
    for obj in iter_jsonl(args.generations):
        qid = obj.get("question_id")
        if qid is None:
            continue
        qid_i = int(qid)
        gold_obj = gold.get(qid_i)
        if not gold_obj:
            continue
        answer = str(obj.get("answer") or obj.get("response") or "")
        if obj.get("error") and not answer:
            correct, info = None, {"reason": "generation_error", "error": obj.get("error")}
        elif args.benchmark == "gsm8k":
            correct, info = gsm8k_correct(answer, str(gold_obj.get("golden_answer", "")))
        elif args.benchmark == "humaneval":
            correct, info = humaneval_correct(answer, gold_obj, timeout=args.execution_timeout, allow_exec=args.allow_unsafe_code_execution)
        else:
            # Generic exact normalized string match. Replace with a task-specific checker if needed.
            pred = re.sub(r"\s+", " ", answer.strip().lower())
            target = re.sub(r"\s+", " ", str(gold_obj.get("golden_answer", "")).strip().lower())
            correct, info = (pred == target), {"checker": "normalized_exact_match"}
        prompt = obj.get("prompt", gold_obj.get("prompt"))
        rows.append({
            "benchmark": args.benchmark,
            "category": obj.get("category", gold_obj.get("category", args.benchmark)),
            "question_id": qid_i,
            "prompt_hash": obj.get("prompt_hash") or prompt_hash(prompt),
            "model": get_model_name(obj),
            "correct": correct,
            "correct_int": None if correct is None else int(bool(correct)),
            "answer": answer,
            "golden_answer": gold_obj.get("golden_answer"),
            "checker_info": info,
        })
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    known = [r for r in rows if r["correct"] is not None]
    acc = sum(bool(r["correct"]) for r in known) / len(known) if known else math.nan
    print(json.dumps({"rows": len(rows), "known_correctness_rows": len(known), "accuracy": acc, "output": args.output}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
