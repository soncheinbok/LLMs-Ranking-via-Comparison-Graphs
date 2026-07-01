#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Convert gold-answer benchmarks to the MT-Bench-like JSONL schema used here."""
from __future__ import annotations

import argparse
import json
import os
from typing import Any, Dict, Iterable, List, Optional


def iter_jsonl(path: str) -> Iterable[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def normalize_gsm8k(obj: Dict[str, Any], idx: int) -> Dict[str, Any]:
    q = obj.get("question") or obj.get("prompt") or obj.get("input")
    ans = obj.get("answer") or obj.get("golden_answer") or obj.get("target")
    if q is None or ans is None:
        raise ValueError(f"GSM8K row missing question/answer keys: {obj.keys()}")
    return {
        "question_id": int(obj.get("question_id", obj.get("id", idx))),
        "benchmark": "gsm8k",
        "category": "gsm8k",
        "prompt": [str(q)],
        "golden_answer": str(ans),
        "metadata": {"source_id": obj.get("id"), "raw": obj},
    }


def normalize_humaneval(obj: Dict[str, Any], idx: int) -> Dict[str, Any]:
    task_id = obj.get("task_id") or obj.get("id") or f"HumanEval/{idx}"
    prompt = obj.get("prompt")
    if prompt is None:
        raise ValueError(f"HumanEval row missing prompt key: {obj.keys()}")
    return {
        "question_id": idx,
        "benchmark": "humaneval",
        "category": "humaneval",
        "prompt": [str(prompt)],
        "golden_answer": str(obj.get("canonical_solution", "")),
        "metadata": {
            "source_id": task_id,
            "task_id": task_id,
            "entry_point": obj.get("entry_point"),
            "test": obj.get("test"),
            "raw": obj,
        },
    }


def normalize_generic(obj: Dict[str, Any], idx: int, *, benchmark: str, category: str, prompt_field: str, answer_field: str) -> Dict[str, Any]:
    prompt = obj.get(prompt_field)
    answer = obj.get(answer_field)
    if prompt is None or answer is None:
        raise ValueError(f"Generic row missing {prompt_field}/{answer_field}: {obj.keys()}")
    return {
        "question_id": int(obj.get("question_id", obj.get("id", idx))) if str(obj.get("question_id", obj.get("id", idx))).isdigit() else idx,
        "benchmark": benchmark,
        "category": category,
        "prompt": [str(prompt)],
        "golden_answer": str(answer),
        "metadata": {"source_id": obj.get("id"), "raw": obj},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", required=True, choices=["gsm8k", "humaneval", "generic"])
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--category", default=None)
    parser.add_argument("--prompt-field", default="prompt")
    parser.add_argument("--answer-field", default="answer")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    rows: List[Dict[str, Any]] = []
    for idx, obj in enumerate(iter_jsonl(args.input), start=1):
        if args.limit and len(rows) >= args.limit:
            break
        if args.benchmark == "gsm8k":
            row = normalize_gsm8k(obj, idx)
        elif args.benchmark == "humaneval":
            row = normalize_humaneval(obj, idx)
        else:
            row = normalize_generic(
                obj,
                idx,
                benchmark="generic",
                category=args.category or "generic",
                prompt_field=args.prompt_field,
                answer_field=args.answer_field,
            )
        if args.category:
            row["category"] = args.category
        rows.append(row)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"[done] wrote {len(rows)} rows -> {args.output}")


if __name__ == "__main__":
    main()
