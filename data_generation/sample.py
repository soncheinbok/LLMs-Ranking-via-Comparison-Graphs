#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate model responses with either an API backend or local Hugging Face GPUs."""

from __future__ import annotations

import argparse
import asyncio
import gc
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

# ------------------------------------------------------------
# Reduce thread over-subscription before heavy imports.
# ------------------------------------------------------------
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

try:
    import aiohttp
except Exception as e:  # pragma: no cover
    aiohttp = None  # type: ignore[assignment]
    _AIOHTTP_IMPORT_ERROR: Optional[BaseException] = e
else:
    _AIOHTTP_IMPORT_ERROR = None

import torch

try:
    from transformers import AutoModelForCausalLM, AutoTokenizer
except Exception as e:  # pragma: no cover
    AutoModelForCausalLM = None  # type: ignore[assignment]
    AutoTokenizer = None  # type: ignore[assignment]
    _TRANSFORMERS_IMPORT_ERROR: Optional[BaseException] = e
else:
    _TRANSFORMERS_IMPORT_ERROR = None


# ============================================================
# Defaults / config
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_JSONL = str(PROJECT_ROOT / "data" / "input_benchmark.jsonl")
OUTPUT_JSONL = str(PROJECT_ROOT / "data" / "model_outputs.jsonl")
HF_MODELS_DIR = os.getenv("HF_MODELS_DIR", str(PROJECT_ROOT / "hf_models"))
WORK_DIR_BASE = os.getenv("LLM_WORK_DIR_BASE", str(PROJECT_ROOT / "data" / "work" / "sample"))
RUN_TAG = os.getenv("RUN_TAG", "sample")

NUM_SAMPLES = int(os.getenv("NO_PERTURB_NUM_SAMPLES", "5"))
SAMPLING_TEMPERATURE = float(os.getenv("NO_PERTURB_TEMPERATURE", "1.0"))
SAMPLING_TOP_P = float(os.getenv("NO_PERTURB_TOP_P", "1.0"))
MAX_NEW_TOKENS = int(os.getenv("NO_PERTURB_MAX_NEW_TOKENS", "2048"))
OUTPUT_MODE = os.getenv("SAMPLER_OUTPUT_MODE", os.getenv("NO_PERTURB_OUTPUT_MODE", "w")).lower()
if OUTPUT_MODE not in {"w", "a"}:
    raise ValueError("SAMPLER_OUTPUT_MODE must be 'w' or 'a'")

# API
API_TYPE = os.getenv("LLM_API_TYPE", "openai").strip().lower()
BASE_URL = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1").rstrip("/")
API_KEY = os.getenv("LLM_API_KEY", "").strip()
REQUEST_TIMEOUT = float(os.getenv("LLM_REQUEST_TIMEOUT", "120"))
MAX_API_CONCURRENCY = int(os.getenv("NO_PERTURB_MAX_API_CONCURRENCY", "1000"))
MAX_API_MODELS_IN_FLIGHT = int(os.getenv("NO_PERTURB_MAX_API_MODELS_IN_FLIGHT", "32"))
API_WORKER_LOG_EVERY = int(os.getenv("NO_PERTURB_API_WORKER_LOG_EVERY", "100"))
API_PROBE_CONCURRENCY = int(os.getenv("NO_PERTURB_API_PROBE_CONCURRENCY", "8"))
MAX_HTTP_RETRIES = int(os.getenv("NO_PERTURB_MAX_HTTP_RETRIES", "6"))
RETRY_BASE_SEC = float(os.getenv("NO_PERTURB_RETRY_BASE_SEC", "1.5"))
RETRY_MAX_SEC = float(os.getenv("NO_PERTURB_RETRY_MAX_SEC", "20"))

# Local scheduler
GPU_MAX_USED_MB = int(os.getenv("LLM_GPU_MAX_USED_MB", "1024"))
GPU_MAX_UTIL = int(os.getenv("LLM_GPU_MAX_UTIL", "30"))
GPU_MIN_FREE_MB = int(os.getenv("LLM_GPU_MIN_FREE_MB", "8000"))
ALLOW_BUSY_GPUS = os.getenv("LLM_ALLOW_BUSY_GPUS", "0").lower() in {"1", "true", "yes"}
POLL_INTERVAL_SEC = float(os.getenv("LLM_POLL_INTERVAL_SEC", "5"))
MAX_LOAD_RETRIES = int(os.getenv("LLM_MAX_LOAD_RETRIES", "3"))
DEVICE_MAP_STRATEGY = os.getenv("LLM_DEVICE_MAP", "auto").strip() or "auto"
DTYPE_STR = os.getenv("LLM_DTYPE", "bfloat16").strip().lower()
ATTN_IMPL = os.getenv("LLM_ATTN_IMPL", "sdpa").strip() or "sdpa"
PER_GPU_BUDGET_GIB = float(os.getenv("LLM_PER_GPU_BUDGET_GIB", "44"))
FIRST_GPU_RESERVE_GIB = float(os.getenv("LLM_FIRST_GPU_RESERVE_GIB", "4"))
CPU_MAX_MEMORY_GIB = float(os.getenv("LLM_CPU_MAX_MEMORY_GIB", "0"))
DISK_OFFLOAD_DIR = os.getenv("LLM_DISK_OFFLOAD_DIR", "").strip()
MODEL_LOAD_FACTOR = float(os.getenv("LLM_MODEL_LOAD_FACTOR", "1.10"))
MODEL_RUNTIME_EXTRA_GIB = float(os.getenv("LLM_MODEL_RUNTIME_EXTRA_GIB", "2.0"))
STRIP_THINK_TAGS = os.getenv("LLM_STRIP_THINK_TAGS", "1").lower() in {"1", "true", "yes"}
TARGET_QUESTION_ID = int(os.getenv("LLM_TARGET_QUESTION_ID", "-1"))


# ============================================================
# Model registry
# ============================================================

@dataclass(frozen=True)
class ModelSpec:
    alias: str
    hf_id: Optional[str]
    params_b: float


MODELS: List[ModelSpec] = [
    ModelSpec("Phi-3-medium-4k-instruct", "microsoft/Phi-3-medium-4k-instruct", 14.0),
    ModelSpec("Qwen1.5-14B-Chat", "Qwen/Qwen1.5-14B-Chat", 14.0),
    ModelSpec("granite-3.0-8b-instruct", "ibm-granite/granite-3.0-8b-instruct", 8.0),
    ModelSpec("granite-3.1-2b-instruct", "ibm-granite/granite-3.1-2b-instruct", 2.0),
    ModelSpec("Starling-LM-7B-beta", "Nexusflow/Starling-LM-7B-beta", 7.0),
    ModelSpec("granite-3.0-2b-instruct", "ibm-granite/granite-3.0-2b-instruct", 2.0),
    ModelSpec("Mistral-7B-Instruct-v0.2", "mistralai/Mistral-7B-Instruct-v0.2", 7.0),
    ModelSpec("Qwen1.5-7B-Chat", "Qwen/Qwen1.5-7B-Chat", 7.0),
    ModelSpec("gemma-7b-it", "google/gemma-7b-it", 7.0),
    ModelSpec("zephyr-7b-beta", "HuggingFaceH4/zephyr-7b-beta", 7.0),
    ModelSpec("phi-3-mini-4k-instruct", "microsoft/Phi-3-mini-4k-instruct", 3.8),
    ModelSpec("gemma-1.1-2b-it", "google/gemma-1.1-2b-it", 2.0),
    ModelSpec("Mistral-7B-Instruct-v0.1", "mistralai/Mistral-7B-Instruct-v0.1", 7.0),
    ModelSpec("gemma-2-27b-it", "google/gemma-2-27b-it", 27.0),
    ModelSpec("Mistral-Small-24B-Instruct-2501", "mistralai/Mistral-Small-24B-Instruct-2501", 24.0),
    ModelSpec("phi-4", "microsoft/phi-4", 15.0),
    ModelSpec("olmo-2-0325-32b-instruct", "allenai/OLMo-2-0325-32B-Instruct", 32.0),
    ModelSpec("gpt-4.1-nano-2025-04-14", None, 0.0),
    ModelSpec("gemma-2-2b-it", "google/gemma-2-2b-it", 2.0),
    ModelSpec("olmo-7b-instruct", "allenai/OLMo-7B-Instruct-hf", 7.0),
]
MODEL_SPEC_BY_ALIAS: Dict[str, ModelSpec] = {m.alias: m for m in MODELS}
MODEL_NAMES: List[str] = [m.alias for m in MODELS]


# ============================================================
# Data classes
# ============================================================

@dataclass(frozen=True)
class InputItem:
    seq: int
    raw_line_no: int
    obj: Dict[str, Any]
    id_sample: int


@dataclass
class ModelRunResult:
    model: str
    ok: bool
    lines_written: int
    sample_errors: int
    output_path: Path
    status_path: Path
    backend: str
    error: Optional[str] = None


@dataclass
class LocalTask:
    spec: ModelSpec
    local_dir: str
    weight_gib: float
    runtime_gib: float
    required_gpus: int
    attempts: int = 0


@dataclass
class WorkerInfo:
    task: LocalTask
    gpu_ids_phys: List[int]
    process: subprocess.Popen[Any]
    log_path: Path
    output_path: Path
    status_path: Path


# ============================================================
# Small helpers
# ============================================================


def _now_ts() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())


def _ensure_aiohttp_available() -> None:
    if aiohttp is None:
        raise RuntimeError("Missing dependency `aiohttp`. Please run: pip install -U aiohttp") from _AIOHTTP_IMPORT_ERROR


def _ensure_transformers_available() -> None:
    if AutoModelForCausalLM is None or AutoTokenizer is None:
        raise RuntimeError(
            "Missing dependency `transformers`. Please install transformers/accelerate/torch first."
        ) from _TRANSFORMERS_IMPORT_ERROR


def _ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def _safe_unlink(path: Path) -> None:
    try:
        if path.exists():
            path.unlink()
    except Exception:
        pass


def _safe_json_dump(path: Path, obj: Dict[str, Any]) -> None:
    _ensure_parent(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    tmp.replace(path)


def _safe_json_load(path: Path) -> Optional[Dict[str, Any]]:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _sanitize_name(s: str, max_len: int = 100) -> str:
    s = re.sub(r"[^A-Za-z0-9_.-]+", "_", (s or "").strip())
    return s[:max_len] if len(s) > max_len else s


def _record_prompt(obj: Dict[str, Any]) -> str:
    prompt_field = obj.get("prompt", "")
    if isinstance(prompt_field, list) and prompt_field:
        return str(prompt_field[0])
    return str(prompt_field)


def _prompt_hash(prompt: Any) -> str:
    s = json.dumps(prompt, ensure_ascii=False, separators=(",", ":"))
    import hashlib
    return hashlib.sha1(s.encode("utf-8")).hexdigest()[:16]


def _match_target_question(obj: Dict[str, Any]) -> bool:
    if TARGET_QUESTION_ID == -1:
        return True
    try:
        return int(obj.get("question_id", -999999)) == TARGET_QUESTION_ID
    except Exception:
        return False


def _task_root() -> Path:
    return Path(WORK_DIR_BASE) / RUN_TAG


def _task_paths(model_alias: str) -> Tuple[Path, Path]:
    root = _task_root()
    safe = _sanitize_name(model_alias)
    out_path = root / "model_outputs" / f"{safe}.jsonl"
    status_path = root / "status" / f"{safe}.json"
    return out_path, status_path


def _task_done(model_alias: str, input_jsonl: Optional[str] = None, num_samples: Optional[int] = None) -> bool:
    out_path, status_path = _task_paths(model_alias)
    status = _safe_json_load(status_path)
    if not (out_path.is_file() and status and status.get("ok") is True):
        return False
    if input_jsonl is not None and status.get("input_jsonl") != str(Path(input_jsonl).resolve()):
        return False
    if num_samples is not None and int(status.get("num_samples", -1)) != int(num_samples):
        return False
    return True


# ============================================================
# Input expansion: replicate each prompt 5 times with id_sample.
# ============================================================


def load_input_items(input_jsonl: str, num_samples: int) -> List[InputItem]:
    path = Path(input_jsonl).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Input not found: {path}")

    items: List[InputItem] = []
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
            except Exception:
                continue
            if not _match_target_question(obj):
                continue
            for sid in range(1, int(num_samples) + 1):
                seq = len(items)
                obj2 = dict(obj)
                obj2["id_sample"] = sid
                items.append(InputItem(seq=seq, raw_line_no=line_no, obj=obj2, id_sample=sid))
    return items


# ============================================================
# API helpers
# ============================================================

class RetryableAPIError(RuntimeError):
    pass


class NonRetryableAPIError(RuntimeError):
    pass


@dataclass(frozen=True)
class APIResource:
    api_type: str
    base_url: str
    api_key: str


def _build_request(
    *,
    api_cfg: APIResource,
    model_name: str,
    prompt: str,
    temperature: float,
    max_tokens: int,
) -> Tuple[str, Dict[str, str], Dict[str, Any]]:
    messages = [{"role": "user", "content": prompt}]
    if api_cfg.api_type == "openai":
        return (
            f"{api_cfg.base_url}/chat/completions",
            {"Authorization": f"Bearer {api_cfg.api_key}", "Content-Type": "application/json"},
            {
                "model": model_name,
                "messages": messages,
                "temperature": temperature,
                "top_p": 1.0,
                "max_tokens": max_tokens,
            },
        )
    raise ValueError("Only openai-compatible API is supported in this sampler.")


def _http_retryable(status: int) -> bool:
    return status in {408, 409, 425, 429, 500, 502, 503, 504}


async def _read_json_response(resp: aiohttp.ClientResponse) -> Dict[str, Any]:
    try:
        return await resp.json(content_type=None)
    except Exception:
        text = await resp.text()
        raise RuntimeError(f"Failed to parse JSON response: {text[:1200]}")


async def _call_chat_api_once(
    *,
    api_cfg: APIResource,
    session: aiohttp.ClientSession,
    model_name: str,
    prompt: str,
    temperature: float,
    max_tokens: int,
    timeout: float,
) -> str:
    url, headers, payload = _build_request(
        api_cfg=api_cfg,
        model_name=model_name,
        prompt=prompt,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    req_timeout = aiohttp.ClientTimeout(total=timeout)
    async with session.post(url, headers=headers, json=payload, timeout=req_timeout) as resp:
        if resp.status >= 400:
            text = await resp.text()
            msg = f"API call failed ({resp.status}): {text[:800]}"
            if _http_retryable(resp.status):
                raise RetryableAPIError(msg)
            raise NonRetryableAPIError(msg)
        data = await _read_json_response(resp)
    try:
        return (data["choices"][0]["message"]["content"] or "").strip()
    except Exception:
        pass
    try:
        return (data["choices"][0]["text"] or "").strip()
    except Exception:
        pass
    raise RuntimeError(f"Unrecognized API response schema: keys={list(data.keys())}")


async def _call_chat_api(
    *,
    api_cfg: APIResource,
    session: aiohttp.ClientSession,
    request_sem: asyncio.Semaphore,
    model_name: str,
    prompt: str,
    temperature: float,
    max_tokens: int,
    timeout: float,
) -> str:
    last_err: Optional[BaseException] = None
    for attempt in range(1, MAX_HTTP_RETRIES + 1):
        try:
            async with request_sem:
                return await _call_chat_api_once(
                    api_cfg=api_cfg,
                    session=session,
                    model_name=model_name,
                    prompt=prompt,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    timeout=timeout,
                )
        except asyncio.CancelledError:
            raise
        except NonRetryableAPIError:
            raise
        except (RetryableAPIError, aiohttp.ClientError, asyncio.TimeoutError, RuntimeError) as e:
            last_err = e
            if attempt >= MAX_HTTP_RETRIES:
                break
            sleep_s = min(RETRY_MAX_SEC, RETRY_BASE_SEC * (2 ** (attempt - 1)))
            sleep_s += random.uniform(0.0, 0.25)
            await asyncio.sleep(sleep_s)
    raise RuntimeError(f"API failed after retries for model={model_name}: {type(last_err).__name__}: {last_err}")


class OrderedJsonlWriter:
    def __init__(self, path: Path) -> None:
        _ensure_parent(path)
        self.path = path
        self._fp = open(path, "w", encoding="utf-8", buffering=1)
        self._lock = asyncio.Lock()
        self._next_seq = 0
        self._ready: Dict[int, Dict[str, Any]] = {}
        self._written = 0

    @property
    def written(self) -> int:
        return self._written

    async def add(self, seq: int, obj: Dict[str, Any]) -> int:
        async with self._lock:
            self._ready[seq] = obj
            while self._next_seq in self._ready:
                data = self._ready.pop(self._next_seq)
                self._fp.write(json.dumps(data, ensure_ascii=False) + "\n")
                self._written += 1
                self._next_seq += 1
            return self._written

    def close(self) -> None:
        try:
            self._fp.close()
        except Exception:
            pass


async def probe_api_model(
    *,
    api_cfg: APIResource,
    session: aiohttp.ClientSession,
    model_name: str,
) -> bool:
    try:
        _ = await _call_chat_api_once(
            api_cfg=api_cfg,
            session=session,
            model_name=model_name,
            prompt="Reply with exactly OK.",
            temperature=0.0,
            max_tokens=8,
            timeout=min(30.0, REQUEST_TIMEOUT),
        )
        return True
    except Exception:
        return False


async def probe_api_models(
    *,
    api_cfg: APIResource,
    specs: Sequence[ModelSpec],
    concurrency: int,
) -> Dict[str, bool]:
    _ensure_aiohttp_available()
    sem = asyncio.Semaphore(max(1, concurrency))
    connector = aiohttp.TCPConnector(limit=max(1, concurrency), limit_per_host=max(1, concurrency), ttl_dns_cache=300)
    timeout = aiohttp.ClientTimeout(total=None, connect=min(REQUEST_TIMEOUT, 15.0))
    results: Dict[str, bool] = {}

    async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
        async def _one(spec: ModelSpec) -> None:
            async with sem:
                ok = await probe_api_model(api_cfg=api_cfg, session=session, model_name=spec.alias)
                results[spec.alias] = ok
                print(f"[Probe][API] model={spec.alias} -> {'API' if ok else 'not_api'}", flush=True)

        await asyncio.gather(*[_one(spec) for spec in specs])
    return results


async def _run_api_model_to_file(
    *,
    spec: ModelSpec,
    input_items: Sequence[InputItem],
    input_jsonl: str,
    api_cfg: APIResource,
    session: aiohttp.ClientSession,
    request_sem: asyncio.Semaphore,
    per_model_concurrency: int,
    temperature: float,
    max_tokens: int,
    timeout: float,
    worker_log_every: int,
    num_samples: int,
) -> ModelRunResult:
    out_path, status_path = _task_paths(spec.alias)
    _safe_unlink(out_path)
    _safe_unlink(status_path)
    writer = OrderedJsonlWriter(out_path)
    sample_errors = 0
    queue: asyncio.Queue[Optional[InputItem]] = asyncio.Queue()
    for item in input_items:
        queue.put_nowait(item)

    worker_count = max(1, min(per_model_concurrency, len(input_items) if input_items else 1))

    async def handle_item(item: InputItem) -> None:
        nonlocal sample_errors
        obj = dict(item.obj)
        prompt = _record_prompt(obj)
        try:
            answer = await _call_chat_api(
                api_cfg=api_cfg,
                session=session,
                request_sem=request_sem,
                model_name=spec.alias,
                prompt=prompt,
                temperature=temperature,
                max_tokens=max_tokens,
                timeout=timeout,
            )
            out_obj = dict(obj)
            out_obj["model"] = spec.alias
            out_obj["answer"] = answer
            out_obj["backend"] = f"api:{api_cfg.api_type}"
            out_obj["generated_at"] = _now_ts()
            out_obj["id_sample"] = int(item.id_sample)
        except Exception as e:
            out_obj = dict(obj)
            out_obj["model"] = spec.alias
            out_obj["answer"] = ""
            out_obj["backend"] = f"api:{api_cfg.api_type}"
            out_obj["generated_at"] = _now_ts()
            out_obj["id_sample"] = int(item.id_sample)
            out_obj["error"] = f"{type(e).__name__}: {e}"
            sample_errors += 1

        written_now = await writer.add(item.seq, out_obj)
        if worker_log_every > 0 and (written_now == 1 or written_now % worker_log_every == 0 or written_now == len(input_items)):
            print(f"[API][Model] model={spec.alias} done={written_now}/{len(input_items)} errors={sample_errors}", flush=True)

    async def worker() -> None:
        while True:
            item = await queue.get()
            try:
                if item is None:
                    return
                await handle_item(item)
            finally:
                queue.task_done()

    workers = [asyncio.create_task(worker()) for _ in range(worker_count)]
    try:
        await queue.join()
        for _ in workers:
            queue.put_nowait(None)
        await asyncio.gather(*workers)
        _safe_json_dump(
            status_path,
            {
                "ok": True,
                "backend": f"api:{api_cfg.api_type}",
                "model": spec.alias,
                "input_jsonl": str(Path(input_jsonl).resolve()),
                "lines_written": writer.written,
                "sample_errors": sample_errors,
                "generated_at": _now_ts(),
                "num_samples": int(num_samples),
            },
        )
        return ModelRunResult(
            model=spec.alias,
            ok=True,
            lines_written=writer.written,
            sample_errors=sample_errors,
            output_path=out_path,
            status_path=status_path,
            backend="api",
        )
    except Exception as e:
        _safe_json_dump(
            status_path,
            {
                "ok": False,
                "backend": f"api:{api_cfg.api_type}",
                "model": spec.alias,
                "input_jsonl": str(Path(input_jsonl).resolve()),
                "lines_written": writer.written,
                "sample_errors": sample_errors,
                "generated_at": _now_ts(),
                "error": f"{type(e).__name__}: {e}",
                "num_samples": int(num_samples),
            },
        )
        return ModelRunResult(
            model=spec.alias,
            ok=False,
            lines_written=writer.written,
            sample_errors=sample_errors,
            output_path=out_path,
            status_path=status_path,
            backend="api",
            error=f"{type(e).__name__}: {e}",
        )
    finally:
        for t in workers:
            if not t.done():
                t.cancel()
        await asyncio.gather(*workers, return_exceptions=True)
        writer.close()


async def run_api_models(
    *,
    specs: Sequence[ModelSpec],
    input_items: Sequence[InputItem],
    input_jsonl: str,
    api_cfg: APIResource,
    max_concurrency: int,
    max_models_in_flight: int,
    per_model_concurrency: int,
    temperature: float,
    max_tokens: int,
    timeout: float,
    worker_log_every: int,
    force: bool,
    num_samples: int,
) -> List[ModelRunResult]:
    _ensure_aiohttp_available()
    request_sem = asyncio.Semaphore(max_concurrency)
    model_sem = asyncio.Semaphore(max(1, max_models_in_flight))
    connector = aiohttp.TCPConnector(limit=max_concurrency, limit_per_host=max_concurrency, ttl_dns_cache=300)
    timeout_obj = aiohttp.ClientTimeout(total=None, connect=min(timeout, 30.0))

    async with aiohttp.ClientSession(connector=connector, timeout=timeout_obj) as session:
        results: List[ModelRunResult] = []
        tasks: List[asyncio.Task[ModelRunResult]] = []

        async def _guarded(spec: ModelSpec) -> ModelRunResult:
            async with model_sem:
                print(f"[API][START] model={spec.alias}", flush=True)
                return await _run_api_model_to_file(
                    spec=spec,
                    input_items=input_items,
                    input_jsonl=input_jsonl,
                    api_cfg=api_cfg,
                    session=session,
                    request_sem=request_sem,
                    per_model_concurrency=per_model_concurrency,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    timeout=timeout,
                    worker_log_every=worker_log_every,
                    num_samples=num_samples,
                )

        for spec in specs:
            if not force and _task_done(spec.alias, input_jsonl, num_samples):
                out_path, status_path = _task_paths(spec.alias)
                status = _safe_json_load(status_path) or {}
                print(f"[API][SKIP] model={spec.alias} already done", flush=True)
                results.append(
                    ModelRunResult(
                        model=spec.alias,
                        ok=True,
                        lines_written=int(status.get("lines_written", 0)),
                        sample_errors=int(status.get("sample_errors", 0)),
                        output_path=out_path,
                        status_path=status_path,
                        backend="api",
                    )
                )
                continue
            tasks.append(asyncio.create_task(_guarded(spec)))

        if tasks:
            gathered = await asyncio.gather(*tasks, return_exceptions=True)
            for item in gathered:
                if isinstance(item, Exception):
                    print(f"[API][WARN] unexpected task exception: {type(item).__name__}: {item}", flush=True)
                    continue
                results.append(item)

        order = {spec.alias: idx for idx, spec in enumerate(specs)}
        results.sort(key=lambda x: order.get(x.model, 10**9))
        return results


# ============================================================
# Local-model helpers
# ============================================================


def _gib_from_bytes(n: int) -> float:
    return n / float(1024 ** 3)


def _candidate_dtypes() -> List[Any]:
    requested = DTYPE_STR
    out: List[Any] = []

    def _append(x: Any) -> None:
        if x not in out:
            out.append(x)

    if requested in {"bf16", "bfloat16"}:
        _append(torch.bfloat16)
        _append(torch.float16)
        _append("auto")
    elif requested in {"fp16", "float16"}:
        _append(torch.float16)
        _append(torch.bfloat16)
        _append("auto")
    elif requested in {"auto", ""}:
        _append("auto")
        _append(torch.bfloat16)
        _append(torch.float16)
    else:
        _append(torch.float32)
        _append(torch.float16)
        _append("auto")
    return out


def _visible_physical_gpu_ids() -> Optional[List[int]]:
    cvd = os.getenv("CUDA_VISIBLE_DEVICES", "").strip()
    if not cvd:
        return None
    if cvd.lower() in {"none", "void", "nodevfiles"}:
        return []
    ids: List[int] = []
    for x in cvd.split(","):
        x = x.strip()
        if not x:
            continue
        try:
            ids.append(int(x))
        except Exception:
            pass
    return ids


def _query_nvidia_smi() -> List[Dict[str, int]]:
    cmd = [
        "nvidia-smi",
        "--query-gpu=index,memory.total,memory.used,memory.free,utilization.gpu",
        "--format=csv,noheader,nounits",
    ]
    out = subprocess.check_output(cmd, encoding="utf-8", stderr=subprocess.DEVNULL)
    rows: List[Dict[str, int]] = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 5:
            continue
        rows.append(
            {
                "index": int(parts[0]),
                "total": int(parts[1]),
                "used": int(parts[2]),
                "free": int(parts[3]),
                "util": int(parts[4]) if parts[4] else 0,
            }
        )
    return rows


def _visible_gpu_stats() -> List[Dict[str, int]]:
    try:
        stats = _query_nvidia_smi()
    except Exception:
        cnt = 0
        try:
            cnt = torch.cuda.device_count()
        except Exception:
            cnt = 0
        return [{"index": i, "total": 0, "used": 0, "free": 0, "util": 0} for i in range(cnt)]
    visible_phys = _visible_physical_gpu_ids()
    if visible_phys is None:
        return stats
    visible_set = set(visible_phys)
    return [x for x in stats if x["index"] in visible_set]


def _gpu_is_idle(stat: Dict[str, int]) -> bool:
    return stat["used"] <= GPU_MAX_USED_MB and stat["util"] <= GPU_MAX_UTIL and stat["free"] >= GPU_MIN_FREE_MB


def _pick_gpu_group(stats: List[Dict[str, int]], needed: int, reserved: Iterable[int]) -> Optional[List[int]]:
    reserved_set = set(reserved)
    eligible = [s for s in stats if s["index"] not in reserved_set and s["free"] >= GPU_MIN_FREE_MB]
    idle = [s for s in eligible if _gpu_is_idle(s)]
    pool = idle
    if len(pool) < needed:
        if not ALLOW_BUSY_GPUS:
            return None
        pool = sorted(eligible, key=lambda x: (-x["free"], x["util"], x["used"]))
    else:
        pool = sorted(pool, key=lambda x: (-x["free"], x["util"], x["used"]))
    if len(pool) < needed:
        return None
    return [x["index"] for x in pool[:needed]]


def _build_max_memory(num_visible_gpus: int) -> Dict[Any, str]:
    max_memory: Dict[Any, str] = {}
    for i in range(num_visible_gpus):
        budget = PER_GPU_BUDGET_GIB
        if i == 0:
            budget = max(1.0, PER_GPU_BUDGET_GIB - FIRST_GPU_RESERVE_GIB)
        max_memory[i] = f"{budget:.0f}GiB"
    if CPU_MAX_MEMORY_GIB > 0:
        max_memory["cpu"] = f"{CPU_MAX_MEMORY_GIB:.0f}GiB"
    return max_memory


def _weight_files_in_dir(model_dir: str) -> List[Path]:
    p = Path(model_dir)
    patterns = ["*.safetensors", "pytorch_model*.bin", "*.pth", "*.pt"]
    for pattern in patterns:
        files = [x for x in p.glob(pattern) if x.is_file()]
        if files:
            return sorted(files)
    return []


def actual_weight_size_gib(model_dir: str) -> Optional[float]:
    files = _weight_files_in_dir(model_dir)
    if not files:
        return None
    return _gib_from_bytes(sum(x.stat().st_size for x in files))


def estimated_weight_size_gib_from_params(params_b: float) -> float:
    return (params_b * 2_000_000_000.0) / float(1024 ** 3)


def estimate_runtime_gib(weight_gib: float) -> float:
    return weight_gib * MODEL_LOAD_FACTOR + MODEL_RUNTIME_EXTRA_GIB


def estimate_required_gpus(runtime_gib: float, visible_gpu_count: int) -> int:
    if visible_gpu_count <= 0:
        return 0
    first_gpu_budget = max(1.0, PER_GPU_BUDGET_GIB - FIRST_GPU_RESERVE_GIB)
    for n in range(1, visible_gpu_count + 1):
        total_budget = first_gpu_budget + max(0, n - 1) * PER_GPU_BUDGET_GIB
        if runtime_gib <= total_budget:
            return n
    return visible_gpu_count


def _finalize_model_dir_candidate(path: Path) -> Optional[Path]:
    if not path.exists() or path.is_file():
        return None
    if (path / "config.json").is_file():
        return path
    snapshots = path / "snapshots"
    if snapshots.is_dir():
        cands = [p for p in snapshots.iterdir() if p.is_dir()]
        cands.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        for c in cands:
            if (c / "config.json").is_file():
                return c
    return None


def resolve_local_model_dir(spec: ModelSpec, root_dir: str) -> Optional[str]:
    if not spec.hf_id:
        return None
    root = Path(root_dir)
    if not root.is_dir():
        return None
    org, name = spec.hf_id.split("/", 1)
    candidates: List[Path] = [
        root / spec.alias,
        root / spec.hf_id,
        root / org / name,
        root / spec.alias.replace("/", "_"),
        root / spec.alias.replace("/", "--"),
        root / spec.hf_id.replace("/", "_"),
        root / spec.hf_id.replace("/", "--"),
        root / f"models--{org}--{name}",
        root / name,
    ]
    seen: set[str] = set()
    for c in candidates:
        sc = str(c)
        if sc in seen:
            continue
        seen.add(sc)
        found = _finalize_model_dir_candidate(c)
        if found is not None:
            return str(found)
    return None


def _is_phi3_model(model_name: str) -> bool:
    s = model_name.strip().lower()
    return s.startswith("phi-3") or s.startswith("phi3")


def _is_openchat_model(model_name: str) -> bool:
    s = model_name.strip().lower()
    return s in {"openchat_3.5", "openchat-3.5-0106"}


def _load_tokenizer(model_dir: str):
    _ensure_transformers_available()
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True, local_files_only=True, use_fast=True)
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True, local_files_only=True, use_fast=False)
    if getattr(tokenizer, "pad_token_id", None) is None and getattr(tokenizer, "eos_token_id", None) is not None:
        eos = tokenizer.eos_token_id
        if isinstance(eos, list):
            tokenizer.pad_token_id = int(eos[0])
        else:
            tokenizer.pad_token_id = int(eos)
    return tokenizer


def _manual_prompt_for_model(model_name: str, tokenizer: Any, prompt: str) -> Optional[str]:
    s = model_name.strip().lower()
    bos = getattr(tokenizer, "bos_token", None) or ""
    if s in {"openchat_3.5", "openchat-3.5-0106"}:
        return f"{bos}GPT4 Correct User: {prompt}<|end_of_turn|>GPT4 Correct Assistant:"
    if s == "phi-3-small-8k-instruct":
        bos_small = bos or "<|endoftext|>"
        return f"{bos_small}<|user|>\n{prompt}<|end|>\n<|assistant|>\n"
    if s == "phi-3-mini-128k-instruct":
        bos_phi = bos or "<s>"
        return f"{bos_phi}<|system|>\nYou are a helpful assistant.<|end|>\n<|user|>\n{prompt}<|end|>\n<|assistant|>\n"
    if _is_phi3_model(model_name):
        bos_phi = bos or "<s>"
        return f"{bos_phi}<|user|>\n{prompt}<|end|>\n<|assistant|>\n"
    return None


def _model_stop_strings(model_name: str) -> List[str]:
    s = model_name.strip().lower()
    if s in {"openchat_3.5", "openchat-3.5-0106"}:
        return ["<|end_of_turn|>"]
    if s.startswith("qwen"):
        return ["<|im_end|>"]
    if _is_phi3_model(model_name):
        return ["<|end|>", "<|endoftext|>"]
    return []


def _strip_at_first(text: str, stop_strings: List[str]) -> str:
    for marker in stop_strings:
        pos = text.find(marker)
        if pos != -1:
            return text[:pos]
    return text


def _strip_reasoning_markup(text: str) -> str:
    if not STRIP_THINK_TAGS:
        return text.strip()
    patterns = [
        r"(?is)<think>.*?</think>",
        r"(?is)<thinking>.*?</thinking>",
        r"(?is)<reasoning>.*?</reasoning>",
        r"(?is)<scratchpad>.*?</scratchpad>",
        r"(?is)<analysis>.*?</analysis>",
    ]
    for pat in patterns:
        text = re.sub(pat, "", text)
    return text.strip()


@contextmanager
def _trusted_local_bin_load_context():
    yield


def _load_local_model_hf(model_name: str, model_dir: str):
    _ensure_transformers_available()
    tokenizer = _load_tokenizer(model_dir)
    num_visible_gpus = torch.cuda.device_count()
    max_memory = _build_max_memory(num_visible_gpus)
    has_safetensors = any(p.suffix == ".safetensors" for p in _weight_files_in_dir(model_dir))
    last_error: Optional[BaseException] = None
    for dtype_obj in _candidate_dtypes():
        for attn_impl in [ATTN_IMPL, "eager", None]:
            load_kwargs: Dict[str, Any] = dict(
                trust_remote_code=True,
                local_files_only=True,
                device_map=DEVICE_MAP_STRATEGY,
                max_memory=max_memory,
                low_cpu_mem_usage=True,
            )
            if dtype_obj is not None:
                load_kwargs["torch_dtype"] = dtype_obj
            if attn_impl:
                load_kwargs["attn_implementation"] = attn_impl
            if DISK_OFFLOAD_DIR:
                load_kwargs["offload_folder"] = DISK_OFFLOAD_DIR
            if has_safetensors:
                load_kwargs["use_safetensors"] = True
            try:
                with _trusted_local_bin_load_context():
                    model = AutoModelForCausalLM.from_pretrained(model_dir, **load_kwargs)
                model.eval()
                return model, tokenizer
            except Exception as e:
                last_error = e
                continue
    raise RuntimeError(f"Unable to load model from {model_dir}: {last_error}")


def _pick_input_device(model) -> torch.device:
    hf_map = getattr(model, "hf_device_map", None)
    if isinstance(hf_map, dict):
        for dev in hf_map.values():
            if isinstance(dev, int):
                return torch.device(f"cuda:{dev}")
            if isinstance(dev, str) and dev.startswith("cuda"):
                return torch.device(dev)
    try:
        first_param = next(model.parameters())
        return first_param.device
    except Exception:
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def _build_inputs(model_name: str, tokenizer, prompt: str) -> Dict[str, torch.Tensor]:
    manual_prompt = _manual_prompt_for_model(model_name, tokenizer, prompt)
    if manual_prompt is not None:
        enc = tokenizer(manual_prompt, return_tensors="pt", add_special_tokens=False)
    else:
        messages = [{"role": "user", "content": prompt}]
        if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
            try:
                enc = tokenizer.apply_chat_template(
                    messages,
                    tokenize=True,
                    add_generation_prompt=True,
                    return_dict=True,
                    return_tensors="pt",
                )
            except TypeError:
                ids = tokenizer.apply_chat_template(
                    messages,
                    tokenize=True,
                    add_generation_prompt=True,
                    return_tensors="pt",
                )
                enc = ids if isinstance(ids, dict) else {"input_ids": ids}
            except Exception:
                enc = tokenizer(prompt, return_tensors="pt")
        else:
            enc = tokenizer(prompt, return_tensors="pt")
    if "attention_mask" not in enc:
        enc["attention_mask"] = torch.ones_like(enc["input_ids"])
    return {k: v for k, v in enc.items() if k in {"input_ids", "attention_mask", "position_ids"}}


@torch.inference_mode()
def _local_generate(model, tokenizer, prompt: str, model_name: str, temperature: float, top_p: float) -> str:
    enc = _build_inputs(model_name, tokenizer, prompt)
    input_device = _pick_input_device(model)
    enc = {k: v.to(input_device) for k, v in enc.items()}

    eos_id = getattr(tokenizer, "eos_token_id", None)
    pad_id = getattr(tokenizer, "pad_token_id", None)
    do_sample = temperature > 0.0
    gen_kwargs: Dict[str, Any] = {
        "max_new_tokens": MAX_NEW_TOKENS,
        "do_sample": do_sample,
        "use_cache": True,
        "pad_token_id": pad_id,
        "eos_token_id": eos_id,
    }
    if do_sample:
        gen_kwargs["temperature"] = temperature
        gen_kwargs["top_p"] = top_p
    try:
        out = model.generate(**enc, **gen_kwargs)
    except TypeError as e:
        if "position_ids" in str(e) or "token_type_ids" in str(e):
            enc2 = {k: v for k, v in enc.items() if k in {"input_ids", "attention_mask"}}
            out = model.generate(**enc2, **gen_kwargs)
            enc = enc2
        else:
            raise
    in_len = enc["input_ids"].shape[-1]
    gen_ids = out[0, in_len:]
    text = tokenizer.decode(gen_ids, skip_special_tokens=True)
    text = _strip_at_first(text, _model_stop_strings(model_name))
    text = _strip_reasoning_markup(text)
    return text.strip()


def _worker_main(args: argparse.Namespace) -> int:
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    try:
        torch.set_num_threads(1)
    except Exception:
        pass

    output_path = Path(args.model_output)
    status_path = Path(args.status_path)
    model_name = args.model_name
    model_dir = args.local_dir
    input_jsonl = args.input
    num_samples = int(args.num_samples)
    temperature = float(args.temperature)
    top_p = float(args.top_p)

    _safe_unlink(output_path)
    _safe_unlink(status_path)
    _ensure_parent(output_path)
    _ensure_parent(status_path)

    if not torch.cuda.is_available():
        _safe_json_dump(
            status_path,
            {
                "ok": False,
                "phase": "load",
                "model": model_name,
                "input_jsonl": str(Path(input_jsonl).resolve()),
                "generated_at": _now_ts(),
                "error": "CUDA is not available inside worker process.",
                "num_samples": num_samples,
            },
        )
        return 1

    try:
        model, tokenizer = _load_local_model_hf(model_name, model_dir)
    except Exception as e:
        _safe_json_dump(
            status_path,
            {
                "ok": False,
                "phase": "load",
                "model": model_name,
                "input_jsonl": str(Path(input_jsonl).resolve()),
                "generated_at": _now_ts(),
                "error": f"{type(e).__name__}: {e}",
                "num_samples": num_samples,
            },
        )
        return 2

    items = load_input_items(input_jsonl, num_samples)
    n = 0
    sample_errors = 0
    progress_every = 20

    try:
        with open(output_path, "w", encoding="utf-8", buffering=1) as fout:
            for item in items:
                obj = dict(item.obj)
                prompt = _record_prompt(obj)
                try:
                    answer = _local_generate(model, tokenizer, prompt, model_name=model_name, temperature=temperature, top_p=top_p)
                    out_obj = dict(obj)
                    out_obj["model"] = model_name
                    out_obj["answer"] = answer
                    out_obj["backend"] = "local:hf-auto"
                    out_obj["generated_at"] = _now_ts()
                    out_obj["id_sample"] = int(item.id_sample)
                except Exception as e:
                    out_obj = dict(obj)
                    out_obj["model"] = model_name
                    out_obj["answer"] = ""
                    out_obj["backend"] = "local:hf-auto"
                    out_obj["generated_at"] = _now_ts()
                    out_obj["id_sample"] = int(item.id_sample)
                    out_obj["error"] = f"{type(e).__name__}: {e}"
                    sample_errors += 1
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                fout.write(json.dumps(out_obj, ensure_ascii=False) + "\n")
                n += 1
                if n == 1 or n % progress_every == 0:
                    print(f"[LOCAL][Worker] model={model_name} done={n}/{len(items)} errors={sample_errors}", flush=True)
    finally:
        try:
            del model
            del tokenizer
        except Exception:
            pass
        gc.collect()
        if torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass

    _safe_json_dump(
        status_path,
        {
            "ok": True,
            "phase": "done",
            "model": model_name,
            "input_jsonl": str(Path(input_jsonl).resolve()),
            "generated_at": _now_ts(),
            "lines_written": n,
            "sample_errors": sample_errors,
            "num_samples": num_samples,
            "backend": "local:hf-auto",
        },
    )
    return 0


def _launch_local_worker(task: LocalTask, gpu_ids_phys: List[int], input_jsonl: str, num_samples: int, temperature: float, top_p: float) -> WorkerInfo:
    out_path, status_path = _task_paths(task.spec.alias)
    log_path = _task_root() / "logs" / f"{_sanitize_name(task.spec.alias)}.log"
    _ensure_parent(out_path)
    _ensure_parent(status_path)
    _ensure_parent(log_path)

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ",".join(str(x) for x in gpu_ids_phys)
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")

    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--local-worker",
        "--input", str(Path(input_jsonl).resolve()),
        "--model-name", task.spec.alias,
        "--local-dir", str(Path(task.local_dir).resolve()),
        "--model-output", str(out_path),
        "--status-path", str(status_path),
        "--num-samples", str(num_samples),
        "--temperature", str(temperature),
        "--top-p", str(top_p),
    ]

    log_f = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, env=env)
    log_f.close()
    print(
        f"[LOCAL][LAUNCH] model={task.spec.alias} gpus={gpu_ids_phys} need={task.required_gpus} "
        f"runtime≈{task.runtime_gib:.1f}GiB log={log_path}",
        flush=True,
    )
    return WorkerInfo(task=task, gpu_ids_phys=list(gpu_ids_phys), process=proc, log_path=log_path, output_path=out_path, status_path=status_path)


def plan_local_tasks(specs: Sequence[ModelSpec], hf_models_dir: str) -> List[LocalTask]:
    visible_count = len(_visible_gpu_stats())
    tasks: List[LocalTask] = []
    for spec in specs:
        local_dir = resolve_local_model_dir(spec, hf_models_dir)
        if local_dir is None:
            continue
        weight_gib = actual_weight_size_gib(local_dir) or estimated_weight_size_gib_from_params(spec.params_b)
        runtime_gib = estimate_runtime_gib(weight_gib)
        required_gpus = max(1, estimate_required_gpus(runtime_gib, max(1, visible_count)))
        tasks.append(LocalTask(spec=spec, local_dir=local_dir, weight_gib=weight_gib, runtime_gib=runtime_gib, required_gpus=required_gpus))
    return tasks


def run_local_scheduler(
    *,
    tasks: Sequence[LocalTask],
    input_jsonl: str,
    num_samples: int,
    temperature: float,
    top_p: float,
    force: bool,
) -> List[ModelRunResult]:
    visible_stats = _visible_gpu_stats()
    if not visible_stats:
        raise RuntimeError("No visible GPUs found. Check CUDA / nvidia-smi / CUDA_VISIBLE_DEVICES.")

    pending: List[LocalTask] = [t for t in tasks if force or not _task_done(t.spec.alias, input_jsonl, num_samples)]
    running: Dict[str, WorkerInfo] = {}
    finished: List[ModelRunResult] = []
    total_visible = len(visible_stats)

    if not pending:
        for t in tasks:
            out_path, status_path = _task_paths(t.spec.alias)
            status = _safe_json_load(status_path) or {}
            finished.append(
                ModelRunResult(
                    model=t.spec.alias,
                    ok=True,
                    lines_written=int(status.get("lines_written", 0)),
                    sample_errors=int(status.get("sample_errors", 0)),
                    output_path=out_path,
                    status_path=status_path,
                    backend="local",
                )
            )
        return finished

    try:
        while pending or running:
            for alias, info in list(running.items()):
                ret = info.process.poll()
                if ret is None:
                    continue
                status = _safe_json_load(info.status_path) or {}
                ok = bool(status.get("ok") is True and info.output_path.is_file())
                if ok:
                    print(f"[LOCAL][DONE] model={alias} gpus={info.gpu_ids_phys}", flush=True)
                    finished.append(
                        ModelRunResult(
                            model=alias,
                            ok=True,
                            lines_written=int(status.get("lines_written", 0)),
                            sample_errors=int(status.get("sample_errors", 0)),
                            output_path=info.output_path,
                            status_path=info.status_path,
                            backend="local",
                        )
                    )
                else:
                    print(f"[LOCAL][FAIL] model={alias} ret={ret} log={info.log_path}", flush=True)
                    if info.task.attempts + 1 < MAX_LOAD_RETRIES:
                        info.task.attempts += 1
                        info.task.required_gpus = min(total_visible, max(info.task.required_gpus + 1, info.task.required_gpus * 2))
                        pending.append(info.task)
                        print(f"[LOCAL][REQUEUE] model={alias} attempt={info.task.attempts} need_gpus={info.task.required_gpus}", flush=True)
                    else:
                        finished.append(
                            ModelRunResult(
                                model=alias,
                                ok=False,
                                lines_written=int(status.get("lines_written", 0)),
                                sample_errors=int(status.get("sample_errors", 0)),
                                output_path=info.output_path,
                                status_path=info.status_path,
                                backend="local",
                                error=str(status.get("error", f"worker_exit={ret}")),
                            )
                        )
                running.pop(alias, None)

            launched_any = False
            stats_now = _visible_gpu_stats()
            reserved = {gid for info in running.values() for gid in info.gpu_ids_phys}
            pending.sort(key=lambda x: (-x.required_gpus, MODEL_NAMES.index(x.spec.alias)))
            for task in list(pending):
                gpu_group = _pick_gpu_group(stats_now, task.required_gpus, reserved)
                if gpu_group is None:
                    continue
                pending.remove(task)
                worker = _launch_local_worker(task, gpu_group, input_jsonl, num_samples, temperature, top_p)
                running[task.spec.alias] = worker
                reserved.update(gpu_group)
                launched_any = True

            if pending or running:
                if not launched_any:
                    time.sleep(POLL_INTERVAL_SEC)
    except KeyboardInterrupt:
        print("[LOCAL][INTERRUPT] terminating workers...", flush=True)
        for info in running.values():
            try:
                info.process.terminate()
            except Exception:
                pass
        raise

    finished.sort(key=lambda r: MODEL_NAMES.index(r.model) if r.model in MODEL_NAMES else 10**9)
    return finished


# ============================================================
# Merge
# ============================================================


def merge_outputs(specs: Sequence[ModelSpec], output_jsonl: str, out_mode: str) -> int:
    out_path = Path(output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_mode == "w" and out_path.exists():
        out_path.unlink()
    written = 0
    mode = "a" if out_path.exists() else "w"
    with open(out_path, mode, encoding="utf-8") as fout:
        for spec in specs:
            model_out, status_path = _task_paths(spec.alias)
            if not model_out.is_file():
                continue
            status = _safe_json_load(status_path) or {}
            if status.get("ok") is not True:
                continue
            with open(model_out, "r", encoding="utf-8") as fin:
                for line in fin:
                    if not line.strip():
                        continue
                    fout.write(line)
                    written += 1
    return written


# ============================================================
# Main
# ============================================================


def parse_models_arg(models_arg: Optional[str]) -> List[ModelSpec]:
    if not models_arg or not models_arg.strip():
        return list(MODELS)
    selected = [x.strip() for x in models_arg.split(",") if x.strip()]
    missing = [m for m in selected if m not in MODEL_SPEC_BY_ALIAS]
    if missing:
        raise ValueError(f"Unknown model aliases: {missing}")
    return [MODEL_SPEC_BY_ALIAS[m] for m in selected]


def print_plan(
    *,
    selected_specs: Sequence[ModelSpec],
    api_specs: Sequence[ModelSpec],
    local_tasks: Sequence[LocalTask],
    unavailable: Sequence[str],
    input_items: Sequence[InputItem],
    input_jsonl: str,
    output_jsonl: str,
    num_samples: int,
    temperature: float,
    top_p: float,
    max_new_tokens: int,
) -> None:
    print("=" * 140)
    print(f"[INPUT] {input_jsonl}")
    print(f"[OUTPUT] {output_jsonl}")
    print(f"[WORKDIR] {_task_root()}")
    print(f"[SETTINGS] num_samples={num_samples} temperature={temperature} top_p={top_p} max_new_tokens={max_new_tokens}")
    print(f"[EXPANDED INPUT] prompts_x_samples={len(input_items)}")
    print("-" * 140)
    print(f"[ROUTING] api={len(api_specs)} local={len(local_tasks)} unavailable={len(unavailable)}")
    print("  API models:", [s.alias for s in api_specs])
    print("  Local models:", [t.spec.alias for t in local_tasks])
    print("  Unavailable:", list(unavailable))
    print("=" * 140)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Unified response sampler. It can generate through an OpenAI-compatible API, "
            "local Hugging Face checkpoints on GPUs, or automatic API/local routing. "
            "It writes one merged JSONL with id_sample=1..N."
        )
    )
    parser.add_argument("--input", default=INPUT_JSONL)
    parser.add_argument("--output", default=OUTPUT_JSONL)
    parser.add_argument("--models", default=None, help="Optional comma-separated subset of model aliases")
    parser.add_argument("--hf-models-dir", default=HF_MODELS_DIR)
    parser.add_argument("--num-samples", type=int, default=NUM_SAMPLES)
    parser.add_argument("--temperature", type=float, default=SAMPLING_TEMPERATURE)
    parser.add_argument("--top-p", type=float, default=SAMPLING_TOP_P)
    parser.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
    parser.add_argument("--max-api-concurrency", type=int, default=MAX_API_CONCURRENCY)
    parser.add_argument("--max-api-models-in-flight", type=int, default=MAX_API_MODELS_IN_FLIGHT)
    parser.add_argument("--per-model-api-concurrency", type=int, default=32)
    parser.add_argument("--api-probe-concurrency", type=int, default=API_PROBE_CONCURRENCY)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true", help="Force rerun even if per-model outputs already completed")
    parser.add_argument("--skip-api-probe", action="store_true", help="Do not probe API; route all possible models to local")
    parser.add_argument("--api-only", action="store_true")
    parser.add_argument("--local-only", action="store_true")

    # Hidden worker args.
    parser.add_argument("--local-worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--model-name", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--local-dir", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--model-output", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--status-path", default=None, help=argparse.SUPPRESS)

    args = parser.parse_args()

    if args.local_worker:
        rc = _worker_main(args)
        raise SystemExit(rc)

    if args.api_only and args.local_only:
        raise ValueError("--api-only and --local-only cannot both be set")
    if args.num_samples <= 0:
        raise ValueError("--num-samples must be >= 1")
    if args.max_api_concurrency <= 0:
        raise ValueError("--max-api-concurrency must be >= 1")

    selected_specs = parse_models_arg(args.models)
    input_jsonl = str(Path(args.input).resolve())
    output_jsonl = str(Path(args.output).resolve())
    input_items = load_input_items(input_jsonl, int(args.num_samples))

    api_available: Dict[str, bool] = {spec.alias: False for spec in selected_specs}
    api_cfg = APIResource(api_type=API_TYPE, base_url=BASE_URL, api_key=API_KEY)
    if not args.local_only and not args.skip_api_probe and API_KEY:
        print("[Plan] probing API model availability...", flush=True)
        api_available = asyncio.run(
            probe_api_models(
                api_cfg=api_cfg,
                specs=selected_specs,
                concurrency=int(args.api_probe_concurrency),
            )
        )
    elif args.api_only and not API_KEY:
        raise RuntimeError("--api-only was set but LLM_API_KEY is missing.")

    local_tasks_all = plan_local_tasks(selected_specs, args.hf_models_dir)
    local_task_by_alias = {t.spec.alias: t for t in local_tasks_all}

    api_specs: List[ModelSpec] = []
    local_tasks: List[LocalTask] = []
    unavailable: List[str] = []
    routing: Dict[str, str] = {}
    for spec in selected_specs:
        local_task = local_task_by_alias.get(spec.alias)
        can_api = bool(api_available.get(spec.alias, False))
        if args.api_only:
            if can_api:
                api_specs.append(spec)
                routing[spec.alias] = "api"
            else:
                unavailable.append(spec.alias)
                routing[spec.alias] = "unavailable"
            continue
        if args.local_only:
            if local_task is not None:
                local_tasks.append(local_task)
                routing[spec.alias] = "local"
            else:
                unavailable.append(spec.alias)
                routing[spec.alias] = "unavailable"
            continue
        if can_api:
            api_specs.append(spec)
            routing[spec.alias] = "api"
        elif local_task is not None:
            local_tasks.append(local_task)
            routing[spec.alias] = "local"
        else:
            unavailable.append(spec.alias)
            routing[spec.alias] = "unavailable"

    plan_path = _task_root() / "routing_plan.json"
    _safe_json_dump(
        plan_path,
        {
            "input": input_jsonl,
            "output": output_jsonl,
            "num_samples": int(args.num_samples),
            "temperature": float(args.temperature),
            "top_p": float(args.top_p),
            "max_new_tokens": int(args.max_new_tokens),
            "routing": routing,
            "api_models": [s.alias for s in api_specs],
            "local_models": [t.spec.alias for t in local_tasks],
            "unavailable": unavailable,
            "generated_at": _now_ts(),
        },
    )

    print_plan(
        selected_specs=selected_specs,
        api_specs=api_specs,
        local_tasks=local_tasks,
        unavailable=unavailable,
        input_items=input_items,
        input_jsonl=input_jsonl,
        output_jsonl=output_jsonl,
        num_samples=int(args.num_samples),
        temperature=float(args.temperature),
        top_p=float(args.top_p),
        max_new_tokens=int(args.max_new_tokens),
    )

    if args.dry_run:
        return

    results: List[ModelRunResult] = []

    if api_specs:
        if not API_KEY:
            raise RuntimeError("Some models were routed to API, but LLM_API_KEY is missing.")
        print(f"[Run] starting API generation for {len(api_specs)} model(s)...", flush=True)
        api_results = asyncio.run(
            run_api_models(
                specs=api_specs,
                input_items=input_items,
                input_jsonl=input_jsonl,
                api_cfg=api_cfg,
                max_concurrency=int(args.max_api_concurrency),
                max_models_in_flight=int(args.max_api_models_in_flight),
                per_model_concurrency=int(args.per_model_api_concurrency),
                temperature=float(args.temperature),
                max_tokens=int(args.max_new_tokens),
                timeout=REQUEST_TIMEOUT,
                worker_log_every=API_WORKER_LOG_EVERY,
                force=bool(args.force),
                num_samples=int(args.num_samples),
            )
        )
        results.extend(api_results)

    if local_tasks:
        print(f"[Run] starting local generation for {len(local_tasks)} model(s)...", flush=True)
        local_results = run_local_scheduler(
            tasks=local_tasks,
            input_jsonl=input_jsonl,
            num_samples=int(args.num_samples),
            temperature=float(args.temperature),
            top_p=float(args.top_p),
            force=bool(args.force),
        )
        results.extend(local_results)

    wrote = merge_outputs(selected_specs, output_jsonl, OUTPUT_MODE)
    print(f"[MERGE] output={output_jsonl} wrote_lines={wrote}", flush=True)

    failed = [r.model for r in results if not r.ok]
    if unavailable:
        print(f"[WARN] unavailable models={unavailable}", flush=True)
    if failed:
        print(f"[WARN] failed models={failed}", flush=True)
    else:
        print("[DONE] finished all routed models.", flush=True)


if __name__ == "__main__":
    main()
