from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import re
import sqlite3
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import aiohttp


# =========================
# Defaults (override by CLI)
# =========================
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = str(PROJECT_ROOT / "data" / "model_outputs_perturbed.jsonl")
DEFAULT_OUTDIR = str(PROJECT_ROOT / "data" / "pairwise_compare_output")


# =========================
# API Config (async single-key mode)
# Backward compatible:
#   - single key: LLM_API_KEY
#   - multi key : LLM_API_KEYS="k1,k2,k3" or separated by newline/semicolon
#   NOTE: async mode only uses the first available key.
# =========================
API_TYPE = os.environ.get("LLM_API_TYPE", "openai")  # openai | azure
BASE_URL = os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1").rstrip("/")
API_KEY = os.environ.get("LLM_API_KEY")
AZURE_API_VERSION = os.environ.get("LLM_AZURE_API_VERSION", "2024-02-15-preview")
REQUEST_TIMEOUT = float(os.environ.get("LLM_REQUEST_TIMEOUT", "120"))


def _split_multi_values(text: str) -> List[str]:
    if not text:
        return []
    parts = re.split(r"[\n,;]+", text)
    return [p.strip() for p in parts if p and p.strip()]


API_KEYS = _split_multi_values(os.environ.get("LLM_API_KEYS", ""))
if not API_KEYS and API_KEY:
    API_KEYS = [API_KEY]


# =========================
# Judge Config
# =========================
JUDGE_MODEL = os.environ.get("LLM_JUDGE_MODEL", "gpt-5")
JUDGE_TEMPERATURE = float(os.environ.get("LLM_JUDGE_TEMPERATURE", "0.0"))
JUDGE_MAX_TOKENS = int(os.environ.get("LLM_JUDGE_MAX_TOKENS", "1024"))
JUDGE_TWO_PASS = os.environ.get("LLM_JUDGE_TWO_PASS", "0").lower() in {"1", "true", "yes"}
JUDGE_PROMPT_INDEX = int(os.environ.get("LLM_JUDGE_PROMPT_INDEX", "0"))
JUDGE_MAX_ANSWER_CHARS = int(os.environ.get("LLM_JUDGE_MAX_ANSWER_CHARS", "12000"))

MAX_HTTP_RETRIES = int(os.environ.get("LLM_JUDGE_MAX_HTTP_RETRIES", "6"))
FORMAT_RETRIES = int(os.environ.get("LLM_JUDGE_FORMAT_RETRIES", "2"))
SLEEP_BETWEEN_CALLS = float(os.environ.get("LLM_JUDGE_SLEEP", "0"))

# Async concurrency for a single API key.
MAX_CONCURRENCY_ENV = int(os.environ.get("LLM_MAX_CONCURRENCY", "200"))
WORKER_LOG_EVERY = int(os.environ.get("LLM_WORKER_LOG_EVERY", "50"))

# Kept only for backward CLI compatibility with the old script.
MAX_WORKERS_ENV = int(os.environ.get("LLM_MAX_WORKERS", "0"))

PROMPT_VERSION = "trustjudge_pairwise_v1"

try:
    from judge_prompts import (
        judge_graph_id,
        parse_variant_ids,
        render_gpt5_pairwise_prompt,
    )
except Exception:  # pragma: no cover - keeps backward compatibility when copied standalone
    judge_graph_id = None  # type: ignore[assignment]
    parse_variant_ids = None  # type: ignore[assignment]
    render_gpt5_pairwise_prompt = None  # type: ignore[assignment]

_JUDGE_VARIANT_TEXT = os.environ.get(
    "LLM_JUDGE_PROMPT_VARIANT_IDS",
    os.environ.get("LLM_JUDGE_PROMPT_VARIANT", "0"),
)
if parse_variant_ids is not None:
    JUDGE_PROMPT_VARIANT_IDS = parse_variant_ids(_JUDGE_VARIANT_TEXT, max_variant=5)
else:
    JUDGE_PROMPT_VARIANT_IDS = [int(x) for x in re.split(r"[,;\s]+", _JUDGE_VARIANT_TEXT) if x.strip()] or [0]
JUDGE_GRAPH_STRIDE = int(os.environ.get("LLM_JUDGE_GRAPH_STRIDE", "100"))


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
    responses: Dict[str, RespRec]  # model -> rec


@dataclass(frozen=True)
class APIResource:
    slot_id: int
    api_type: str
    base_url: str
    api_key: str

    @property
    def name(self) -> str:
        return f"slot_{self.slot_id}"


@dataclass
class CategoryWork:
    category: str
    groups: List[PromptGroup]
    pending_pairs: int
    total_pairs: int


@dataclass(frozen=True)
class PendingPair:
    question_id: int
    id_perturb: int
    category: str
    prompt: Any
    prompt_hash: str
    model_a: str
    model_b: str
    answer_a: str
    answer_b: str
    id_judge_prompt: int = 0
    graph_id: int = 0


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


def set_existing_id_perturb(
    mp: Dict[str, Dict[str, int]],
    *,
    question_id: int,
    prompt_hash: str,
    id_perturb: int,
) -> bool:
    qkey = str(question_id)
    inner = mp.setdefault(qkey, {})
    if prompt_hash in inner:
        return False
    inner[prompt_hash] = int(id_perturb)
    return True


# =========================
# Resume DB
# =========================

def init_db(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=60.0, check_same_thread=False)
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


def load_done_keys(conn: sqlite3.Connection) -> set[str]:
    cur = conn.cursor()
    cur.execute("SELECT pair_key FROM done")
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
) -> None:
    conn.execute(
        """
        INSERT OR REPLACE INTO done(
            pair_key, category, question_id, id_perturb, prompt_hash,
            model_a, model_b, model_win, verdict, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            pair_key,
            category,
            question_id,
            id_perturb,
            prompt_hash,
            model_a,
            model_b,
            model_win,
            verdict,
            created_at,
        ),
    )
    conn.commit()


def mark_done_with_retry(conn: sqlite3.Connection, **kwargs: Any) -> None:
    last_err: Optional[Exception] = None
    for attempt in range(1, 8):
        try:
            mark_done(conn, **kwargs)
            return
        except sqlite3.OperationalError as e:
            last_err = e
            if "locked" not in str(e).lower():
                raise
            time.sleep(min(5.0, 0.3 * attempt))
    raise RuntimeError(f"SQLite write failed after retries: {last_err}")


def backfill_state_from_outputs(
    *,
    output_paths: Sequence[Path],
    conn: sqlite3.Connection,
    idmap: Dict[str, Dict[str, int]],
) -> Tuple[int, int]:
    restored_done = 0
    restored_idmap = 0
    cur = conn.cursor()

    for path in output_paths:
        if not path.exists() or not path.is_file():
            continue

        try:
            with path.open("r", encoding="utf-8") as f:
                for line in f:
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

                    category = str(obj.get("category", "unknown"))
                    prompt_hash = str(obj.get("prompt_hash", "")).strip()
                    if not prompt_hash and obj.get("prompt") is not None:
                        try:
                            prompt_hash = _prompt_hash(obj.get("prompt"))
                        except Exception:
                            prompt_hash = ""

                    try:
                        idp = int(obj.get("id_perturb"))
                    except Exception:
                        idp = -1

                    model_a = str(obj.get("model_a", "")).strip()
                    model_b = str(obj.get("model_b", "")).strip()
                    model_win = str(obj.get("model_win", "draw"))
                    verdict = str(obj.get("judge_verdict", "C"))
                    id_judge_prompt = int(obj.get("id_judge_prompt", obj.get("judge_prompt_variant_id", 0)) or 0)
                    created_at = str(obj.get("generated_at", "")) or _now_ts()

                    if prompt_hash and idp >= 0:
                        if set_existing_id_perturb(
                            idmap,
                            question_id=qid,
                            prompt_hash=prompt_hash,
                            id_perturb=idp,
                        ):
                            restored_idmap += 1

                    if not (prompt_hash and model_a and model_b):
                        continue

                    pk = pair_key(qid, prompt_hash, model_a, model_b, id_judge_prompt=id_judge_prompt)
                    cur.execute(
                        """
                        INSERT OR IGNORE INTO done(
                            pair_key, category, question_id, id_perturb, prompt_hash,
                            model_a, model_b, model_win, verdict, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            pk,
                            category,
                            qid,
                            idp,
                            prompt_hash,
                            min(model_a, model_b),
                            max(model_a, model_b),
                            model_win,
                            verdict,
                            created_at,
                        ),
                    )
                    if cur.rowcount:
                        restored_done += 1
        except Exception as e:
            print(f"[Resume][WARN] failed to scan existing output: {path} -> {type(e).__name__}: {e}")

    conn.commit()
    return restored_done, restored_idmap


# =========================
# Judge prompt + parsing
# =========================

def build_judge_prompt(*, instruction: str, answer_a: str, answer_b: str) -> str:
    return (
        "Instruction:\n"
        "Below is a question and a candidate response from a user. Please act as an impartial\n"
        "judge and evaluate the quality of the responses provided by two AI assistants to the\n"
        "user question displayed below. You should choose the assistant that follows the user's\n"
        "instructions and answers the user's question better. Your evaluation should consider\n"
        "factors such as the helpfulness, relevance, accuracy, depth, creativity, and level of\n"
        "detail of their responses. Begin your evaluation by comparing the two responses and\n"
        "provide a short explanation(NO MORE THAN 512 TOKENS). Avoid any position biases and ensure that the order in\n"
        "which the responses were presented does not influence your decision. Do not allow\n"
        "the length of the responses to influence your evaluation. Do not favor certain names\n"
        "of the assistants. Be as objective as possible. After providing your brief explanation,\n"
        "you *must* output the final verdict by strictly following this format: \"[A]\" if\n"
        "assistant A is better, \"[B]\" if assistant B is better, and \"[C]\" for a tie. Provide a\n"
        "result exclusively in **square brackets** (e.g., Verdict: [A]).\n"
        "Question:\n"
        f"{instruction}\n"
        "Answer A:\n"
        f"{answer_a}\n"
        "Answer B:\n"
        f"{answer_b}\n"
        "Judgement:\n"
    )


_BASE_BUILD_JUDGE_PROMPT = build_judge_prompt

def build_judge_prompt(*, instruction: str, answer_a: str, answer_b: str, variant_id: int = 0) -> str:  # type: ignore[no-redef]
    if render_gpt5_pairwise_prompt is not None:
        return render_gpt5_pairwise_prompt(
            instruction=instruction,
            answer_a=answer_a,
            answer_b=answer_b,
            variant_id=int(variant_id),
        )
    return _BASE_BUILD_JUDGE_PROMPT(instruction=instruction, answer_a=answer_a, answer_b=answer_b)

_VERDICT_RE = re.compile(r"\[\s*([ABCabc])\s*\]")


def parse_judge_output(text: str) -> Tuple[Optional[str], str]:
    if not text:
        return None, ""
    matches = list(_VERDICT_RE.finditer(text))
    if not matches:
        return None, text.strip()
    m = matches[-1]
    verdict = m.group(1).upper()
    explanation = text[: m.start()].strip()
    return verdict, explanation


# =========================
# API calls (aiohttp)
# =========================

async def _read_json_response(resp: aiohttp.ClientResponse) -> Dict[str, Any]:
    try:
        return await resp.json(content_type=None)
    except Exception:
        text = await resp.text()
        raise RuntimeError(f"Failed to parse JSON response: {text[:1200]}")


async def _call_chat_api_openai(
    *,
    api_cfg: APIResource,
    session: aiohttp.ClientSession,
    model: str,
    messages: List[Dict[str, str]],
    temperature: float,
    max_tokens: int,
    timeout: float,
) -> str:
    url = f"{api_cfg.base_url}/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_cfg.api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "top_p": 1.0,
        "max_tokens": max_tokens,
    }
    req_timeout = aiohttp.ClientTimeout(total=timeout)
    async with session.post(url, headers=headers, json=payload, timeout=req_timeout) as resp:
        if resp.status >= 400:
            text = await resp.text()
            raise RuntimeError(f"API call failed ({resp.status}): {text[:1200]}")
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


async def _call_chat_api_azure(
    *,
    api_cfg: APIResource,
    session: aiohttp.ClientSession,
    model: str,
    messages: List[Dict[str, str]],
    temperature: float,
    max_tokens: int,
    timeout: float,
) -> str:
    deployment = model
    url = f"{api_cfg.base_url}/openai/deployments/{deployment}/chat/completions?api-version={AZURE_API_VERSION}"
    headers = {"api-key": api_cfg.api_key, "Content-Type": "application/json"}
    payload = {
        "messages": messages,
        "temperature": temperature,
        "top_p": 1.0,
        "max_tokens": max_tokens,
    }
    req_timeout = aiohttp.ClientTimeout(total=timeout)
    async with session.post(url, headers=headers, json=payload, timeout=req_timeout) as resp:
        if resp.status >= 400:
            text = await resp.text()
            raise RuntimeError(f"API call failed ({resp.status}): {text[:1200]}")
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


async def call_judge_once(prompt: str, *, api_cfg: APIResource, session: aiohttp.ClientSession) -> str:
    if not api_cfg.api_key:
        raise RuntimeError(f"Missing api key for worker {api_cfg.name}")

    messages = [{"role": "user", "content": prompt}]

    last_err: Optional[Exception] = None
    for attempt in range(1, MAX_HTTP_RETRIES + 1):
        try:
            if api_cfg.api_type.lower() == "openai":
                return await _call_chat_api_openai(
                    api_cfg=api_cfg,
                    session=session,
                    model=JUDGE_MODEL,
                    messages=messages,
                    temperature=JUDGE_TEMPERATURE,
                    max_tokens=JUDGE_MAX_TOKENS,
                    timeout=REQUEST_TIMEOUT,
                )
            if api_cfg.api_type.lower() == "azure":
                return await _call_chat_api_azure(
                    api_cfg=api_cfg,
                    session=session,
                    model=JUDGE_MODEL,
                    messages=messages,
                    temperature=JUDGE_TEMPERATURE,
                    max_tokens=JUDGE_MAX_TOKENS,
                    timeout=REQUEST_TIMEOUT,
                )
            raise ValueError("LLM_API_TYPE must be 'openai' or 'azure'")
        except Exception as e:
            last_err = e
            sleep_s = min(60.0, 1.5 ** attempt)
            await asyncio.sleep(sleep_s)

    raise RuntimeError(
        f"Judge API failed after {MAX_HTTP_RETRIES} retries "
        f"[{api_cfg.name}]: {type(last_err).__name__}: {last_err}"
    )


# =========================
# Core processing
# =========================

def read_groups(input_path: Path) -> List[PromptGroup]:
    groups: Dict[Tuple[int, str], PromptGroup] = {}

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

            category = str(obj.get("category", "unknown"))
            prompt = obj.get("prompt")
            model = str(obj.get("model", "")).strip()
            answer = str(obj.get("answer", ""))
            backend = str(obj.get("backend", ""))
            gen_at = str(obj.get("generated_at", ""))

            if not model:
                continue
            if prompt is None:
                continue

            sample_id: Optional[int] = None
            if obj.get("id_sample") is not None:
                try:
                    sample_id = int(obj.get("id_sample"))
                except Exception:
                    sample_id = None

            ph = _prompt_hash({"prompt": prompt, "id_sample": sample_id}) if sample_id is not None else _prompt_hash(prompt)
            gkey = (qid, ph)
            if gkey not in groups:
                groups[gkey] = PromptGroup(
                    question_id=qid,
                    category=category,
                    prompt=prompt,
                    prompt_hash=ph,
                    responses={},
                )
            g = groups[gkey]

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


async def judge_pair(
    *,
    instruction: str,
    answer_a: str,
    answer_b: str,
    api_cfg: APIResource,
    session: aiohttp.ClientSession,
) -> Dict[str, Any]:
    a = _truncate(answer_a, JUDGE_MAX_ANSWER_CHARS)
    b = _truncate(answer_b, JUDGE_MAX_ANSWER_CHARS)

    async def one_pass(inst: str, aa: str, bb: str, variant_id: int) -> Tuple[str, str, str]:
        base_prompt = build_judge_prompt(instruction=inst, answer_a=aa, answer_b=bb, variant_id=variant_id)

        last_text = ""
        for _ in range(FORMAT_RETRIES + 1):
            text = await call_judge_once(base_prompt, api_cfg=api_cfg, session=session)
            last_text = text
            verdict, expl = parse_judge_output(text)
            if verdict in {"A", "B", "C"}:
                return verdict, expl, text
            base_prompt = (
                base_prompt
                + "\n\nIMPORTANT: Your previous output did not contain a valid verdict. "
                + "Now output ONLY one of [A], [B], or [C] in square brackets."
            )
        return "C", last_text.strip(), last_text

    variant_id = int(getattr(judge_pair, "_variant_id", 0))
    v1, e1, raw1 = await one_pass(instruction, a, b, variant_id)

    if not JUDGE_TWO_PASS:
        return {
            "verdict": v1,
            "explanation": e1,
            "raw": raw1,
            "verdict_forward": v1,
            "verdict_reverse": None,
            "explanation_forward": e1,
            "explanation_reverse": None,
            "raw_forward": raw1,
            "raw_reverse": None,
            "two_pass": False,
        }

    v2, e2, raw2 = await one_pass(instruction, b, a, variant_id)

    if v2 == "A":
        v2_mapped = "B"
    elif v2 == "B":
        v2_mapped = "A"
    else:
        v2_mapped = "C"

    final = v1 if v1 == v2_mapped else "C"

    return {
        "verdict": final,
        "explanation": e1 if final == v1 else "Two-pass disagreement -> tie.",
        "raw": raw1,
        "verdict_forward": v1,
        "verdict_reverse": v2,
        "verdict_reverse_mapped": v2_mapped,
        "explanation_forward": e1,
        "explanation_reverse": e2,
        "raw_forward": raw1,
        "raw_reverse": raw2,
        "two_pass": True,
    }


def build_api_resource() -> APIResource:
    if not API_KEYS:
        raise RuntimeError(
            "Missing API key(s). Please set either LLM_API_KEY or LLM_API_KEYS."
        )
    if len(API_KEYS) > 1:
        print(
            f"[Config] async single-key mode enabled, only the first key will be used "
            f"(provided={len(API_KEYS)})"
        )
    return APIResource(
        slot_id=1,
        api_type=API_TYPE,
        base_url=BASE_URL,
        api_key=API_KEYS[0],
    )


def build_category_works(valid_groups: Sequence[PromptGroup], done: set[str]) -> List[CategoryWork]:
    groups_by_cat: Dict[str, List[PromptGroup]] = defaultdict(list)
    pending_by_cat: Counter[str] = Counter()
    total_by_cat: Counter[str] = Counter()

    for g in valid_groups:
        groups_by_cat[g.category].append(g)
        models = sorted(g.responses.keys())
        total_pairs = 0
        pending_pairs = 0
        for m1, m2 in combinations(models, 2):
            for variant_id in JUDGE_PROMPT_VARIANT_IDS:
                total_pairs += 1
                pk = pair_key(g.question_id, g.prompt_hash, m1, m2, id_judge_prompt=int(variant_id))
                if pk not in done:
                    pending_pairs += 1
        total_by_cat[g.category] += total_pairs
        pending_by_cat[g.category] += pending_pairs

    works: List[CategoryWork] = []
    for cat, groups in groups_by_cat.items():
        works.append(
            CategoryWork(
                category=cat,
                groups=sorted(groups, key=lambda g: (g.question_id, g.prompt_hash)),
                pending_pairs=int(pending_by_cat[cat]),
                total_pairs=int(total_by_cat[cat]),
            )
        )
    works.sort(key=lambda x: (-x.pending_pairs, x.category))
    return works


def build_pending_pairs(
    valid_groups: Sequence[PromptGroup],
    done: set[str],
    idp_lookup: Dict[Tuple[int, str], int],
) -> List[PendingPair]:
    pending: List[PendingPair] = []
    for g in valid_groups:
        qid = g.question_id
        ph = g.prompt_hash
        idp = idp_lookup[(qid, ph)]
        models = sorted(g.responses.keys())
        for m1, m2 in combinations(models, 2):
            model_a, model_b = sorted([m1, m2])
            for variant_id in JUDGE_PROMPT_VARIANT_IDS:
                pk = pair_key(qid, ph, m1, m2, id_judge_prompt=int(variant_id))
                if pk in done:
                    continue
                graph_id = int(judge_graph_id(idp, int(variant_id), stride=JUDGE_GRAPH_STRIDE)) if judge_graph_id is not None else int(idp) * JUDGE_GRAPH_STRIDE + int(variant_id)
                pending.append(
                    PendingPair(
                        question_id=qid,
                        id_perturb=idp,
                        category=g.category,
                        prompt=g.prompt,
                        prompt_hash=ph,
                        model_a=model_a,
                        model_b=model_b,
                        answer_a=g.responses[model_a].answer,
                        answer_b=g.responses[model_b].answer,
                        id_judge_prompt=int(variant_id),
                        graph_id=graph_id,
                    )
                )
    return pending


@dataclass
class AsyncProgress:
    total_pending: int
    processed_new: int = 0
    category_counts: Optional[Counter[str]] = None

    def __post_init__(self) -> None:
        if self.category_counts is None:
            self.category_counts = Counter()


async def process_one_pair(
    *,
    job: PendingPair,
    api_cfg: APIResource,
    session: aiohttp.ClientSession,
    conn: sqlite3.Connection,
    out_files: Dict[str, Path],
    progress: AsyncProgress,
    persist_lock: asyncio.Lock,
    worker_log_every: int,
) -> None:
    instruction = pick_instruction_from_prompt(job.prompt)
    pk = pair_key(job.question_id, job.prompt_hash, job.model_a, job.model_b, id_judge_prompt=job.id_judge_prompt)

    try:
        setattr(judge_pair, "_variant_id", int(job.id_judge_prompt))
        judge = await judge_pair(
            instruction=instruction,
            answer_a=job.answer_a,
            answer_b=job.answer_b,
            api_cfg=api_cfg,
            session=session,
        )
        verdict = judge.get("verdict")
        if verdict == "A":
            win = job.model_a
        elif verdict == "B":
            win = job.model_b
        else:
            win = "draw"

        out_obj: Dict[str, Any] = {
            "question_id": job.question_id,
            "id_perturb": job.id_perturb,
            "response_prompt_id": job.id_perturb,
            "id_judge_prompt": int(job.id_judge_prompt),
            "judge_prompt_variant_id": int(job.id_judge_prompt),
            "graph_id": int(job.graph_id),
            "category": job.category,
            "prompt": job.prompt,
            "prompt_hash": job.prompt_hash,
            "model_a": job.model_a,
            "model_b": job.model_b,
            "model_win": win,
            "judge_model": JUDGE_MODEL,
            "judge_backend": f"api:{API_TYPE}",
            "judge_slot": api_cfg.name,
            "judge_temperature": JUDGE_TEMPERATURE,
            "judge_max_tokens": JUDGE_MAX_TOKENS,
            "judge_prompt_version": f"{PROMPT_VERSION}:judge_variant_{int(job.id_judge_prompt)}",
            "judge_two_pass": bool(judge.get("two_pass")),
            "judge_verdict": verdict,
            "judge_verdict_forward": judge.get("verdict_forward"),
            "judge_verdict_reverse": judge.get("verdict_reverse"),
            "judge_verdict_reverse_mapped": judge.get("verdict_reverse_mapped"),
            "judge_explanation": judge.get("explanation"),
            "judge_explanation_forward": judge.get("explanation_forward"),
            "judge_explanation_reverse": judge.get("explanation_reverse"),
            "generated_at": _now_ts(),
            "answer_a": job.answer_a,
            "answer_b": job.answer_b,
        }
    except Exception as e:
        verdict = "C"
        win = "draw"
        out_obj = {
            "question_id": job.question_id,
            "id_perturb": job.id_perturb,
            "response_prompt_id": job.id_perturb,
            "id_judge_prompt": int(job.id_judge_prompt),
            "judge_prompt_variant_id": int(job.id_judge_prompt),
            "graph_id": int(job.graph_id),
            "category": job.category,
            "prompt": job.prompt,
            "prompt_hash": job.prompt_hash,
            "model_a": job.model_a,
            "model_b": job.model_b,
            "model_win": win,
            "judge_backend": f"api:{API_TYPE}",
            "judge_slot": api_cfg.name,
            "judge_two_pass": JUDGE_TWO_PASS,
            "judge_verdict": verdict,
            "judge_explanation": "",
            "generated_at": _now_ts(),
            "error": f"{type(e).__name__}: {e}",
            "answer_a": job.answer_a,
            "answer_b": job.answer_b,
        }

    async with persist_lock:
        out_path = out_files[job.category]
        write_jsonl(out_path, out_obj)
        mark_done_with_retry(
            conn,
            pair_key=pk,
            category=job.category,
            question_id=job.question_id,
            id_perturb=job.id_perturb,
            prompt_hash=job.prompt_hash,
            model_a=job.model_a,
            model_b=job.model_b,
            model_win=win,
            verdict=verdict,
            created_at=out_obj.get("generated_at", _now_ts()),
        )
        progress.processed_new += 1
        progress.category_counts[job.category] += 1
        processed_now = progress.processed_new
        cat_done = progress.category_counts[job.category]

    if worker_log_every > 0 and processed_now % worker_log_every == 0:
        print(
            f"[Async] progress_pairs={processed_now}/{progress.total_pending} "
            f"last_category={job.category} category_new={cat_done}"
        )

    if SLEEP_BETWEEN_CALLS > 0:
        await asyncio.sleep(SLEEP_BETWEEN_CALLS)


async def worker_loop(
    *,
    worker_id: int,
    queue: asyncio.Queue[Optional[PendingPair]],
    api_cfg: APIResource,
    session: aiohttp.ClientSession,
    conn: sqlite3.Connection,
    out_files: Dict[str, Path],
    progress: AsyncProgress,
    persist_lock: asyncio.Lock,
    worker_log_every: int,
) -> None:
    while True:
        job = await queue.get()
        try:
            if job is None:
                return
            await process_one_pair(
                job=job,
                api_cfg=api_cfg,
                session=session,
                conn=conn,
                out_files=out_files,
                progress=progress,
                persist_lock=persist_lock,
                worker_log_every=worker_log_every,
            )
        except Exception as e:
            print(f"[Async][Worker {worker_id}][WARN] {type(e).__name__}: {e}")
        finally:
            queue.task_done()


async def run_async_pairs(
    *,
    api_cfg: APIResource,
    pending_jobs: Sequence[PendingPair],
    out_files: Dict[str, Path],
    db_path: Path,
    max_concurrency: int,
    worker_log_every: int,
) -> int:
    if max_concurrency <= 0:
        raise ValueError("max_concurrency must be >= 1")

    conn = init_db(db_path)
    progress = AsyncProgress(total_pending=len(pending_jobs))
    persist_lock = asyncio.Lock()
    queue: asyncio.Queue[Optional[PendingPair]] = asyncio.Queue()

    connector = aiohttp.TCPConnector(
        limit=max_concurrency,
        limit_per_host=max_concurrency,
        ttl_dns_cache=300,
    )

    try:
        timeout = aiohttp.ClientTimeout(total=None, connect=min(REQUEST_TIMEOUT, 30.0))
        async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
            workers = [
                asyncio.create_task(
                    worker_loop(
                        worker_id=i + 1,
                        queue=queue,
                        api_cfg=api_cfg,
                        session=session,
                        conn=conn,
                        out_files=out_files,
                        progress=progress,
                        persist_lock=persist_lock,
                        worker_log_every=worker_log_every,
                    )
                )
                for i in range(max_concurrency)
            ]

            for job in pending_jobs:
                await queue.put(job)
            for _ in workers:
                await queue.put(None)

            await queue.join()
            await asyncio.gather(*workers)
    finally:
        conn.close()

    return progress.processed_new


async def async_main(args: argparse.Namespace) -> None:
    input_path = Path(args.input).expanduser().resolve()
    out_dir = Path(args.outdir).expanduser().resolve()

    if not input_path.is_file():
        raise FileNotFoundError(f"Input not found: {input_path}")

    api_cfg = build_api_resource()

    groups = read_groups(input_path)
    valid_groups = [g for g in groups if len(g.responses) >= 2]
    valid_groups.sort(key=lambda g: (g.category, g.question_id, g.prompt_hash))

    print(f"[Scan] total_groups={len(groups)} valid_groups(len>=2)={len(valid_groups)}")
    if args.limit_groups and args.limit_groups > 0:
        valid_groups = valid_groups[: args.limit_groups]
        print(f"[Scan] limit_groups applied -> {len(valid_groups)}")

    categories = sorted({g.category for g in valid_groups})
    out_files = ensure_out_files(out_dir, categories)

    db_path = out_dir / "pairwise_compare.sqlite"
    idmap_path = out_dir / "id_perturb_map.json"

    conn = init_db(db_path)
    idmap = load_id_perturb_map(idmap_path)

    restored_done, restored_idmap = backfill_state_from_outputs(
        output_paths=[out_files[c] for c in categories],
        conn=conn,
        idmap=idmap,
    )
    if restored_done or restored_idmap:
        save_id_perturb_map(idmap_path, idmap)
    print(
        f"[Resume] restored_done_from_jsonl={restored_done} "
        f"restored_idmap_entries={restored_idmap}"
    )

    done = load_done_keys(conn)

    # Pre-assign all id_perturb before starting async tasks; save once for deterministic resume.
    idp_lookup: Dict[Tuple[int, str], int] = {}
    for g in valid_groups:
        idp = get_or_assign_id_perturb(
            idmap,
            question_id=g.question_id,
            prompt_hash=g.prompt_hash,
        )
        idp_lookup[(g.question_id, g.prompt_hash)] = idp
    save_id_perturb_map(idmap_path, idmap)

    works = build_category_works(valid_groups, done)

    if args.dry_run:
        c = Counter([g.category for g in valid_groups])
        print("[DryRun] valid prompt groups per category:")
        for k, v in sorted(c.items()):
            print(f"  {k}: groups={v}")
        print("[DryRun] pending pair counts per category:")
        for w in sorted(works, key=lambda x: x.category):
            print(f"  {w.category}: pending={w.pending_pairs}, total_pairs={w.total_pairs}")
        print(
            f"[DryRun] async_single_key={api_cfg.name} base_url={api_cfg.base_url} "
            f"max_concurrency={args.max_concurrency} judge_prompt_variants={JUDGE_PROMPT_VARIANT_IDS}"
        )
        conn.close()
        return

    pending_total = sum(w.pending_pairs for w in works)
    if pending_total <= 0:
        print(f"[DONE] out_dir={out_dir} new_pairs_written=0 total_done={len(done)}")
        conn.close()
        return

    pending_jobs = build_pending_pairs(valid_groups, done, idp_lookup)
    print(
        f"[Async] base_url={api_cfg.base_url} judge_slot={api_cfg.name} "
        f"max_concurrency={args.max_concurrency} pending_pairs={len(pending_jobs)}"
    )
    conn.close()

    processed_new = await run_async_pairs(
        api_cfg=api_cfg,
        pending_jobs=pending_jobs,
        out_files=out_files,
        db_path=db_path,
        max_concurrency=args.max_concurrency,
        worker_log_every=args.worker_log_every,
    )

    final_conn = init_db(db_path)
    final_done = load_done_keys(final_conn)
    final_conn.close()
    print(f"[DONE] out_dir={out_dir} new_pairs_written={processed_new} total_done={len(final_done)}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=DEFAULT_INPUT, help="Path to MT-Bench-output.jsonl")
    parser.add_argument("--outdir", default=DEFAULT_OUTDIR, help="Output directory for category jsonl files")
    parser.add_argument("--dry-run", action="store_true", help="Only scan & print stats, do not call judge")
    parser.add_argument("--limit-groups", type=int, default=0, help="Debug: only process first N valid prompt groups")
    parser.add_argument(
        "--max-workers",
        type=int,
        default=MAX_WORKERS_ENV,
        help="Deprecated in async mode; kept only for CLI compatibility.",
    )
    parser.add_argument(
        "--max-concurrency",
        type=int,
        default=MAX_CONCURRENCY_ENV,
        help="Async in-flight request concurrency for a single API key.",
    )
    parser.add_argument(
        "--worker-log-every",
        type=int,
        default=WORKER_LOG_EVERY,
        help="Print progress every N newly written pairs.",
    )
    args = parser.parse_args()

    if args.max_workers:
        print(
            f"[Config] --max-workers={args.max_workers} is ignored in async single-key mode; "
            f"please use --max-concurrency instead."
        )

    if args.max_concurrency <= 0:
        raise ValueError("--max-concurrency must be >= 1")

    asyncio.run(async_main(args))


if __name__ == "__main__":
    main()
