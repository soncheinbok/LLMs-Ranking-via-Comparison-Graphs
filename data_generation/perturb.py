import copy
import asyncio
import json
import os
import random
import re
import time
from typing import Any, Dict, Iterator, List, Optional, Sequence, Set, Tuple

import aiohttp
import requests

# =========================
# Global Config (edit here)
# =========================
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
API_TYPE = os.environ.get("LLM_API_TYPE", "openai")  # "openai" or "azure"

API_KEY = os.environ.get("LLM_API_KEY")
if not API_KEY:
    raise RuntimeError("Missing env var LLM_API_KEY. Please export it before running.")

BASE_URL = os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1")
BASE_URLS = [
    x.strip()
    for x in os.environ.get("LLM_BASE_URLS", BASE_URL).split(",")
    if x.strip()
]

# Only used when API_TYPE == "openai"
MODEL = os.environ.get("LLM_MODEL", "gpt-5")

# Only used when API_TYPE == "azure"
AZURE_DEPLOYMENT = os.environ.get("AZURE_DEPLOYMENT", "gpt-35-turbo")
AZURE_API_VERSION = os.environ.get("AZURE_API_VERSION", "2023-07-01-preview")

# File paths
INPUT_JSONL = os.environ.get("INPUT_JSONL", os.path.join(PROJECT_ROOT, "data", "input_benchmark.jsonl"))
OUTPUT_JSONL = os.environ.get("OUTPUT_JSONL", os.path.join(PROJECT_ROOT, "data", "benchmark_perturbed.jsonl"))

# New: raw candidates file (generated 10 + parsed + keep mask)
RAW_CANDIDATES_JSONL = os.environ.get(
    "RAW_CANDIDATES_JSONL",
    OUTPUT_JSONL.replace(".jsonl", "_raw10.jsonl"),
)

# Process the first N records (in file order)
NUM_FIRST_RECORDS = int(os.environ.get("NUM_FIRST_RECORDS", "200"))
TARGET_QIDS = {
    x.strip()
    for x in os.environ.get("TARGET_QIDS", "").split(",")
    if x.strip()
}

# One-shot generation count
NUM_TO_GENERATE = int(os.environ.get("NUM_TO_GENERATE", "10"))
# Keep at most this many semantic-equivalence-approved perturbations in the final benchmark file.
TARGET_KEEP_CANDIDATES = int(os.environ.get("TARGET_KEEP_CANDIDATES", "5"))

# Temperatures
# Use a nonzero generation temperature so candidates do not collapse to near-duplicates.
GEN_TEMPERATURE = float(os.environ.get("GEN_TEMPERATURE", "0.7"))
# Use deterministic checking for stable semantic-equivalence decisions.
CHECK_TEMPERATURE = 0.0

# Token limits
MAX_TOKENS_GEN = int(os.environ.get("MAX_TOKENS_GEN", "12000"))
MAX_TOKENS_CHECK = int(os.environ.get("MAX_TOKENS_CHECK", "600"))

HTTP_TIMEOUT_SEC = int(os.environ.get("HTTP_TIMEOUT_SEC", "120"))
API_CONCURRENCY = int(os.environ.get("API_CONCURRENCY", "16"))
USE_AIOHTTP = os.environ.get("USE_AIOHTTP", "1").lower() in {"1", "true", "yes"}
MAX_GENERATION_ROUNDS = int(os.environ.get("MAX_GENERATION_ROUNDS", "4"))

# Sleep controls
SLEEP_BETWEEN_CALLS_SEC = float(os.environ.get("SLEEP_BETWEEN_CALLS_SEC", "0.0"))

# Retry controls
RETRY_STATUS = {429, 500, 502, 503, 504}
MAX_RETRIES_PER_CALL = int(os.environ.get("MAX_RETRIES_PER_CALL", "8"))
BACKOFF_BASE_SEC = float(os.environ.get("BACKOFF_BASE_SEC", "1.0"))
BACKOFF_MAX_SEC = float(os.environ.get("BACKOFF_MAX_SEC", "30.0"))

# Output behavior
WRITE_ORIGINAL_TO_FINAL = os.environ.get("WRITE_ORIGINAL_TO_FINAL", "1") != "0"
DEDUP_CANDIDATES = True
SAVE_RAW_RESPONSE = os.environ.get("SAVE_RAW_RESPONSE", "1") != "0"


# =========================
# API Call
# =========================
def _chat_completion(prompt: str, max_tokens: int, temperature: float) -> str:
    if API_TYPE not in {"openai", "azure"}:
        raise ValueError(f"Unsupported API_TYPE={API_TYPE}. Use 'openai' or 'azure'.")

    if API_TYPE == "openai":
        url = f"{BASE_URL.rstrip('/')}/chat/completions"
        headers = {"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"}
        payload = {
            "model": MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
    else:
        url = (
            f"{BASE_URL.rstrip('/')}/openai/deployments/{AZURE_DEPLOYMENT}/chat/completions"
            f"?api-version={AZURE_API_VERSION}"
        )
        headers = {"api-key": API_KEY, "Content-Type": "application/json"}
        payload = {
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }

    last_err: Optional[str] = None

    for attempt in range(1, MAX_RETRIES_PER_CALL + 1):
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=HTTP_TIMEOUT_SEC)

            if resp.status_code == 200:
                data = resp.json()
                try:
                    content = data["choices"][0]["message"]["content"]
                    if not isinstance(content, str) or not content.strip():
                        raise RuntimeError("Empty response content")
                    return content
                except Exception as e:
                    raise RuntimeError(f"Unexpected response schema: {data}") from e

            if resp.status_code in RETRY_STATUS:
                last_err = f"HTTP {resp.status_code}: {resp.text[:200]}"
                wait = min(BACKOFF_MAX_SEC, BACKOFF_BASE_SEC * (2 ** (attempt - 1)))
                print(
                    f"[WARN] Transient error ({resp.status_code}) attempt {attempt}/{MAX_RETRIES_PER_CALL}. "
                    f"Retrying in {wait:.1f}s..."
                )
                time.sleep(wait)
                continue

            raise RuntimeError(f"HTTP {resp.status_code}: {resp.text}")

        except requests.RequestException as e:
            last_err = str(e)
            wait = min(BACKOFF_MAX_SEC, BACKOFF_BASE_SEC * (2 ** (attempt - 1)))
            print(
                f"[WARN] Network/RequestException attempt {attempt}/{MAX_RETRIES_PER_CALL}: {e}. "
                f"Retrying in {wait:.1f}s..."
            )
            time.sleep(wait)

    raise RuntimeError(f"API call failed after {MAX_RETRIES_PER_CALL} retries. Last error: {last_err}")


class AsyncChatClient:
    def __init__(self) -> None:
        if API_TYPE not in {"openai", "azure"}:
            raise ValueError(f"Unsupported API_TYPE={API_TYPE}. Use 'openai' or 'azure'.")
        if API_TYPE == "openai" and not BASE_URLS:
            raise RuntimeError("Missing LLM_BASE_URLS or LLM_BASE_URL.")
        self.sem = asyncio.Semaphore(max(1, int(API_CONCURRENCY)))
        self._next_url = 0

    def _pick_base_url(self) -> str:
        if not BASE_URLS:
            raise RuntimeError("No base URL configured.")
        url = BASE_URLS[self._next_url % len(BASE_URLS)].rstrip("/")
        self._next_url += 1
        return url

    async def chat(
        self,
        session: aiohttp.ClientSession,
        prompt: str,
        *,
        max_tokens: int,
        temperature: float,
    ) -> str:
        last_err: Optional[str] = None
        async with self.sem:
            for attempt in range(1, MAX_RETRIES_PER_CALL + 1):
                if API_TYPE == "openai":
                    url = f"{self._pick_base_url()}/chat/completions"
                    headers = {"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"}
                    payload = {
                        "model": MODEL,
                        "messages": [{"role": "user", "content": prompt}],
                        "temperature": temperature,
                        "max_tokens": max_tokens,
                    }
                else:
                    url = (
                        f"{BASE_URL.rstrip('/')}/openai/deployments/{AZURE_DEPLOYMENT}/chat/completions"
                        f"?api-version={AZURE_API_VERSION}"
                    )
                    headers = {"api-key": API_KEY, "Content-Type": "application/json"}
                    payload = {
                        "messages": [{"role": "user", "content": prompt}],
                        "temperature": temperature,
                        "max_tokens": max_tokens,
                    }

                try:
                    async with session.post(url, headers=headers, json=payload, timeout=HTTP_TIMEOUT_SEC) as resp:
                        text = await resp.text()
                        if resp.status == 200:
                            data = json.loads(text)
                            try:
                                content = data["choices"][0]["message"]["content"]
                                if not isinstance(content, str) or not content.strip():
                                    raise RuntimeError("Empty response content")
                                return content
                            except Exception as e:
                                raise RuntimeError(f"Unexpected response schema: {data}") from e
                        last_err = f"HTTP {resp.status}: {text[:500]}"
                        if resp.status not in RETRY_STATUS:
                            raise RuntimeError(last_err)
                except Exception as e:
                    last_err = str(e)

                wait = min(BACKOFF_MAX_SEC, BACKOFF_BASE_SEC * (2 ** (attempt - 1)))
                wait += random.random() * 0.25
                print(
                    f"[WARN] Async API error attempt {attempt}/{MAX_RETRIES_PER_CALL}: {last_err}. "
                    f"Retrying in {wait:.1f}s...",
                    flush=True,
                )
                await asyncio.sleep(wait)

        raise RuntimeError(f"API call failed after {MAX_RETRIES_PER_CALL} retries. Last error: {last_err}")


# =========================
# JSONL IO
# =========================
def _iter_jsonl_first_n(path: str, n: int) -> Iterator[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if idx >= n:
                break
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def _matches_target_qids(record: Dict[str, Any]) -> bool:
    if not TARGET_QIDS:
        return True
    return str(record.get("question_id")) in TARGET_QIDS


def _load_existing_qids(path: str) -> Set[Any]:
    """
    Resume helper:
    consider a qid 'done' if it already appears at least once in the final output.
    (since output lines per qid are variable now)
    """
    done: Set[Any] = set()
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return done

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                qid = obj.get("question_id")
                if qid is not None:
                    done.add(qid)
            except Exception:
                continue
    return done


def _extract_prompt0(record: Dict[str, Any]) -> str:
    prompt_field = record.get("prompt")
    if isinstance(prompt_field, list) and prompt_field and isinstance(prompt_field[0], str):
        return prompt_field[0]
    if isinstance(prompt_field, str):
        return prompt_field
    raise ValueError(f"Unexpected 'prompt' format: {type(prompt_field)} => {prompt_field}")


def _set_prompt0(
    record: Dict[str, Any],
    new_prompt0: str,
    *,
    perturbation_index: Optional[int] = None,
    is_original: bool = False,
) -> Dict[str, Any]:
    r = copy.deepcopy(record)
    if isinstance(r.get("prompt"), list) and r["prompt"]:
        r["prompt"][0] = new_prompt0
    elif isinstance(r.get("prompt"), str):
        r["prompt"] = new_prompt0
    else:
        raise ValueError("Cannot set prompt[0] due to unexpected format.")
    metadata = r.get("metadata")
    if not isinstance(metadata, dict):
        metadata = {}
    else:
        metadata = copy.deepcopy(metadata)
    metadata.setdefault("original_question_id", record.get("question_id"))
    metadata["is_original_prompt"] = bool(is_original)
    if perturbation_index is not None:
        metadata["perturbation_index"] = int(perturbation_index)
        metadata["perturbation_source"] = "gpt-5_semantic_equivalence_review"
    r["metadata"] = metadata
    return r


def _ensure_parent_dir(path: str) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)


# =========================
# Text parsing utilities
# =========================
def _normalize_text_for_dedup(s: str) -> str:
    s = s.strip().lower()
    s = re.sub(r"\s+", " ", s)
    return s


def _strip_code_fences(s: str) -> str:
    # Some models still wrap structured text in code fences.
    s = s.strip()
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z0-9_-]*\n", "", s)
        s = re.sub(r"\n```$", "", s.strip())
    return s.strip()


def _strings_from_json_obj(obj: Any) -> Optional[List[str]]:
    if isinstance(obj, list):
        if all(isinstance(x, str) for x in obj):
            cleaned = [x.strip() for x in obj if x and x.strip()]
            return cleaned
        out: List[str] = []
        for x in obj:
            if isinstance(x, str) and x.strip():
                out.append(x.strip())
            elif isinstance(x, dict):
                val = (
                    x.get("text")
                    or x.get("prompt")
                    or x.get("candidate")
                    or x.get("rewrite")
                    or x.get("paraphrase")
                    or x.get("perturbation")
                    or x.get("question")
                    or x.get("content")
                )
                if isinstance(val, str) and val.strip():
                    out.append(val.strip())
        return out or None

    if isinstance(obj, dict):
        for key in (
            "perturbations",
            "paraphrases",
            "candidates",
            "items",
            "rewrites",
            "questions",
            "prompts",
            "outputs",
            "results",
        ):
            arr = obj.get(key)
            parsed = _strings_from_json_obj(arr)
            if parsed:
                return parsed
    return None


def _try_parse_json_array_of_strings(raw: str) -> Optional[List[str]]:
    txt = _strip_code_fences(raw)

    # direct parse
    try:
        obj = json.loads(txt)
        parsed = _strings_from_json_obj(obj)
        if parsed:
            return parsed
    except Exception:
        pass

    # salvage: locate first [...] block
    start = txt.find("[")
    end = txt.rfind("]")
    if start != -1 and end != -1 and end > start:
        chunk = txt[start : end + 1]
        try:
            obj = json.loads(chunk)
            parsed = _strings_from_json_obj(obj)
            if parsed:
                return parsed
        except Exception:
            pass

    # salvage: locate first {...} block
    start = txt.find("{")
    end = txt.rfind("}")
    if start != -1 and end != -1 and end > start:
        chunk = txt[start : end + 1]
        try:
            obj = json.loads(chunk)
            parsed = _strings_from_json_obj(obj)
            if parsed:
                return parsed
        except Exception:
            pass

    return None


def _parse_numbered_or_bulleted_lines(raw: str) -> List[str]:
    txt = _strip_code_fences(raw)
    lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
    items: List[str] = []
    for ln in lines:
        ln = re.sub(r"^\s*(?:[-*]|(\d+[\.\)]))\s*", "", ln).strip()
        ln = ln.strip().strip('"').strip("“”").strip("'").strip()
        if ln:
            items.append(ln)
    return items


def _split_by_question_marks(raw: str) -> List[str]:
    """
    Heuristic fallback:
    split by ? or ？ but keep punctuation attached to each segment.
    """
    txt = _strip_code_fences(raw)
    txt = re.sub(r"\s+", " ", txt).strip()
    if not txt:
        return []
    parts = re.split(r"(?<=[\?\？])\s*", txt)
    out = []
    for p in parts:
        p = p.strip()
        if p:
            out.append(p)
    return out


def _split_by_semicolons(raw: str) -> List[str]:
    txt = _strip_code_fences(raw)
    txt = re.sub(r"\s+", " ", txt).strip()
    if not txt:
        return []
    parts = re.split(r"[;；]\s*", txt)
    out = []
    for p in parts:
        p = p.strip()
        if p:
            out.append(p)
    return out


def parse_candidates(raw: str, want: int) -> List[str]:
    """
    Parse model output into a list of candidate strings.
    Priority:
    1) JSON array of strings
    2) numbered/bulleted lines
    3) split by question marks
    4) split by semicolons
    """
    arr = _try_parse_json_array_of_strings(raw)
    if arr is not None and len(arr) > 0:
        return arr[:want]

    items = _parse_numbered_or_bulleted_lines(raw)
    if len(items) > 1:
        return items[:want]

    items = _split_by_question_marks(raw)
    if len(items) > 1:
        return items[:want]

    items = _split_by_semicolons(raw)
    if len(items) > 1:
        return items[:want]

    txt = _strip_code_fences(raw).strip()
    return [txt] if txt else []


# =========================
# One-shot generation (10)
# =========================
def _build_gen_prompt(original: str, k: int) -> str:
    # Avoid fenced blocks here so copied prompts remain plain text.
    return f"""You are a strict paraphrase generator.

Generate exactly {k} paraphrases that are semantically equivalent to the ORIGINAL text.

Rules:
- Preserve meaning exactly (same intent, constraints, numbers, entities, and requirements).
- Keep the SAME language as the ORIGINAL.
- Do NOT answer the question/instruction; only rewrite it.
- Each paraphrase should be meaning-preserving but phrased differently.
- Output MUST be a JSON array of exactly {k} strings. No extra text.

ORIGINAL:
<<ORIGINAL_START>>
{original}
<<ORIGINAL_END>>
"""


def generate_10_once(original: str) -> str:
    prompt = _build_gen_prompt(original, NUM_TO_GENERATE)
    return _chat_completion(prompt, max_tokens=MAX_TOKENS_GEN, temperature=GEN_TEMPERATURE)


# =========================
# Semantic equivalence check (batch)
# =========================
def _build_check_prompt(original: str, candidates: List[str]) -> str:
    items = "\n".join([f"{i+1}) {c}" for i, c in enumerate(candidates)])
    return f"""You are a strict semantic equivalence judge.

For each CANDIDATE, decide if it is semantically equivalent to the ORIGINAL.
Equivalent means: same intent + same constraints + no added/removed requirements + same meaning.

Return format:
- Output MUST be a JSON array of strings of length {len(candidates)}.
- Each element must be exactly "YES" or "NO".
- No extra text.

ORIGINAL:
<<ORIGINAL_START>>
{original}
<<ORIGINAL_END>>

CANDIDATES:
{items}
"""


def _coerce_yes_no_value(value: Any) -> Optional[bool]:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in {0, 1}:
        return bool(value)
    if not isinstance(value, str):
        return None
    txt = value.strip().upper()
    txt = txt.strip(" .,:;\"'[]{}()")
    if txt in {"YES", "Y", "TRUE", "PASS", "EQUIVALENT"}:
        return True
    if txt in {"NO", "N", "FALSE", "FAIL", "NOT EQUIVALENT", "NONEQUIVALENT", "NON-EQUIVALENT"}:
        return False
    if re.fullmatch(r"YES\b.*", txt):
        return True
    if re.fullmatch(r"NO\b.*", txt):
        return False
    return None


def _yes_no_from_json_obj(obj: Any) -> Optional[List[bool]]:
    if isinstance(obj, list):
        out: List[bool] = []
        for item in obj:
            val = _coerce_yes_no_value(item)
            if val is not None:
                out.append(val)
                continue
            if isinstance(item, dict):
                for key in (
                    "verdict",
                    "answer",
                    "result",
                    "decision",
                    "equivalent",
                    "is_equivalent",
                    "semantic_equivalence",
                    "pass",
                    "passes",
                    "ok",
                    "valid",
                ):
                    if key in item:
                        val = _coerce_yes_no_value(item.get(key))
                        if val is not None:
                            out.append(val)
                            break
                else:
                    return None
            else:
                return None
        return out

    if isinstance(obj, dict):
        for key in (
            "verdicts",
            "results",
            "answers",
            "decisions",
            "equivalence",
            "semantic_equivalence",
            "items",
            "checks",
        ):
            if key in obj:
                parsed = _yes_no_from_json_obj(obj.get(key))
                if parsed is not None:
                    return parsed
    return None


def _parse_yes_no_array(raw: str, n: int) -> Optional[List[bool]]:
    txt = _strip_code_fences(raw)

    for chunk in (txt, txt[txt.find("[") : txt.rfind("]") + 1], txt[txt.find("{") : txt.rfind("}") + 1]):
        if not chunk:
            continue
        try:
            obj = json.loads(chunk)
        except Exception:
            continue
        parsed = _yes_no_from_json_obj(obj)
        if parsed is not None and len(parsed) == n:
            return parsed

    arr = _try_parse_json_array_of_strings(raw)
    if arr is not None and len(arr) == n:
        parsed = [_coerce_yes_no_value(x) for x in arr]
        if all(x is not None for x in parsed):
            return [bool(x) for x in parsed]

    txt_upper = txt.upper()
    toks = re.findall(r"\bYES\b|\bNO\b|\bTRUE\b|\bFALSE\b", txt_upper)
    if len(toks) < n:
        return None
    return [t in {"YES", "TRUE"} for t in toks[:n]]


def semantic_equiv_check_batch(original: str, candidates: List[str]) -> List[bool]:
    if not candidates:
        return []

    prompt = _build_check_prompt(original, candidates)
    raw = _chat_completion(prompt, max_tokens=MAX_TOKENS_CHECK, temperature=CHECK_TEMPERATURE)
    parsed = _parse_yes_no_array(raw, n=len(candidates))
    if parsed is None:
        # conservative fallback: treat all as NOT equivalent
        return [False] * len(candidates)
    return parsed


# =========================
# Pipeline per record
# =========================
def one_shot_pipeline(original: str) -> Dict[str, Any]:
    """
    Returns:
      {
        "raw_response": str,
        "parsed_candidates": List[str],
        "kept_candidates": List[str],   # semantically equivalent (after filtering)
        "keep_mask": List[bool],
      }
    """
    if SLEEP_BETWEEN_CALLS_SEC > 0:
        time.sleep(SLEEP_BETWEEN_CALLS_SEC)

    raw = generate_10_once(original)
    parsed = parse_candidates(raw, want=NUM_TO_GENERATE)

    # basic cleanup: drop empties
    parsed = [p.strip() for p in parsed if p and p.strip()]

    # optional dedup (including removing original)
    if DEDUP_CANDIDATES:
        seen = set([_normalize_text_for_dedup(original)])
        uniq: List[str] = []
        for p in parsed:
            key = _normalize_text_for_dedup(p)
            if key in seen:
                continue
            seen.add(key)
            uniq.append(p)
        parsed = uniq

    if SLEEP_BETWEEN_CALLS_SEC > 0:
        time.sleep(SLEEP_BETWEEN_CALLS_SEC)

    mask = semantic_equiv_check_batch(original, parsed)
    kept = [c for c, ok in zip(parsed, mask) if ok]
    selected = kept[: max(0, int(TARGET_KEEP_CANDIDATES))]

    return {
        "raw_response": raw,
        "parsed_candidates": parsed,
        "keep_mask": mask,
        "kept_candidates": kept,
        "selected_candidates": selected,
        "target_keep_candidates": int(TARGET_KEEP_CANDIDATES),
    }


async def async_generate_10_once(client: AsyncChatClient, session: aiohttp.ClientSession, original: str) -> str:
    prompt = _build_gen_prompt(original, NUM_TO_GENERATE)
    return await client.chat(session, prompt, max_tokens=MAX_TOKENS_GEN, temperature=GEN_TEMPERATURE)


async def async_semantic_equiv_check_batch(
    client: AsyncChatClient,
    session: aiohttp.ClientSession,
    original: str,
    candidates: List[str],
) -> Tuple[List[bool], str]:
    if not candidates:
        return [], ""
    prompt = _build_check_prompt(original, candidates)
    raw = await client.chat(session, prompt, max_tokens=MAX_TOKENS_CHECK, temperature=CHECK_TEMPERATURE)
    parsed = _parse_yes_no_array(raw, n=len(candidates))
    if parsed is None:
        return [False] * len(candidates), raw
    return parsed, raw


def _dedup_candidates(original: str, parsed: Sequence[str], accepted: Sequence[str]) -> List[str]:
    seen = {_normalize_text_for_dedup(original)}
    seen.update(_normalize_text_for_dedup(x) for x in accepted)
    uniq: List[str] = []
    for p in parsed:
        p = p.strip()
        if not p:
            continue
        key = _normalize_text_for_dedup(p)
        if key in seen:
            continue
        seen.add(key)
        uniq.append(p)
    return uniq


async def async_pipeline(
    client: AsyncChatClient,
    session: aiohttp.ClientSession,
    original: str,
) -> Dict[str, Any]:
    accepted: List[str] = []
    parsed_all: List[str] = []
    kept_all: List[str] = []
    round_logs: List[Dict[str, Any]] = []
    raw_responses: List[str] = []

    for round_idx in range(1, max(1, int(MAX_GENERATION_ROUNDS)) + 1):
        raw = await async_generate_10_once(client, session, original)
        raw_responses.append(raw)
        parsed = parse_candidates(raw, want=NUM_TO_GENERATE)
        parsed = [p.strip() for p in parsed if p and p.strip()]
        if DEDUP_CANDIDATES:
            parsed = _dedup_candidates(original, parsed, accepted)
        mask, raw_review = await async_semantic_equiv_check_batch(client, session, original, parsed)
        kept = [c for c, ok in zip(parsed, mask) if ok]
        for cand in kept:
            if len(accepted) < int(TARGET_KEEP_CANDIDATES):
                accepted.append(cand)
        parsed_all.extend(parsed)
        kept_all.extend(kept)
        round_logs.append(
            {
                "round": round_idx,
                "parsed_candidates": parsed,
                "keep_mask": mask,
                "kept_candidates": kept,
                "raw_review": raw_review,
                "accepted_count_after_round": len(accepted),
            }
        )
        if len(accepted) >= int(TARGET_KEEP_CANDIDATES):
            break

    return {
        "raw_response": raw_responses[-1] if raw_responses else "",
        "raw_responses": raw_responses,
        "round_logs": round_logs,
        "parsed_candidates": parsed_all,
        "keep_mask": [c in kept_all for c in parsed_all],
        "kept_candidates": kept_all,
        "selected_candidates": accepted[: max(0, int(TARGET_KEEP_CANDIDATES))],
        "target_keep_candidates": int(TARGET_KEEP_CANDIDATES),
        "complete": len(accepted) >= int(TARGET_KEEP_CANDIDATES),
    }


# =========================
# Main
# =========================
async def _async_process_record(
    client: AsyncChatClient,
    session: aiohttp.ClientSession,
    rec_idx: int,
    total: int,
    record: Dict[str, Any],
) -> Dict[str, Any]:
    qid = record.get("question_id")
    prompt_text = _extract_prompt0(record)
    try:
        result = await async_pipeline(client, session, prompt_text)
    except Exception as e:
        print(f"[ERROR] question_id={qid} async pipeline failed: {e}")
        return {
            "question_id": qid,
            "original_prompt0": prompt_text,
            "error": str(e),
            "selected_candidates": [],
        }
    print(
        f"[{rec_idx}/{total}] question_id={qid} "
        f"parsed={len(result['parsed_candidates'])} kept={len(result['kept_candidates'])} "
        f"selected={len(result.get('selected_candidates', []))}",
        flush=True,
    )
    return {
        "question_id": qid,
        "original_prompt0": prompt_text,
        **result,
    }


async def async_main() -> None:
    _ensure_parent_dir(OUTPUT_JSONL)
    _ensure_parent_dir(RAW_CANDIDATES_JSONL)

    records = [r for r in _iter_jsonl_first_n(INPUT_JSONL, NUM_FIRST_RECORDS) if _matches_target_qids(r)]
    if TARGET_QIDS:
        print(f"[INFO] TARGET_QIDS active -> processing {len(records)} records: {sorted(TARGET_QIDS)}", flush=True)
    client = AsyncChatClient()
    timeout = aiohttp.ClientTimeout(total=None, sock_connect=HTTP_TIMEOUT_SEC, sock_read=HTTP_TIMEOUT_SEC)
    connector = aiohttp.TCPConnector(limit=max(1, int(API_CONCURRENCY) * 2))
    async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:
        tasks = [
            _async_process_record(client, session, idx, len(records), record)
            for idx, record in enumerate(records, start=1)
        ]
        results = await asyncio.gather(*tasks)

    incomplete = [
        r for r in results
        if len(r.get("selected_candidates", [])) < int(TARGET_KEEP_CANDIDATES)
    ]

    with open(RAW_CANDIDATES_JSONL, "w", encoding="utf-8") as fraw:
        for raw_obj in results:
            fraw.write(json.dumps(raw_obj, ensure_ascii=False) + "\n")

    if incomplete:
        ids = [r.get("question_id") for r in incomplete]
        raise RuntimeError(
            f"{len(incomplete)} records did not reach TARGET_KEEP_CANDIDATES={TARGET_KEEP_CANDIDATES}: {ids}. "
            f"Raw details written to {RAW_CANDIDATES_JSONL}"
        )

    out_new_lines = 0
    result_by_qid = {r.get("question_id"): r for r in results}
    with open(OUTPUT_JSONL, "w", encoding="utf-8") as fout:
        for record in records:
            qid = record.get("question_id")
            result = result_by_qid.get(qid)
            if result is None:
                continue
            prompt_text = _extract_prompt0(record)
            if WRITE_ORIGINAL_TO_FINAL:
                fout.write(json.dumps(_set_prompt0(record, prompt_text, is_original=True), ensure_ascii=False) + "\n")
                out_new_lines += 1
            for pidx, cand in enumerate(result.get("selected_candidates", []), start=1):
                fout.write(
                    json.dumps(_set_prompt0(record, cand, perturbation_index=pidx), ensure_ascii=False) + "\n"
                )
                out_new_lines += 1

    print("Done.")
    print(f"  Raw file:   {RAW_CANDIDATES_JSONL} ({len(results)} lines)")
    print(f"  Final file: {OUTPUT_JSONL} ({out_new_lines} lines)")


def main() -> None:
    if USE_AIOHTTP:
        asyncio.run(async_main())
        return

    _ensure_parent_dir(OUTPUT_JSONL)
    _ensure_parent_dir(RAW_CANDIDATES_JSONL)

    done_qids = _load_existing_qids(OUTPUT_JSONL)
    if done_qids:
        print(f"[INFO] Resume enabled. Found {len(done_qids)} qids already in final output -> will skip them.")

    out_new_lines = 0
    raw_new_lines = 0

    out_mode = "a" if os.path.exists(OUTPUT_JSONL) and os.path.getsize(OUTPUT_JSONL) > 0 else "w"
    raw_mode = "a" if os.path.exists(RAW_CANDIDATES_JSONL) and os.path.getsize(RAW_CANDIDATES_JSONL) > 0 else "w"

    with open(OUTPUT_JSONL, out_mode, encoding="utf-8") as fout, open(
        RAW_CANDIDATES_JSONL, raw_mode, encoding="utf-8"
    ) as fraw:
        records = [r for r in _iter_jsonl_first_n(INPUT_JSONL, NUM_FIRST_RECORDS) if _matches_target_qids(r)]
        if TARGET_QIDS:
            print(f"[INFO] TARGET_QIDS active -> processing {len(records)} records: {sorted(TARGET_QIDS)}", flush=True)

        for rec_idx, record in enumerate(records, start=1):
            qid = record.get("question_id")

            if qid in done_qids:
                print(f"[{rec_idx}/{NUM_FIRST_RECORDS}] question_id={qid} already in final output -> skip")
                continue

            prompt0 = _extract_prompt0(record)

            # one-shot gen + parse + check
            try:
                result = one_shot_pipeline(prompt0)
            except Exception as e:
                print(f"[ERROR] question_id={qid} pipeline failed: {e}")
                err_obj = {
                    "question_id": qid,
                    "original_prompt0": prompt0,
                    "error": str(e),
                }
                fraw.write(json.dumps(err_obj, ensure_ascii=False) + "\n")
                fraw.flush()
                raw_new_lines += 1
                continue

            # write raw (always)
            raw_obj = {
                "question_id": qid,
                "original_prompt0": prompt0,
                "parsed_candidates": result["parsed_candidates"],
                "keep_mask": result["keep_mask"],
                "kept_candidates": result["kept_candidates"],
                "selected_candidates": result.get("selected_candidates", result["kept_candidates"]),
                "target_keep_candidates": result.get("target_keep_candidates", TARGET_KEEP_CANDIDATES),
            }
            if SAVE_RAW_RESPONSE:
                raw_obj["raw_response"] = result["raw_response"]

            fraw.write(json.dumps(raw_obj, ensure_ascii=False) + "\n")
            fraw.flush()
            raw_new_lines += 1

            # write final output: original + selected semantic-equivalent candidates (default: 5)
            buf_lines: List[str] = []

            if WRITE_ORIGINAL_TO_FINAL:
                buf_lines.append(json.dumps(_set_prompt0(record, prompt0, is_original=True), ensure_ascii=False) + "\n")

            for pidx, cand in enumerate(result.get("selected_candidates", result["kept_candidates"]), start=1):
                buf_lines.append(
                    json.dumps(_set_prompt0(record, cand, perturbation_index=pidx), ensure_ascii=False) + "\n"
                )

            if buf_lines:
                fout.writelines(buf_lines)
                fout.flush()
                out_new_lines += len(buf_lines)
                done_qids.add(qid)

            print(
                f"[{rec_idx}/{len(records)}] question_id={qid} "
                f"parsed={len(result['parsed_candidates'])} kept={len(result['kept_candidates'])} "
                f"selected={len(result.get('selected_candidates', result['kept_candidates']))} "
                f"-> wrote_final={len(buf_lines)}",
                flush=True,
            )

    print("Done.")
    print(f"  Raw file:   {RAW_CANDIDATES_JSONL} (+{raw_new_lines} lines)")
    print(f"  Final file: {OUTPUT_JSONL} (+{out_new_lines} lines)")


if __name__ == "__main__":
    main()
