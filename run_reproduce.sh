#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

if [[ -f "$ROOT/API_KEYS.env" ]]; then
  # shellcheck disable=SC1091
  source "$ROOT/API_KEYS.env"
fi

MODE="${1:-all}"
PYTHON="${PYTHON:-python3}"
DATA_DIR="${DATA_DIR:-$ROOT/data}"
FIGURE_ROOT="${FIGURE_ROOT:-$ROOT/figures/statistical_analysis}"

INPUT_JSONL="${INPUT_JSONL:-$DATA_DIR/input_benchmark.jsonl}"
PERTURBED_JSONL="${PERTURBED_JSONL:-$DATA_DIR/benchmark_perturbed.jsonl}"
PERTURBED_RAW_JSONL="${PERTURBED_RAW_JSONL:-$DATA_DIR/benchmark_perturbed_raw10.jsonl}"
PERTURBED_OUTPUT_JSONL="${PERTURBED_OUTPUT_JSONL:-$DATA_DIR/model_outputs_perturbed.jsonl}"
NO_PERTURB_OUTPUT_JSONL="${NO_PERTURB_OUTPUT_JSONL:-$DATA_DIR/model_outputs_no_perturb.jsonl}"

GPT_PAIRWISE_DIR="${GPT_PAIRWISE_DIR:-$DATA_DIR/pairwise_compare_output}"
GPT_NO_PERTURB_PAIRWISE_DIR="${GPT_NO_PERTURB_PAIRWISE_DIR:-$DATA_DIR/pairwise_compare_output_no_perturb}"
PROMETHEUS_PAIRWISE_DIR="${PROMETHEUS_PAIRWISE_DIR:-$DATA_DIR/pairwise_compare_output_prometheus}"
PROMETHEUS_NO_PERTURB_PAIRWISE_DIR="${PROMETHEUS_NO_PERTURB_PAIRWISE_DIR:-$DATA_DIR/pairwise_compare_output_no_perturb_prometheus}"

TARGET_MODELS="${TARGET_MODELS:-Phi-3-medium-4k-instruct,Qwen1.5-14B-Chat,granite-3.0-8b-instruct,granite-3.1-2b-instruct,Starling-LM-7B-beta,granite-3.0-2b-instruct,Mistral-7B-Instruct-v0.2,Qwen1.5-7B-Chat,gemma-7b-it,zephyr-7b-beta,phi-3-mini-4k-instruct,gemma-1.1-2b-it,Mistral-7B-Instruct-v0.1,gemma-2-27b-it,Mistral-Small-24B-Instruct-2501,phi-4,olmo-2-0325-32b-instruct,gpt-4.1-nano-2025-04-14,gemma-2-2b-it,olmo-7b-instruct}"

SAMPLE_BACKEND="${SAMPLE_BACKEND:-api}" # api, local, or auto
PERTURBED_NUM_SAMPLES="${PERTURBED_NUM_SAMPLES:-1}"
PERTURBED_TEMPERATURE="${PERTURBED_TEMPERATURE:-0.0}"
NO_PERTURB_NUM_SAMPLES="${NO_PERTURB_NUM_SAMPLES:-25}"
NO_PERTURB_TEMPERATURE="${NO_PERTURB_TEMPERATURE:-1.0}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-2048}"
MAX_API_CONCURRENCY="${MAX_API_CONCURRENCY:-1000}"
MAX_API_MODELS_IN_FLIGHT="${MAX_API_MODELS_IN_FLIGHT:-32}"
PER_MODEL_API_CONCURRENCY="${PER_MODEL_API_CONCURRENCY:-32}"
JUDGE_MAX_CONCURRENCY="${JUDGE_MAX_CONCURRENCY:-200}"
PROMETHEUS_JUDGE_PROMPT_VARIANTS="${PROMETHEUS_JUDGE_PROMPT_VARIANTS:-0}"
PROMETHEUS_BACKEND="${PROMETHEUS_BACKEND:-transformers}"
GROUP_ID_MODE="${GROUP_ID_MODE:-legacy}"

RUN_PROMPT_PERTURB="${RUN_PROMPT_PERTURB:-1}"
RUN_TARGET_SAMPLING="${RUN_TARGET_SAMPLING:-1}"
RUN_GPT_JUDGE="${RUN_GPT_JUDGE:-1}"
RUN_PROMETHEUS_JUDGE="${RUN_PROMETHEUS_JUDGE:-1}"

if [[ -z "${LLM_API_KEY:-}" && -n "${LLM_API_KEYS:-}" ]]; then
  LLM_API_KEY="${LLM_API_KEYS%%,*}"
  export LLM_API_KEY
fi

sampler_mode_args=()
case "$SAMPLE_BACKEND" in
  api) sampler_mode_args=(--api-only) ;;
  local) sampler_mode_args=(--local-only) ;;
  auto) sampler_mode_args=() ;;
  *) echo "SAMPLE_BACKEND must be one of: api, local, auto" >&2; exit 2 ;;
esac

require_input() {
  if [[ ! -f "$INPUT_JSONL" ]]; then
    echo "Missing input benchmark: $INPUT_JSONL" >&2
    echo "Place a JSONL benchmark there, or set INPUT_JSONL=/path/to/file.jsonl." >&2
    exit 2
  fi
}

require_api_key() {
  if [[ -z "${LLM_API_KEY:-}" ]]; then
    echo "LLM_API_KEY is empty. Fill API_KEYS.env or export LLM_API_KEY." >&2
    exit 2
  fi
}

run_generation() {
  mkdir -p "$DATA_DIR" "$DATA_DIR/work"
  require_input

  if [[ "$RUN_PROMPT_PERTURB" == "1" ]]; then
    require_api_key
    INPUT_JSONL="$INPUT_JSONL" \
    OUTPUT_JSONL="$PERTURBED_JSONL" \
    RAW_CANDIDATES_JSONL="$PERTURBED_RAW_JSONL" \
    "$PYTHON" data_generation/perturb.py
  fi

  if [[ "$RUN_TARGET_SAMPLING" == "1" ]]; then
    RUN_TAG=perturbed_responses \
    SAMPLER_OUTPUT_MODE=w \
    "$PYTHON" data_generation/sample.py \
      --input "$PERTURBED_JSONL" \
      --output "$PERTURBED_OUTPUT_JSONL" \
      --models "$TARGET_MODELS" \
      --hf-models-dir "${HF_MODELS_DIR:-$ROOT/hf_models}" \
      --num-samples "$PERTURBED_NUM_SAMPLES" \
      --temperature "$PERTURBED_TEMPERATURE" \
      --max-new-tokens "$MAX_NEW_TOKENS" \
      --max-api-concurrency "$MAX_API_CONCURRENCY" \
      --max-api-models-in-flight "$MAX_API_MODELS_IN_FLIGHT" \
      --per-model-api-concurrency "$PER_MODEL_API_CONCURRENCY" \
      "${sampler_mode_args[@]}"

    RUN_TAG=no_perturb_responses \
    SAMPLER_OUTPUT_MODE=w \
    "$PYTHON" data_generation/sample.py \
      --input "$INPUT_JSONL" \
      --output "$NO_PERTURB_OUTPUT_JSONL" \
      --models "$TARGET_MODELS" \
      --hf-models-dir "${HF_MODELS_DIR:-$ROOT/hf_models}" \
      --num-samples "$NO_PERTURB_NUM_SAMPLES" \
      --temperature "$NO_PERTURB_TEMPERATURE" \
      --max-new-tokens "$MAX_NEW_TOKENS" \
      --max-api-concurrency "$MAX_API_CONCURRENCY" \
      --max-api-models-in-flight "$MAX_API_MODELS_IN_FLIGHT" \
      --per-model-api-concurrency "$PER_MODEL_API_CONCURRENCY" \
      "${sampler_mode_args[@]}"
  fi

  if [[ "$RUN_GPT_JUDGE" == "1" ]]; then
    require_api_key
    "$PYTHON" data_generation/judge_gpt.py \
      --input "$PERTURBED_OUTPUT_JSONL" \
      --outdir "$GPT_PAIRWISE_DIR" \
      --max-concurrency "$JUDGE_MAX_CONCURRENCY"

    "$PYTHON" data_generation/judge_gpt.py \
      --input "$NO_PERTURB_OUTPUT_JSONL" \
      --outdir "$GPT_NO_PERTURB_PAIRWISE_DIR" \
      --max-concurrency "$JUDGE_MAX_CONCURRENCY"
  fi

  if [[ "$RUN_PROMETHEUS_JUDGE" == "1" ]]; then
    if [[ -z "${PROMETHEUS_MODEL_PATH:-}" ]]; then
      echo "PROMETHEUS_MODEL_PATH is empty. Fill API_KEYS.env or set RUN_PROMETHEUS_JUDGE=0." >&2
      exit 2
    fi
    "$PYTHON" data_generation/judge_prometheus.py \
      --input "$PERTURBED_OUTPUT_JSONL" \
      --outdir "$PROMETHEUS_PAIRWISE_DIR" \
      --model-path "$PROMETHEUS_MODEL_PATH" \
      --backend "$PROMETHEUS_BACKEND" \
      --active20-only \
      --judge-prompt-variants "$PROMETHEUS_JUDGE_PROMPT_VARIANTS" \
      --no-write-analysis-ready-graph-files

    "$PYTHON" data_generation/judge_prometheus.py \
      --input "$NO_PERTURB_OUTPUT_JSONL" \
      --outdir "$PROMETHEUS_NO_PERTURB_PAIRWISE_DIR" \
      --model-path "$PROMETHEUS_MODEL_PATH" \
      --backend "$PROMETHEUS_BACKEND" \
      --active20-only \
      --judge-prompt-variants "$PROMETHEUS_JUDGE_PROMPT_VARIANTS" \
      --no-write-analysis-ready-graph-files
  fi
}

run_analysis() {
  mkdir -p "$FIGURE_ROOT"

  "$PYTHON" statistical_analysis/keepm.py \
    --gpt5-input-dir "$GPT_PAIRWISE_DIR" \
    --prometheus-input-dir "$PROMETHEUS_PAIRWISE_DIR" \
    --gpt5-no-perturb-input-dir "$GPT_NO_PERTURB_PAIRWISE_DIR" \
    --prometheus-no-perturb-input-dir "$PROMETHEUS_NO_PERTURB_PAIRWISE_DIR" \
    --output-root "$FIGURE_ROOT/keepm_line" \
    --golden-source-mode embedded \
    --group-id-mode "$GROUP_ID_MODE"

  "$PYTHON" statistical_analysis/keepm_dist.py \
    --gpt5-input-dir "$GPT_PAIRWISE_DIR" \
    --prometheus-input-dir "$PROMETHEUS_PAIRWISE_DIR" \
    --gpt5-no-perturb-input-dir "$GPT_NO_PERTURB_PAIRWISE_DIR" \
    --prometheus-no-perturb-input-dir "$PROMETHEUS_NO_PERTURB_PAIRWISE_DIR" \
    --output-root "$FIGURE_ROOT/keepm_line_4dist" \
    --golden-source-mode embedded \
    --group-id-mode "$GROUP_ID_MODE"

  "$PYTHON" statistical_analysis/mu.py \
    --gpt5-input-dir "$GPT_PAIRWISE_DIR" \
    --prometheus-input-dir "$PROMETHEUS_PAIRWISE_DIR" \
    --gpt5-no-perturb-input-dir "$GPT_NO_PERTURB_PAIRWISE_DIR" \
    --prometheus-no-perturb-input-dir "$PROMETHEUS_NO_PERTURB_PAIRWISE_DIR" \
    --output-root "$FIGURE_ROOT/mu_distance_table" \
    --golden-source-mode embedded \
    --group-id-mode "$GROUP_ID_MODE"

  "$PYTHON" statistical_analysis/baselines.py \
    --gpt5-input-dir "$GPT_PAIRWISE_DIR" \
    --prometheus-input-dir "$PROMETHEUS_PAIRWISE_DIR" \
    --gpt5-no-perturb-input-dir "$GPT_NO_PERTURB_PAIRWISE_DIR" \
    --prometheus-no-perturb-input-dir "$PROMETHEUS_NO_PERTURB_PAIRWISE_DIR" \
    --output-root "$FIGURE_ROOT/vs_baseline_bar" \
    --golden-source-mode embedded \
    --group-id-mode "$GROUP_ID_MODE"

  "$PYTHON" statistical_analysis/graph_stats.py \
    --gpt5-input-dir "$GPT_PAIRWISE_DIR" \
    --prometheus-input-dir "$PROMETHEUS_PAIRWISE_DIR" \
    --gpt5-no-perturb-input-dir "$GPT_NO_PERTURB_PAIRWISE_DIR" \
    --prometheus-no-perturb-input-dir "$PROMETHEUS_NO_PERTURB_PAIRWISE_DIR" \
    --output-root "$FIGURE_ROOT/basic_graph_stats" \
    --group-id-mode "$GROUP_ID_MODE"
}

case "$MODE" in
  generation) run_generation ;;
  analysis) run_analysis ;;
  all) run_generation; run_analysis ;;
  *) echo "Usage: bash run_reproduce.sh [generation|analysis|all]" >&2; exit 2 ;;
esac
