# Ranking Open Code

Minimal reproducibility package for prompt perturbation, pairwise ranking generation, and fixed-20 statistical analysis. No data or generated outputs are included.

## Layout

- `data_generation/`: scripts for benchmark conversion, prompt perturbation, target-model response sampling, and pairwise judging.
- `statistical_analysis/`: fixed-20 ranking and graph-statistics analysis scripts.
- `data/`: empty working directory for input data and generated outputs.
- `API_KEYS.env`: fill in API keys and optional local model paths.
- `run_reproduce.sh`: one-command entry point.

## Setup

```bash
pip install -r requirement.txt
```

Put your benchmark JSONL at:

```text
data/input_benchmark.jsonl
```

Each row should contain at least:

```json
{"question_id": 1, "category": "math", "prompt": ["..."]}
```

Optional fields such as `score_rubric`, `reference_answer`, or `golden_answer` are used when available.

## Configure

Edit `API_KEYS.env`:

```bash
LLM_API_KEY=...
LLM_BASE_URL=https://api.openai.com/v1
PROMETHEUS_MODEL_PATH=/path/to/M-Prometheus-14B
HF_MODELS_DIR=/path/to/local/hf/checkpoints
```

For API-only target response sampling:

```bash
SAMPLE_BACKEND=api bash run_reproduce.sh generation
```

For local GPU/Hugging Face response sampling:

```bash
SAMPLE_BACKEND=local bash run_reproduce.sh generation
```

Use `SAMPLE_BACKEND=auto` to route available API models to the API and the rest to local checkpoints.

## Reproduce

Run everything:

```bash
bash run_reproduce.sh all
```

Or run the two stages separately:

```bash
bash run_reproduce.sh generation
bash run_reproduce.sh analysis
```

Main outputs are written under:

```text
data/
figures/statistical_analysis/
```

To skip Prometheus judging, set `RUN_PROMETHEUS_JUDGE=0`; full statistical reproduction expects both GPT and Prometheus pairwise directories.
