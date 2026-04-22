# SuperCLUE Pipeline (Local)

## Purpose
This pipeline verifies benchmark flow end-to-end on local machine.

- `smoke_mcq` mode: fully local mock data for environment smoke test
- `official` mode: real SuperCLUE-related dataset subset via Hugging Face mirror
- `official_api` mode: real subset + DashScope API inference
- `auto` mode (default): if `DASHSCOPE_API_KEY` exists then uses `official_api`, otherwise uses `official`

## Run (official subset)

```powershell
$env:HF_ENDPOINT="https://hf-mirror.com"
$env:BENCH_MODE="auto"
$env:SUPERCLUE_SPLIT="train[:20]"
python smoke_superclue_pipeline.py
```

## Run (official subset with DashScope API)

```powershell
$env:HF_ENDPOINT="https://hf-mirror.com"
$env:BENCH_MODE="official_api"
$env:SUPERCLUE_SPLIT="train[:20]"
$env:DASHSCOPE_API_KEY="<your_new_key>"
$env:DASHSCOPE_MODEL="qwen-plus"
python smoke_superclue_pipeline.py
```

## One-command run (recommended)

Default behavior of `run_eval.ps1` now is:
- Provider: DashScope (Qwen)
- Model: `qwen-plus-2025-07-28`
- Split: `train[:1]` (single test case)

```powershell
Set-Location (Join-Path $HOME 'Desktop\superclue_repro')
.\run_eval.ps1
```

Custom split/model example:

```powershell
.\run_eval.ps1 -Split "train[:5]" -Provider "dashscope" -Model "qwen-plus"
```

Qwen with explicit key (single test case):

```powershell
.\run_eval.ps1 -Provider "dashscope" -ApiKey "<your_dashscope_key>" -Model "qwen-plus" -Split "train[:1]"

Recommended current model version example:

```powershell
.\run_eval.ps1 -Provider "dashscope" -ApiKey "<your_dashscope_key>" -Model "qwen-plus-2025-07-28" -Split "train[:1]"
```
```

If key already exists in env (recommended for Kimi):

```powershell
$env:KIMI_API_KEY="<your_key>"
.\run_eval.ps1 -Provider "kimi" -Split "train[:20]"
```

Or pass key once via parameter:

```powershell
.\run_eval.ps1 -Provider "kimi" -ApiKey "<your_key>" -Model "moonshot-v1-8k" -Split "train[:5]"
```

Optional API configs:
- `API_TIMEOUT_SEC` (default `60`)
- `API_MAX_RETRIES` (default `8`)
- `API_TEMPERATURE` (default `0`)
- `API_MAX_TOKENS` (default `512`)
- `API_BETWEEN_CALLS_SEC` (default `1.2`, useful for Kimi 429 throttling)
- `API_429_BACKOFF_SEC` (default `6`, fallback delay when no Retry-After)
- `API_ALLOW_PARTIAL` (default `true`, continue and record API errors)

Recommended for frequent Kimi 429:

```powershell
.\run_eval.ps1 -Provider "kimi" -ApiKey "<your_key>" -Model "moonshot-v1-8k" -Split "train[:3]" -BetweenCallsSec 3 -MaxRetries 12 -Backoff429Sec 10
```

## Run (pure smoke)

```powershell
$env:BENCH_MODE="smoke_mcq"
python smoke_superclue_pipeline.py
```

## Outputs
- `results/smoke_predictions.csv`
- `results/smoke_summary.json`

## Metrics
- `exact_match`: normalized exact match after removing spaces/punctuation
- `contains_match`: whether reference answer appears in prediction
- `api_used`: whether this run actually called DashScope API

## Troubleshooting: 401 Unauthorized
- Regenerate API key in DashScope console and use the new one.
- In current PowerShell session set key again:

```powershell
$env:DASHSCOPE_API_KEY="<new_key>"
```

- Quick sanity test before benchmark:

```powershell
python -c "import os,requests;h={'Authorization':'Bearer '+os.getenv('DASHSCOPE_API_KEY',''),'Content-Type':'application/json'};j={'model':'qwen-plus','messages':[{'role':'user','content':'你好'}]};r=requests.post('https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions',headers=h,json=j,timeout=30);print(r.status_code);print(r.text[:300])"
```

- Only run benchmark after status code is `200`.

## Integrate teacher's agent
1. Keep data loading and metric/export unchanged.
2. Replace `trivial_qa_baseline()` with your agent inference function.
3. Keep `BENCH_MODE=official` for real subset evaluation.
