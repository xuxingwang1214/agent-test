# Official SuperCLUE Data Access Guide

## 1) Run probe script

```powershell
python connect_superclue_official.py
```

Probe report output:
- `results/official_data_probe.json`

## 2) If remote download fails

Set mirror and token, then retry:

```powershell
$env:HF_ENDPOINT="https://hf-mirror.com"
$env:HF_TOKEN="<your_hf_token>"
python connect_superclue_official.py
```

## 3) If network is unstable

Use local JSONL fallback:

```powershell
$env:SUPERCLUE_LOCAL_JSON="C:\\path\\to\\superclue.jsonl"
python connect_superclue_official.py
```

## 4) Integrate into smoke pipeline

- Replace mock dataset builder in `smoke_superclue_pipeline.py`
- Keep metric and export steps unchanged
