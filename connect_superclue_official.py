import json
import os
import time
from pathlib import Path

from datasets import load_dataset
from huggingface_hub import dataset_info


DATASET_ID = os.getenv("SUPERCLUE_DATASET_ID", "TigerResearch/tigerbot-superclue-c3-zh-5k")
SPLIT = os.getenv("SUPERCLUE_SPLIT", "train[:20]")
HF_ENDPOINT = os.getenv("HF_ENDPOINT", "https://hf-mirror.com")
LOCAL_FALLBACK = os.getenv("SUPERCLUE_LOCAL_JSON", "")


def probe_remote() -> dict:
    os.environ["HF_ENDPOINT"] = HF_ENDPOINT
    result = {
        "dataset_id": DATASET_ID,
        "split": SPLIT,
        "hf_endpoint": HF_ENDPOINT,
        "hf_token_set": bool(os.getenv("HF_TOKEN")),
        "remote_ok": False,
        "num_rows": 0,
        "sample_keys": [],
        "error": "",
    }

    try:
        info = dataset_info(DATASET_ID)
        result["dataset_sha"] = getattr(info, "sha", "")
    except Exception as e:  # noqa: BLE001
        result["dataset_sha"] = ""
        result["error"] = f"metadata_error: {e}"
        return result

    # Retry small split loading to avoid temporary network jitter.
    for i in range(3):
        try:
            ds = load_dataset(DATASET_ID, split=SPLIT)
            result["remote_ok"] = True
            result["num_rows"] = int(len(ds))
            result["sample_keys"] = list(ds[0].keys()) if len(ds) > 0 else []
            result["error"] = ""
            return result
        except Exception as e:  # noqa: BLE001
            result["error"] = f"attempt_{i + 1}_error: {e}"
            time.sleep(2)

    return result


def probe_local() -> dict:
    out = {"local_ok": False, "path": LOCAL_FALLBACK, "num_rows": 0, "error": ""}
    if not LOCAL_FALLBACK:
        out["error"] = "SUPERCLUE_LOCAL_JSON not set"
        return out

    p = Path(LOCAL_FALLBACK)
    if not p.exists():
        out["error"] = "file_not_found"
        return out

    try:
        rows = []
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        out["local_ok"] = True
        out["num_rows"] = len(rows)
    except Exception as e:  # noqa: BLE001
        out["error"] = str(e)
    return out


def main() -> None:
    result_dir = Path("results")
    result_dir.mkdir(parents=True, exist_ok=True)

    remote = probe_remote()
    local = probe_local()

    report = {
        "remote_probe": remote,
        "local_probe": local,
        "next_action": (
            "remote_ready"
            if remote["remote_ok"]
            else "set_hf_token_or_provide_local_json"
        ),
    }

    report_path = result_dir / "official_data_probe.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("[PROBE] report saved:", report_path.resolve())
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
