import json
import os
import random
import re
import time
from typing import List
from pathlib import Path

import pandas as pd
import requests
from datasets import load_dataset
from sklearn.metrics import accuracy_score


def build_smoke_data() -> pd.DataFrame:
    # SuperCLUE-like multiple-choice QA smoke set.
    rows = [
        {
            "id": "q1",
            "question": "太阳从哪里升起？",
            "options": ["西方", "东方", "北方", "南方"],
            "label": "东方",
        },
        {
            "id": "q2",
            "question": "水在标准大气压下的沸点约是多少摄氏度？",
            "options": ["0", "50", "100", "200"],
            "label": "100",
        },
        {
            "id": "q3",
            "question": "下列哪位提出了相对论？",
            "options": ["牛顿", "爱因斯坦", "达尔文", "法拉第"],
            "label": "爱因斯坦",
        },
        {
            "id": "q4",
            "question": "DNA 的全称是？",
            "options": ["脱氧核糖核酸", "核糖核酸", "蛋白质", "脂肪酸"],
            "label": "脱氧核糖核酸",
        },
        {
            "id": "q5",
            "question": "光合作用主要发生在植物的哪个结构中？",
            "options": ["线粒体", "叶绿体", "细胞核", "液泡"],
            "label": "叶绿体",
        },
    ]
    return pd.DataFrame(rows)


def build_superclue_data() -> pd.DataFrame:
    dataset_id = os.getenv("SUPERCLUE_DATASET_ID", "TigerResearch/tigerbot-superclue-c3-zh-5k")
    split = os.getenv("SUPERCLUE_SPLIT", "train[:50]")
    hf_endpoint = os.getenv("HF_ENDPOINT", "https://hf-mirror.com")
    os.environ["HF_ENDPOINT"] = hf_endpoint

    ds = load_dataset(dataset_id, split=split)
    rows = []
    for i, item in enumerate(ds):
        question = (item.get("instruction", "") + "\n" + item.get("input", "")).strip()
        rows.append({
            "id": f"sc_{i}",
            "question": question,
            "label": item.get("output", "").strip(),
        })
    return pd.DataFrame(rows)


def keyword_baseline(question: str, options: list[str]) -> str:
    rules = {
        "太阳": "东方",
        "沸点": "100",
        "相对论": "爱因斯坦",
        "DNA": "脱氧核糖核酸",
        "光合作用": "叶绿体",
    }
    for key, val in rules.items():
        if key in question and val in options:
            return val
    return random.choice(options)


def trivial_qa_baseline(question: str) -> str:
    # This baseline is intentionally simple and only used for pipeline validation.
    if "是什么" in question or "什么是" in question:
        return "这是一个用于流程验证的基线回答。"
    return "无法确定，请提供更多上下文。"


def resolve_api_config() -> dict:
    provider = os.getenv("API_PROVIDER", "auto").lower()

    # Highest priority: explicit generic key/base/model.
    generic_key = os.getenv("BENCH_API_KEY", "")
    generic_base = os.getenv("OPENAI_BASE_URL", "")
    generic_model = os.getenv("BENCH_MODEL", "")

    if provider in {"kimi", "moonshot"}:
        return {
            "provider": "kimi",
            "api_key": generic_key or os.getenv("KIMI_API_KEY", "") or os.getenv("MOONSHOT_API_KEY", ""),
            "endpoint": os.getenv("KIMI_BASE_URL", "https://api.moonshot.cn/v1/chat/completions"),
            "model": generic_model or os.getenv("KIMI_MODEL", "moonshot-v1-8k"),
        }

    if provider == "dashscope":
        return {
            "provider": "dashscope",
            "api_key": generic_key or os.getenv("DASHSCOPE_API_KEY", ""),
            "endpoint": os.getenv(
                "DASHSCOPE_BASE_URL",
                "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions",
            ),
            "model": generic_model or os.getenv("DASHSCOPE_MODEL", "qwen-plus"),
        }

    if provider == "openai":
        return {
            "provider": "openai",
            "api_key": generic_key or os.getenv("OPENAI_API_KEY", ""),
            "endpoint": generic_base or "https://api.openai.com/v1/chat/completions",
            "model": generic_model or os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        }

    # Auto detect provider.
    if generic_key and generic_base:
        return {
            "provider": "generic",
            "api_key": generic_key,
            "endpoint": generic_base,
            "model": generic_model or "moonshot-v1-8k",
        }

    if os.getenv("KIMI_API_KEY") or os.getenv("MOONSHOT_API_KEY"):
        return {
            "provider": "kimi",
            "api_key": os.getenv("KIMI_API_KEY", "") or os.getenv("MOONSHOT_API_KEY", ""),
            "endpoint": os.getenv("KIMI_BASE_URL", "https://api.moonshot.cn/v1/chat/completions"),
            "model": os.getenv("KIMI_MODEL", "moonshot-v1-8k"),
        }

    if os.getenv("DASHSCOPE_API_KEY"):
        return {
            "provider": "dashscope",
            "api_key": os.getenv("DASHSCOPE_API_KEY", ""),
            "endpoint": os.getenv(
                "DASHSCOPE_BASE_URL",
                "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions",
            ),
            "model": os.getenv("DASHSCOPE_MODEL", "qwen-plus"),
        }

    if os.getenv("OPENAI_API_KEY"):
        return {
            "provider": "openai",
            "api_key": os.getenv("OPENAI_API_KEY", ""),
            "endpoint": generic_base or "https://api.openai.com/v1/chat/completions",
            "model": os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        }

    return {"provider": "none", "api_key": "", "endpoint": "", "model": ""}


def call_chat_api(question: str) -> str:
    cfg = resolve_api_config()
    if not cfg["api_key"]:
        raise RuntimeError("No API key found. Set KIMI_API_KEY/MOONSHOT_API_KEY or DASHSCOPE_API_KEY.")

    endpoint = cfg["endpoint"]
    model = cfg["model"]
    timeout_sec = float(os.getenv("API_TIMEOUT_SEC", "60"))
    max_retries = int(os.getenv("API_MAX_RETRIES", "8"))
    base_429_backoff = float(os.getenv("API_429_BACKOFF_SEC", "6"))

    payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": "你是科研问答助手，请尽量给出准确、简洁的回答。",
            },
            {"role": "user", "content": question},
        ],
        "temperature": float(os.getenv("API_TEMPERATURE", "0")),
        "max_tokens": int(os.getenv("API_MAX_TOKENS", "512")),
    }
    headers = {
        "Authorization": f"Bearer {cfg['api_key']}",
        "Content-Type": "application/json",
    }

    last_error = ""
    for i in range(max_retries):
        try:
            resp = requests.post(
                endpoint,
                headers=headers,
                json=payload,
                timeout=timeout_sec,
            )
            if resp.status_code == 401:
                raise RuntimeError(
                    f"{cfg['provider']} auth failed (401). Check API key and endpoint settings."
                )
            if resp.status_code == 429:
                retry_after = resp.headers.get("Retry-After") or ""
                raise RuntimeError(
                    f"{cfg['provider']} rate-limited (429), retry_after={retry_after}"
                )
            resp.raise_for_status()
            data = resp.json()
            return data["choices"][0]["message"]["content"].strip()
        except Exception as e:  # noqa: BLE001
            last_error = str(e)
            retry_after_match = re.search(r"retry_after=(\d+)", last_error)
            if retry_after_match:
                sleep_s = max(int(retry_after_match.group(1)), 1)
            else:
                if "rate-limited (429)" in last_error:
                    sleep_s = min(base_429_backoff * (i + 1), 30)
                else:
                    sleep_s = min(2 ** i, 20)
            time.sleep(sleep_s)

    return f"[API_ERROR] {last_error}"


def run_api_predictions(questions: List[str]) -> List[str]:
    delay_s = float(os.getenv("API_BETWEEN_CALLS_SEC", "1.2"))
    outputs: List[str] = []
    for idx, q in enumerate(questions):
        outputs.append(call_chat_api(q))
        if idx < len(questions) - 1 and delay_s > 0:
            time.sleep(delay_s)
    return outputs


def parse_judge_score(raw_text: str) -> tuple[int, str]:
    text = (raw_text or "").strip()
    if not text:
        return 0, "empty_judge_response"

    # Prefer parsing JSON object from the reply.
    match = re.search(r"\{.*\}", text, flags=re.S)
    candidate = match.group(0) if match else text
    try:
        obj = json.loads(candidate)
        score = int(obj.get("score", 0))
        reason = str(obj.get("reason", "")).strip()
        return (1 if score == 1 else 0), (reason or "parsed_json")
    except Exception:  # noqa: BLE001
        pass

    lowered = text.lower()
    if "score" in lowered and "1" in lowered:
        return 1, "parsed_text_score_1"
    return 0, "parsed_text_score_0"


def call_model_judge(question: str, reference: str, prediction: str) -> tuple[int, str]:
    cfg = resolve_api_config()
    if not cfg["api_key"]:
        raise RuntimeError("No API key found for model judging.")

    endpoint = cfg["endpoint"]
    model = os.getenv("JUDGE_MODEL", "") or cfg["model"]
    timeout_sec = float(os.getenv("API_TIMEOUT_SEC", "60"))
    max_retries = int(os.getenv("API_MAX_RETRIES", "8"))
    base_429_backoff = float(os.getenv("API_429_BACKOFF_SEC", "6"))

    judge_prompt = (
        "你是严格评测器。请判断预测答案是否与参考答案语义等价。"
        "允许同义改写、语序变化和简短解释，但不允许关键信息错误。"
        "只返回 JSON：{\"score\": 0或1, \"reason\": \"不超过20字\"}。"
    )
    user_content = (
        f"问题：{question}\n"
        f"参考答案：{reference}\n"
        f"预测答案：{prediction}\n"
        "请仅输出JSON。"
    )

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": judge_prompt},
            {"role": "user", "content": user_content},
        ],
        "temperature": 0,
        "max_tokens": int(os.getenv("JUDGE_MAX_TOKENS", "128")),
    }
    headers = {
        "Authorization": f"Bearer {cfg['api_key']}",
        "Content-Type": "application/json",
    }

    last_error = ""
    for i in range(max_retries):
        try:
            resp = requests.post(endpoint, headers=headers, json=payload, timeout=timeout_sec)
            if resp.status_code == 401:
                raise RuntimeError(f"{cfg['provider']} judge auth failed (401).")
            if resp.status_code == 429:
                retry_after = resp.headers.get("Retry-After") or ""
                raise RuntimeError(f"{cfg['provider']} judge rate-limited (429), retry_after={retry_after}")
            resp.raise_for_status()
            data = resp.json()
            content = data["choices"][0]["message"]["content"].strip()
            return parse_judge_score(content)
        except Exception as e:  # noqa: BLE001
            last_error = str(e)
            retry_after_match = re.search(r"retry_after=(\d+)", last_error)
            if retry_after_match:
                sleep_s = max(int(retry_after_match.group(1)), 1)
            else:
                if "rate-limited (429)" in last_error:
                    sleep_s = min(base_429_backoff * (i + 1), 30)
                else:
                    sleep_s = min(2 ** i, 20)
            time.sleep(sleep_s)

    return 0, f"judge_error:{last_error}"


def run_model_judging(questions: List[str], labels: List[str], predictions: List[str]) -> tuple[List[int], List[str]]:
    delay_s = float(os.getenv("JUDGE_BETWEEN_CALLS_SEC", os.getenv("API_BETWEEN_CALLS_SEC", "1.2")))
    scores: List[int] = []
    reasons: List[str] = []
    for idx, (q, l, p) in enumerate(zip(questions, labels, predictions)):
        score, reason = call_model_judge(q, l, p)
        scores.append(score)
        reasons.append(reason)
        if idx < len(questions) - 1 and delay_s > 0:
            time.sleep(delay_s)
    return scores, reasons


def normalize_text(text: str) -> str:
    text = (text or "").strip().lower()
    text = re.sub(r"\s+", "", text)
    text = re.sub(r"[，。！？、；：,.!?;:\"'`~()（）\[\]{}<>《》]", "", text)
    return text


def infer_mode() -> str:
    mode = os.getenv("BENCH_MODE", "auto").lower()
    if mode != "auto":
        return mode
    cfg = resolve_api_config()
    return "official_api" if cfg["api_key"] else "official"


def main() -> None:
    random.seed(42)
    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)

    mode = infer_mode()
    api_provider = "none"
    allow_partial = os.getenv("API_ALLOW_PARTIAL", "true").lower() == "true"
    api_used = False
    judge_method = os.getenv("JUDGE_METHOD", "model").lower()
    judge_model_enabled = judge_method in {"model", "model_judge", "llm"}

    if mode == "smoke_mcq":
        df = build_smoke_data()
        df["prediction"] = [
            keyword_baseline(q, opts) for q, opts in zip(df["question"], df["options"])
        ]
        df["correct"] = (df["prediction"] == df["label"]).astype(int)
        metric_name = "accuracy"
        metric_value = accuracy_score(df["label"], df["prediction"])
        benchmark_name = "SuperCLUE-smoke-local"
    elif mode == "official":
        df = build_superclue_data()
        df["prediction"] = [trivial_qa_baseline(q) for q in df["question"]]
        if judge_model_enabled and resolve_api_config().get("api_key"):
            judge_scores, judge_reasons = run_model_judging(
                df["question"].tolist(),
                df["label"].tolist(),
                df["prediction"].tolist(),
            )
            df["judge_reason"] = judge_reasons
            df["correct"] = pd.Series(judge_scores, dtype=int)
            df["contains_match"] = None
            metric_name = "model_judge_accuracy"
            metric_value = float(df["correct"].mean())
            contains_value = None
        else:
            df["norm_pred"] = df["prediction"].map(normalize_text)
            df["norm_label"] = df["label"].map(normalize_text)
            df["correct"] = (df["norm_pred"] == df["norm_label"]).astype(int)
            df["contains_match"] = [
                int(lp in pp if lp else False) for lp, pp in zip(df["norm_label"], df["norm_pred"])
            ]
            metric_name = "exact_match"
            metric_value = float(df["correct"].mean())
            contains_value = float(df["contains_match"].mean())
        benchmark_name = "SuperCLUE-subset-local"
    elif mode == "official_api":
        api_provider = resolve_api_config().get("provider", "unknown")
        df = build_superclue_data()
        df["prediction"] = run_api_predictions(df["question"].tolist())
        api_errors = [str(p) for p in df["prediction"] if str(p).startswith("[API_ERROR]")]
        if api_errors and not allow_partial:
            raise RuntimeError(
                "API call failed during official_api run. "
                f"provider={api_provider}. first_error={api_errors[0]}"
            )
        if judge_model_enabled and resolve_api_config().get("api_key"):
            judge_scores, judge_reasons = run_model_judging(
                df["question"].tolist(),
                df["label"].tolist(),
                df["prediction"].tolist(),
            )
            df["judge_reason"] = judge_reasons
            df["correct"] = pd.Series(judge_scores, dtype=int)
            df["contains_match"] = None
            metric_name = "model_judge_accuracy"
            metric_value = float(df["correct"].mean())
            contains_value = None
        else:
            df["norm_pred"] = df["prediction"].map(normalize_text)
            df["norm_label"] = df["label"].map(normalize_text)
            df["correct"] = (df["norm_pred"] == df["norm_label"]).astype(int)
            df["contains_match"] = [
                int(lp in pp if lp else False) for lp, pp in zip(df["norm_label"], df["norm_pred"])
            ]
            metric_name = "exact_match"
            metric_value = float(df["correct"].mean())
            contains_value = float(df["contains_match"].mean())
        benchmark_name = "SuperCLUE-subset-api"
        api_used = True
        api_error_count = len(api_errors)
        api_error_rate = float(api_error_count / len(df)) if len(df) > 0 else 0.0
    else:
        raise ValueError(f"Unsupported BENCH_MODE: {mode}")

    summary = {
        "benchmark": benchmark_name,
        "mode": mode,
        "judge_method": "model" if judge_model_enabled else "exact",
        "api_provider": api_provider,
        "api_used": api_used,
        "num_samples": int(len(df)),
        metric_name: float(metric_value),
        "contains_match": (
            float(contains_value)
            if mode in {"official", "official_api"} and contains_value is not None
            else None
        ),
        "api_allow_partial": allow_partial,
        "api_error_count": int(api_error_count) if mode == "official_api" else 0,
        "api_error_rate": float(api_error_rate) if mode == "official_api" else 0.0,
        "avg_steps": 1,
        "done_reason": "completed",
    }

    detail_path = out_dir / "smoke_predictions.csv"
    summary_path = out_dir / "smoke_summary.json"

    try:
        df.to_csv(detail_path, index=False, encoding="utf-8-sig")
    except PermissionError:
        detail_path = out_dir / "smoke_predictions_latest.csv"
        df.to_csv(detail_path, index=False, encoding="utf-8-sig")

    try:
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    except PermissionError:
        summary_path = out_dir / "smoke_summary_latest.json"
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("[OK] Smoke benchmark pipeline finished")
    print(f"[OK] Detail: {detail_path.resolve()}")
    print(f"[OK] Summary: {summary_path.resolve()}")
    print(f"[METRIC] {metric_name}={metric_value:.4f}")


if __name__ == "__main__":
    main()
