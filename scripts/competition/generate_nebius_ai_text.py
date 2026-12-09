"""Generate fresh AI-text rows through Nebius Token Factory."""

import argparse
import concurrent.futures
import fcntl
import hashlib
import json
import os
import random
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

API_URL = "https://api.tokenfactory.nebius.com/v1/chat/completions"

DEFAULT_MODELS = [
    "Qwen/Qwen3.8-27B",
    "openai/gpt-oss-120b",
    "google/gemma-3-27b-it",
    "nvidia/Nemotron-3_5-Lightning",
    "deepseek-ai/DeepSeek-V4.1-Flash-1017",
    "zai-org/GLM-5.4",
]

DOMAINS = [
    ("reddit-advice", "a Reddit-style answer giving practical advice"),
    ("news-explainer", "a concise news explainer"),
    ("product-review", "a detailed consumer product review"),
    ("academic-essay", "an academic essay paragraph sequence"),
    ("technical-answer", "a technical answer with concrete steps"),
    ("short-story", "a piece of contemporary fiction"),
    ("work-email", "a professional workplace email"),
    ("travel-guide", "a local travel recommendation"),
    ("science-summary", "a plain-language science summary"),
    ("finnish-essay", "a Finnish-language factual essay"),
]

TOPICS = [
    "housing costs",
    "cycling infrastructure",
    "artificial intelligence in schools",
    "electric cars",
    "public libraries",
    "remote work",
    "urban gardening",
    "space debris",
    "sleep habits",
    "privacy online",
    "food waste",
    "quantum computing",
    "personal finance",
    "video game design",
    "marine conservation",
    "public transport",
    "smartphones and attention",
    "renewable energy",
    "job interviews",
    "language learning",
]

STYLES = [
    "plain and direct",
    "slightly informal but coherent",
    "written by a careful non-native English speaker",
    "specific, with small imperfections in punctuation",
    "neutral and encyclopedic",
]


def build_prompt(domain: str, description: str, topic: str, style: str, length: int) -> str:
    language = "Write in Finnish. " if domain == "finnish-essay" else ""
    return (
        f"Write {description} about {topic}. {language}"
        f"Make it {style}. Write about {length} words. "
        "Do not mention that you are an AI, do not use a disclaimer, and do not use bullet points unless they are natural for the format."
    )


def normalized_sha256(text: str) -> str:
    normalized = " ".join(text.lower().split())
    return hashlib.sha256(normalized.encode()).hexdigest()


def call_nebius(api_key: str, model: str, prompt: str, seed: int, timeout: int) -> str:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.8,
        "top_p": 0.95,
        "max_tokens": 1200,
        "seed": seed,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    request = urllib.request.Request(
        API_URL,
        data=json.dumps(body).encode(),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
        method="POST",
    )
    last_error = None
    for attempt in range(6):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                payload = json.loads(response.read().decode())
            content = payload["choices"][0]["message"].get("content")
            if content is None:
                raise RuntimeError("Nebius returned empty content")
            return content.strip()
        except urllib.error.HTTPError as error:
            last_error = error
            if error.code not in {408, 409, 425, 429, 500, 502, 503, 504}:
                detail = error.read().decode(errors="replace")[:500]
                raise RuntimeError(f"Nebius HTTP {error.code}: {detail}") from error
            time.sleep(min(30, 2**attempt) + random.random())
        except (TimeoutError, urllib.error.URLError, json.JSONDecodeError) as error:
            last_error = error
            time.sleep(min(30, 2**attempt) + random.random())
    raise RuntimeError(f"Nebius request failed after retries: {last_error}")


def planned_rows(num_samples: int, models: list[str], seed: int) -> list[dict]:
    rng = random.Random(seed)
    combinations = [
        (model, domain, description, topic, style)
        for model in models
        for domain, description in DOMAINS
        for topic in TOPICS
        for style in STYLES
    ]
    rng.shuffle(combinations)
    rows = []
    for index in range(num_samples):
        model, domain, description, topic, style = combinations[index % len(combinations)]
        length = rng.choice([120, 160, 220, 300, 420])
        row_seed = seed + index
        rows.append(
            {
                "index": index,
                "model": model,
                "domain": domain,
                "topic": topic,
                "style": style,
                "length": length,
                "seed": row_seed,
                "prompt": build_prompt(domain, description, topic, style, length),
            }
        )
    return rows


def write_row(path: Path, row: dict, lock_path: Path) -> None:
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            with path.open("a") as output:
                output.write(json.dumps(row, ensure_ascii=False) + "\n")
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def generated_family(model: str) -> str:
    name = model.split("/")[-1].lower()
    for prefix in ("gpt-oss", "deepseek", "nemotron", "qwen", "gemma", "glm", "minimax", "kimi"):
        if name.startswith(prefix):
            return prefix.replace("-", "_")
    return re.split(r"[-_]", name, maxsplit=1)[0]


def generate_one(api_key: str, plan: dict) -> dict:
    last_error = None
    text = ""
    for attempt in range(2):
        try:
            text = call_nebius(api_key, plan["model"], plan["prompt"], plan["seed"] + attempt * 1_000_000, timeout=120)
        except RuntimeError as error:
            last_error = error
            continue
        if len(text.split()) >= 40:
            break
        last_error = RuntimeError(f"Nebius row {plan['index']} returned only {len(text.split())} words")
    else:
        raise last_error
    if len(text.split()) < 40:
        raise last_error
    return {
        "text": text,
        "label": 1,
        "src": f"nebius_{plan['domain']}_{plan['model'].split('/')[-1].lower()}",
        "generator": plan["model"],
        "generator_family": generated_family(plan["model"]),
        "domain": plan["domain"],
        "modality": "text",
        "lang": "fi" if plan["domain"] == "finnish-essay" else "en",
        "sha256": normalized_sha256(text),
        "generation_seed": plan["seed"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--num-samples", type=int, default=600)
    parser.add_argument("--models", default=",".join(DEFAULT_MODELS))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20261209)
    parser.add_argument("--allow-failures", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    models = [model.strip() for model in args.models.split(",") if model.strip()]
    if not models:
        raise ValueError("at least one model is required")
    plan = planned_rows(args.num_samples, models, args.seed)
    if args.dry_run:
        print(json.dumps({"planned_rows": len(plan), "models": models}, indent=2))
        return

    api_key = os.environ.get("NEBIUS_API_KEY")
    if not api_key:
        raise RuntimeError("NEBIUS_API_KEY is not set")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    lock_path = output.with_suffix(output.suffix + ".lock")
    done = 0
    failures = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(generate_one, api_key, row): row for row in plan}
        for future in concurrent.futures.as_completed(futures):
            row = futures[future]
            try:
                result = future.result()
            except Exception as error:
                failures.append({"index": row["index"], "model": row["model"], "error": str(error)})
                continue
            write_row(output, result, lock_path)
            done += 1
            if done % 25 == 0:
                print(f"wrote {done}/{len(plan)} rows", flush=True)
    lock_path.unlink(missing_ok=True)
    if failures:
        failure_path = output.with_suffix(output.suffix + ".failures.json")
        failure_path.write_text(json.dumps(failures, indent=2, ensure_ascii=False))
        if len(failures) > args.allow_failures:
            raise RuntimeError(f"{len(failures)} Nebius rows failed; details in {failure_path}")
    print(json.dumps({"output": str(output), "rows": done, "failures": len(failures)}, indent=2))


if __name__ == "__main__":
    main()
