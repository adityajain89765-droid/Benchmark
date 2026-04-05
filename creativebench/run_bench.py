#!/usr/bin/env python3
"""
run_bench.py — Run creative prompts against multiple LLM models.

Usage:
  python run_bench.py                                        # Run all prompts × all models
  python run_bench.py --models claude-sonnet-4 gpt-4o       # Specific models only
  python run_bench.py --prompts prompt_001 prompt_005       # Specific prompts only
  python run_bench.py --category indian_context              # Run one category
  python run_bench.py --runs 3                               # 3 runs per prompt (for variance)
  python run_bench.py --dry-run                              # Show what would run without calling APIs
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

BASE_DIR = Path(__file__).parent
CONFIG_DIR = BASE_DIR / "config"
RESULTS_DIR = BASE_DIR / "results"
RESPONSES_DIR = RESULTS_DIR / "responses"


# ---------------------------------------------------------------------------
# Provider implementations
# ---------------------------------------------------------------------------

def generate_anthropic(model_string, prompt, system_prompt, params, api_key):
    import anthropic
    client = anthropic.Anthropic(api_key=api_key)

    kwargs = {
        "model": model_string,
        "max_tokens": params.get("max_tokens", 2048),
        "temperature": params.get("temperature", 0.7),
        "messages": [{"role": "user", "content": prompt}],
    }
    if system_prompt:
        kwargs["system"] = system_prompt

    start = time.time()
    response = client.messages.create(**kwargs)
    latency_ms = int((time.time() - start) * 1000)

    return {
        "text": response.content[0].text,
        "latency_ms": latency_ms,
        "tokens_in": response.usage.input_tokens,
        "tokens_out": response.usage.output_tokens,
    }


def generate_openai(model_string, prompt, system_prompt, params, api_key,
                    base_url=None):
    from openai import OpenAI
    client_kwargs = {"api_key": api_key}
    if base_url:
        client_kwargs["base_url"] = base_url
    client = OpenAI(**client_kwargs)

    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    start = time.time()
    response = client.chat.completions.create(
        model=model_string,
        max_tokens=params.get("max_tokens", 2048),
        temperature=params.get("temperature", 0.7),
        messages=messages,
    )
    latency_ms = int((time.time() - start) * 1000)

    usage = response.usage
    return {
        "text": response.choices[0].message.content,
        "latency_ms": latency_ms,
        "tokens_in": usage.prompt_tokens if usage else 0,
        "tokens_out": usage.completion_tokens if usage else 0,
    }


def generate_google(model_string, prompt, system_prompt, params, api_key):
    import google.generativeai as genai
    genai.configure(api_key=api_key)

    generation_config = {
        "max_output_tokens": params.get("max_tokens", 2048),
        "temperature": params.get("temperature", 0.7),
    }

    model_kwargs = {"generation_config": generation_config}
    if system_prompt:
        model_kwargs["system_instruction"] = system_prompt

    model = genai.GenerativeModel(model_string, **model_kwargs)

    start = time.time()
    response = model.generate_content(prompt)
    latency_ms = int((time.time() - start) * 1000)

    tokens_in = 0
    tokens_out = 0
    if hasattr(response, "usage_metadata") and response.usage_metadata:
        tokens_in = getattr(response.usage_metadata, "prompt_token_count", 0) or 0
        tokens_out = getattr(response.usage_metadata, "candidates_token_count", 0) or 0

    return {
        "text": response.text,
        "latency_ms": latency_ms,
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
    }


PROVIDER_DISPATCH = {
    "anthropic": lambda model_string, prompt, system_prompt, params, api_key:
        generate_anthropic(model_string, prompt, system_prompt, params, api_key),
    "openai": lambda model_string, prompt, system_prompt, params, api_key:
        generate_openai(model_string, prompt, system_prompt, params, api_key),
    "google": lambda model_string, prompt, system_prompt, params, api_key:
        generate_google(model_string, prompt, system_prompt, params, api_key),
    "together": lambda model_string, prompt, system_prompt, params, api_key:
        generate_openai(model_string, prompt, system_prompt, params, api_key,
                        base_url="https://api.together.xyz/v1"),
    "fireworks": lambda model_string, prompt, system_prompt, params, api_key:
        generate_openai(model_string, prompt, system_prompt, params, api_key,
                        base_url="https://api.fireworks.ai/inference/v1"),
    "openrouter": lambda model_string, prompt, system_prompt, params, api_key:
        generate_openai(model_string, prompt, system_prompt, params, api_key,
                        base_url="https://openrouter.ai/api/v1"),
}


# ---------------------------------------------------------------------------
# Core runner
# ---------------------------------------------------------------------------

def load_configs():
    with open(CONFIG_DIR / "models.yaml") as f:
        models = yaml.safe_load(f)["models"]
    with open(CONFIG_DIR / "prompts.yaml") as f:
        prompts = yaml.safe_load(f)["prompts"]
    return models, prompts


def response_path(model_id, prompt_id, run=None):
    model_dir = RESPONSES_DIR / model_id
    model_dir.mkdir(parents=True, exist_ok=True)
    if run is not None and run > 1:
        return model_dir / f"{prompt_id}_run{run}.json"
    return model_dir / f"{prompt_id}.json"


def call_with_retry(fn, max_retries=3):
    delay = 2
    last_exc = None
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            if attempt < max_retries:
                print(f"    Retry {attempt + 1}/{max_retries} after error: {exc} (waiting {delay}s)")
                time.sleep(delay)
                delay *= 2
    raise last_exc


def run_pair(model, prompt_cfg, run_num, dry_run):
    model_id = model["id"]
    prompt_id = prompt_cfg["id"]
    out_path = response_path(model_id, prompt_id, run_num)

    if out_path.exists():
        return "skipped"

    if dry_run:
        return "would_run"

    api_key = os.environ.get(model["api_key_env"])
    if not api_key:
        print(f"    WARNING: {model['api_key_env']} not set — skipping")
        return "no_key"

    provider = model["provider"]
    dispatch_fn = PROVIDER_DISPATCH.get(provider)
    if not dispatch_fn:
        print(f"    ERROR: Unknown provider '{provider}'")
        return "error"

    def do_call():
        return dispatch_fn(
            model["model_string"],
            prompt_cfg["prompt"],
            prompt_cfg.get("system_prompt"),
            model["params"],
            api_key,
        )

    result = call_with_retry(do_call)

    payload = {
        "model": model_id,
        "prompt_id": prompt_id,
        "category": prompt_cfg["category"],
        "prompt": prompt_cfg["prompt"],
        "response": result["text"],
        "latency_ms": result["latency_ms"],
        "tokens_in": result["tokens_in"],
        "tokens_out": result["tokens_out"],
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "run": run_num,
    }
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    return result


def main():
    parser = argparse.ArgumentParser(description="CreativeBench runner")
    parser.add_argument("--models", nargs="+", metavar="MODEL_ID",
                        help="Only run these model IDs")
    parser.add_argument("--prompts", nargs="+", metavar="PROMPT_ID",
                        help="Only run these prompt IDs")
    parser.add_argument("--category", metavar="CATEGORY",
                        help="Only run prompts in this category")
    parser.add_argument("--runs", type=int, default=1,
                        help="Number of runs per prompt (default: 1)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Show what would run without calling APIs")
    args = parser.parse_args()

    models, prompts = load_configs()

    # Filter models
    if args.models:
        model_ids = set(args.models)
        models = [m for m in models if m["id"] in model_ids]
        if not models:
            print(f"ERROR: No models matched: {args.models}")
            sys.exit(1)

    # Filter prompts
    if args.prompts:
        prompt_ids = set(args.prompts)
        prompts = [p for p in prompts if p["id"] in prompt_ids]
    if args.category:
        prompts = [p for p in prompts if p["category"] == args.category]
    if not prompts:
        print("ERROR: No prompts matched the given filters.")
        sys.exit(1)

    total = len(models) * len(prompts) * args.runs
    print(f"\nCreativeBench Runner")
    print(f"{'=' * 50}")
    print(f"Models:  {len(models)}  |  Prompts: {len(prompts)}  |  Runs: {args.runs}")
    print(f"Total pairs: {total}")
    if args.dry_run:
        print("[DRY RUN — no API calls will be made]\n")

    successes = 0
    failures = 0
    skipped = 0
    no_key = 0
    idx = 0

    for run_num in range(1, args.runs + 1):
        for model in models:
            for prompt_cfg in prompts:
                idx += 1
                label = f"[{idx}/{total}] {model['id']} × {prompt_cfg['id']}"
                print(f"  {label} ...", end=" ", flush=True)

                try:
                    result = run_pair(model, prompt_cfg, run_num, args.dry_run)
                except Exception as exc:
                    print(f"FAILED: {exc}")
                    failures += 1
                    continue

                if result == "skipped":
                    print("skipped (already exists)")
                    skipped += 1
                elif result == "would_run":
                    print("would run")
                elif result == "no_key":
                    print("skipped (no API key)")
                    no_key += 1
                elif result == "error":
                    print("error")
                    failures += 1
                else:
                    tok_total = result["tokens_in"] + result["tokens_out"]
                    print(f"✓ ({result['latency_ms']/1000:.1f}s, {tok_total} tokens)")
                    successes += 1

    print(f"\n{'=' * 50}")
    print(f"Done.  Successes: {successes}  |  Skipped: {skipped}  |  "
          f"No key: {no_key}  |  Failures: {failures}")


if __name__ == "__main__":
    main()
