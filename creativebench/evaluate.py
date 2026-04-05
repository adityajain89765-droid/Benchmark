#!/usr/bin/env python3
"""
evaluate.py — LLM-as-judge scoring for CreativeBench responses.

Usage:
  python evaluate.py                        # Evaluate all responses
  python evaluate.py --models gpt-4o        # Only evaluate a specific model's responses
  python evaluate.py --judge anthropic       # Use only one judge (faster, cheaper)
"""

import argparse
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).parent
CONFIG_DIR = BASE_DIR / "config"
RESULTS_DIR = BASE_DIR / "results"
RESPONSES_DIR = RESULTS_DIR / "responses"
EVALUATIONS_DIR = RESULTS_DIR / "evaluations"

DIMENSIONS = [
    "originality",
    "voice_and_style",
    "coherence_and_structure",
    "depth_of_thought",
    "instruction_adherence",
]


# ---------------------------------------------------------------------------
# Judge implementations (same provider logic as run_bench.py)
# ---------------------------------------------------------------------------

def call_anthropic_judge(model_string, system_prompt, user_message, api_key):
    import anthropic
    client = anthropic.Anthropic(api_key=api_key)
    response = client.messages.create(
        model=model_string,
        max_tokens=1024,
        temperature=0.0,
        system=system_prompt,
        messages=[{"role": "user", "content": user_message}],
    )
    return response.content[0].text


def call_openai_judge(model_string, system_prompt, user_message, api_key):
    from openai import OpenAI
    client = OpenAI(api_key=api_key)
    response = client.chat.completions.create(
        model=model_string,
        max_tokens=1024,
        temperature=0.0,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ],
    )
    return response.choices[0].message.content


JUDGE_DISPATCH = {
    "anthropic": call_anthropic_judge,
    "openai": call_openai_judge,
}


# ---------------------------------------------------------------------------
# Rubric helpers
# ---------------------------------------------------------------------------

def load_rubric():
    with open(CONFIG_DIR / "rubric.yaml") as f:
        return yaml.safe_load(f)["rubric"]


def load_prompts_map():
    with open(CONFIG_DIR / "prompts.yaml") as f:
        prompts = yaml.safe_load(f)["prompts"]
    return {p["id"]: p for p in prompts}


def build_dimensions_block(rubric):
    lines = []
    for dim in rubric["dimensions"]:
        lines.append(f"**{dim['name']}**: {dim['description']}")
        for score, desc in sorted(dim["scoring"].items()):
            lines.append(f"  {score}: {desc}")
        lines.append("")
    return "\n".join(lines)


def build_judge_prompt(rubric, prompt_cfg):
    template = rubric["judge_config"]["judge_system_prompt"]
    dimensions_block = build_dimensions_block(rubric)
    constraints = prompt_cfg.get("constraints", "None specified")
    return template.format(
        dimensions_block=dimensions_block,
        constraints=constraints,
    )


def build_user_message(prompt_text, response_text):
    return (
        f"## Original Prompt\n\n{prompt_text}\n\n"
        f"## Model Response\n\n{response_text}"
    )


def parse_scores(raw_text):
    """Extract JSON scores from judge response, with fallback regex parsing."""
    # Try direct JSON parse first
    text = raw_text.strip()
    # Strip markdown code fences if present
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    try:
        data = json.loads(text)
        return data
    except json.JSONDecodeError:
        pass

    # Fallback: extract JSON object with regex
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass

    return None


def call_with_retry(fn, max_retries=2):
    delay = 3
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


# ---------------------------------------------------------------------------
# Core evaluation logic
# ---------------------------------------------------------------------------

def evaluate_response(response_data, rubric, prompts_map, judges_cfg,
                       judge_filter=None):
    prompt_id = response_data["prompt_id"]
    prompt_cfg = prompts_map.get(prompt_id)
    if not prompt_cfg:
        print(f"    WARNING: prompt config not found for {prompt_id}")
        return None

    system_prompt = build_judge_prompt(rubric, prompt_cfg)
    user_message = build_user_message(response_data["prompt"], response_data["response"])

    model_being_judged = response_data["model"]
    judge_results = {}

    for judge_cfg in judges_cfg:
        judge_provider = judge_cfg["provider"]
        judge_model = judge_cfg["model_string"]
        judge_id = judge_model.split("/")[-1] if "/" in judge_model else judge_model

        # Skip if filtering by judge
        if judge_filter and judge_provider != judge_filter:
            continue

        # Never let a model judge its own output — compare model strings
        if judge_cfg["model_string"] in response_data.get("model_string", ""):
            print(f"    Skipping self-evaluation ({judge_id} judging itself)")
            continue

        api_key = os.environ.get(judge_cfg["api_key_env"])
        if not api_key:
            print(f"    WARNING: {judge_cfg['api_key_env']} not set — skipping judge {judge_id}")
            continue

        dispatch_fn = JUDGE_DISPATCH.get(judge_provider)
        if not dispatch_fn:
            print(f"    ERROR: Unknown judge provider '{judge_provider}'")
            continue

        raw = None
        scores = None

        # First attempt
        try:
            raw = call_with_retry(
                lambda dp=dispatch_fn, jm=judge_model, sp=system_prompt,
                       um=user_message, ak=api_key: dp(jm, sp, um, ak)
            )
            scores = parse_scores(raw)
        except Exception as exc:
            print(f"    Judge {judge_id} failed: {exc}")

        # If parse failed, retry once with an explicit nudge
        if scores is None:
            print(f"    JSON parse failed for {judge_id}, retrying...")
            try:
                nudge = user_message + "\n\nIMPORTANT: Respond ONLY with a valid JSON object."
                raw = call_with_retry(
                    lambda dp=dispatch_fn, jm=judge_model, sp=system_prompt,
                           um=nudge, ak=api_key: dp(jm, sp, um, ak)
                )
                scores = parse_scores(raw)
            except Exception as exc:
                print(f"    Retry also failed for {judge_id}: {exc}")

        if scores is None:
            print(f"    Flagging {judge_id} result as unparseable")
            judge_results[judge_id] = {"error": "unparseable", "raw": raw}
            continue

        # Validate all dimensions present
        judge_entry = {dim: scores.get(dim) for dim in DIMENSIONS}
        judge_entry["reasoning"] = scores.get("reasoning", "")
        judge_results[judge_id] = judge_entry

    if not judge_results:
        return None

    # Compute averages (only over judges with numeric scores)
    valid_judges = {
        jid: jdata for jid, jdata in judge_results.items()
        if "error" not in jdata and all(
            isinstance(jdata.get(d), (int, float)) for d in DIMENSIONS
        )
    }

    if not valid_judges:
        avg_scores = {d: None for d in DIMENSIONS}
        weighted_total = None
        flagged = True
    else:
        avg_scores = {}
        for dim in DIMENSIONS:
            vals = [jdata[dim] for jdata in valid_judges.values()]
            avg_scores[dim] = round(sum(vals) / len(vals), 3)

        weights = rubric["weights"]
        weighted_total = round(
            sum(avg_scores[d] * weights.get(d, 0) for d in DIMENSIONS), 4
        )

        # Check for disagreement
        threshold = rubric["judge_config"].get("disagreement_threshold", 2)
        flagged = False
        if len(valid_judges) >= 2:
            judge_list = list(valid_judges.values())
            for dim in DIMENSIONS:
                vals = [jd[dim] for jd in judge_list]
                if max(vals) - min(vals) >= threshold:
                    flagged = True
                    break

    return {
        "model": model_being_judged,
        "prompt_id": prompt_id,
        "category": response_data["category"],
        "judges": judge_results,
        "avg_scores": avg_scores,
        "weighted_total": weighted_total,
        "flagged": flagged,
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
    }


def eval_output_path(model_id, prompt_id):
    model_dir = EVALUATIONS_DIR / model_id
    model_dir.mkdir(parents=True, exist_ok=True)
    return model_dir / f"{prompt_id}_eval.json"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="CreativeBench evaluator")
    parser.add_argument("--models", nargs="+", metavar="MODEL_ID",
                        help="Only evaluate responses from these models")
    parser.add_argument("--judge", choices=["anthropic", "openai"],
                        help="Use only this judge provider")
    args = parser.parse_args()

    rubric = load_rubric()
    prompts_map = load_prompts_map()
    judges_cfg = rubric["judge_config"]["judges"]

    # Collect response files
    response_files = []
    if not RESPONSES_DIR.exists():
        print("No responses directory found. Run run_bench.py first.")
        sys.exit(1)

    for model_dir in sorted(RESPONSES_DIR.iterdir()):
        if not model_dir.is_dir():
            continue
        model_id = model_dir.name
        if args.models and model_id not in args.models:
            continue
        for resp_file in sorted(model_dir.glob("*.json")):
            response_files.append(resp_file)

    if not response_files:
        print("No response files found matching filters.")
        sys.exit(1)

    total = len(response_files)
    print(f"\nCreativeBench Evaluator")
    print(f"{'=' * 50}")
    print(f"Response files: {total}")
    if args.judge:
        print(f"Judge filter: {args.judge}")

    successes = 0
    skipped = 0
    failures = 0
    flagged_count = 0

    for idx, resp_file in enumerate(response_files, 1):
        with open(resp_file) as f:
            response_data = json.load(f)

        model_id = response_data["model"]
        prompt_id = response_data["prompt_id"]
        out_path = eval_output_path(model_id, prompt_id)

        label = f"[{idx}/{total}] {model_id} × {prompt_id}"
        print(f"  {label} ...", end=" ", flush=True)

        if out_path.exists():
            print("skipped (already evaluated)")
            skipped += 1
            continue

        try:
            result = evaluate_response(
                response_data, rubric, prompts_map, judges_cfg, args.judge
            )
        except Exception as exc:
            print(f"FAILED: {exc}")
            failures += 1
            continue

        if result is None:
            print("FAILED (no valid judge results)")
            failures += 1
            continue

        with open(out_path, "w") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)

        flag_str = " [FLAGGED]" if result["flagged"] else ""
        score_str = f"{result['weighted_total']:.3f}" if result["weighted_total"] is not None else "N/A"
        print(f"✓ score={score_str}{flag_str}")
        successes += 1
        if result["flagged"]:
            flagged_count += 1

    print(f"\n{'=' * 50}")
    print(f"Done.  Evaluated: {successes}  |  Skipped: {skipped}  |  "
          f"Failures: {failures}  |  Flagged: {flagged_count}")


if __name__ == "__main__":
    main()
