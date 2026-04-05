#!/usr/bin/env python3
"""
export.py — Aggregate evaluation results into summary.json for the dashboard.

Usage:
  python export.py    # Generates results/summary.json
"""

import json
from datetime import datetime, timezone
from pathlib import Path

import yaml

BASE_DIR = Path(__file__).parent
CONFIG_DIR = BASE_DIR / "config"
RESULTS_DIR = BASE_DIR / "results"
EVALUATIONS_DIR = RESULTS_DIR / "evaluations"
RESPONSES_DIR = RESULTS_DIR / "responses"

DIMENSIONS = [
    "originality",
    "voice_and_style",
    "coherence_and_structure",
    "depth_of_thought",
    "instruction_adherence",
]


def load_configs():
    with open(CONFIG_DIR / "models.yaml") as f:
        models = yaml.safe_load(f)["models"]
    with open(CONFIG_DIR / "rubric.yaml") as f:
        rubric = yaml.safe_load(f)["rubric"]
    with open(CONFIG_DIR / "prompts.yaml") as f:
        prompts = yaml.safe_load(f)["prompts"]
    return models, rubric, prompts


def load_response(model_id, prompt_id):
    """Load the raw response text for a given model+prompt."""
    path = RESPONSES_DIR / model_id / f"{prompt_id}.json"
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return None


def avg(values):
    values = [v for v in values if v is not None]
    if not values:
        return None
    return round(sum(values) / len(values), 4)


def main():
    models_cfg, rubric, prompts_cfg = load_configs()
    weights = rubric["weights"]
    prompts_map = {p["id"]: p for p in prompts_cfg}

    models_index = {m["id"]: m for m in models_cfg}

    if not EVALUATIONS_DIR.exists():
        print("No evaluations directory found. Run evaluate.py first.")
        return

    # Collect all evaluation data keyed by (model_id, prompt_id)
    all_evals = {}
    for model_dir in sorted(EVALUATIONS_DIR.iterdir()):
        if not model_dir.is_dir():
            continue
        model_id = model_dir.name
        for eval_file in sorted(model_dir.glob("*_eval.json")):
            with open(eval_file) as f:
                data = json.load(f)
            prompt_id = data["prompt_id"]
            all_evals[(model_id, prompt_id)] = data

    if not all_evals:
        print("No evaluation files found. Run evaluate.py first.")
        return

    # Discover which model IDs actually have evaluations
    evaluated_model_ids = sorted({k[0] for k in all_evals})

    model_summaries = []
    for model_id in evaluated_model_ids:
        model_meta = models_index.get(model_id, {})
        model_evals = {
            prompt_id: data
            for (mid, prompt_id), data in all_evals.items()
            if mid == model_id
        }

        # Build per-prompt entries
        prompt_entries = []
        for prompt_id, eval_data in sorted(model_evals.items()):
            response_data = load_response(model_id, prompt_id)
            response_text = response_data["response"] if response_data else ""
            response_preview = response_text[:200] if response_text else ""

            # Judge reasoning
            judge_reasoning = {}
            for judge_id, judge_data in eval_data.get("judges", {}).items():
                if "error" not in judge_data:
                    judge_reasoning[judge_id] = judge_data.get("reasoning", "")

            prompt_entries.append({
                "prompt_id": prompt_id,
                "category": eval_data.get("category", ""),
                "scores": eval_data.get("avg_scores", {}),
                "weighted_total": eval_data.get("weighted_total"),
                "response_preview": response_preview,
                "full_response": response_text,
                "judge_reasoning": judge_reasoning,
                "flagged": eval_data.get("flagged", False),
            })

        # Overall dimension averages
        dimension_averages = {}
        for dim in DIMENSIONS:
            vals = [
                e["scores"].get(dim)
                for e in prompt_entries
                if e["scores"].get(dim) is not None
            ]
            dimension_averages[dim] = avg(vals)

        # Overall weighted score
        overall_score = avg([e["weighted_total"] for e in prompt_entries])

        # Category scores
        categories = sorted({e["category"] for e in prompt_entries})
        category_scores = {}
        for cat in categories:
            cat_entries = [e for e in prompt_entries if e["category"] == cat]
            cat_weighted = [e["weighted_total"] for e in cat_entries if e["weighted_total"] is not None]
            category_scores[cat] = avg(cat_weighted)

        model_summaries.append({
            "id": model_id,
            "name": model_meta.get("name", model_id),
            "overall_score": overall_score,
            "dimension_averages": dimension_averages,
            "category_scores": category_scores,
            "prompts": prompt_entries,
        })

    # Sort models by overall score descending
    model_summaries.sort(key=lambda m: m["overall_score"] or 0, reverse=True)

    # Build rankings
    def rank_by(key_fn):
        return [m["id"] for m in sorted(model_summaries, key=key_fn, reverse=True)]

    overall_ranking = [m["id"] for m in model_summaries]

    by_dimension = {}
    for dim in DIMENSIONS:
        by_dimension[dim] = rank_by(
            lambda m, d=dim: m["dimension_averages"].get(d) or 0
        )

    all_categories = sorted({
        cat
        for m in model_summaries
        for cat in m["category_scores"]
    })
    by_category = {}
    for cat in all_categories:
        by_category[cat] = rank_by(
            lambda m, c=cat: m["category_scores"].get(c) or 0
        )

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "rubric": {
            "dimensions": DIMENSIONS,
            "weights": weights,
        },
        "models": model_summaries,
        "rankings": {
            "overall": overall_ranking,
            "by_dimension": by_dimension,
            "by_category": by_category,
        },
    }

    out_path = RESULTS_DIR / "summary.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"Summary written to {out_path}")
    print(f"Models included: {len(model_summaries)}")
    print(f"Overall ranking: {' > '.join(overall_ranking)}")


if __name__ == "__main__":
    main()
