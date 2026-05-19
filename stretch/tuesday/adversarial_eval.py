"""
Module 7 Week B — Tuesday Stretch (Honors): Adversarial QA Probe.

Reuses the QA pipeline + EM/F1 functions from `lab.py`. Implement the TODO
functions below; see the stretch page for full task description.
"""

import json
import os
import sys

import pandas as pd

# Import the lab's existing functions (we reuse build_qa_pipeline, predict_one,
# evaluate_qa, normalize_answer, exact_match, token_f1)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
import lab  # noqa: E402

REQUIRED_COLUMNS = {"qid", "question", "context", "gold_answer", "pattern_tag"}


def load_adversarial_set(path: str = "stretch/tuesday/adversarial_set.csv") -> pd.DataFrame:
    """
    Load the adversarial test set CSV.

    Verifies columns: qid, question, context, gold_answer, pattern_tag.
    """
    df = pd.read_csv(path)

    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(
            f"adversarial_set.csv is missing required columns: {sorted(missing)}. "
            f"Found columns: {sorted(df.columns.tolist())}"
        )

    return df


def evaluate_adversarial(qa, df: pd.DataFrame) -> dict:
    """
    Run the QA pipeline on the adversarial set; compute aggregate + per-pattern metrics.
    """
    # Pass a DataFrame — lab.evaluate_qa calls .iterrows() internally
    examples_df = df[["qid", "question", "context", "gold_answer"]].reset_index(drop=True)
    agg = lab.evaluate_qa(qa, examples_df)

    # Build a qid → pattern_tag lookup for fast enrichment
    tag_lookup = dict(zip(df["qid"], df["pattern_tag"]))

    # Enrich each prediction with its pattern_tag
    predictions = agg["predictions"]
    for pred in predictions:
        pred["pattern_tag"] = tag_lookup.get(pred["qid"], "unknown")

    # Per-pattern aggregates
    per_pattern = {}
    for tag in df["pattern_tag"].unique():
        group = [p for p in predictions if p["pattern_tag"] == tag]
        n = len(group)
        if n == 0:
            continue
        em = sum(p["em"] for p in group) / n
        f1 = sum(p["f1"] for p in group) / n
        per_pattern[tag] = {"em": round(em, 4), "f1": round(f1, 4), "n": n}

    return {
        "em": agg["em"],
        "f1": agg["f1"],
        "n": agg["n"],
        "per_pattern": per_pattern,
        "predictions": predictions,
    }


def main() -> None:
    """Load adversarial set, run evaluation, write predictions + metrics."""
    df = load_adversarial_set()
    qa = lab.build_qa_pipeline(lab.get_qa_model_name())
    result = evaluate_adversarial(qa, df)

    pred_df = pd.DataFrame(result["predictions"])
    pred_df.to_csv("stretch/tuesday/adversarial_predictions.csv", index=False)

    metrics = {
        "em": result["em"],
        "f1": result["f1"],
        "n": result["n"],
        "per_pattern": result["per_pattern"],
        "model": lab.get_qa_model_name(),
    }
    with open("stretch/tuesday/adversarial_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"Aggregate EM = {result['em']:.4f}")
    print(f"Aggregate F1 = {result['f1']:.4f}")
    print(f"n = {result['n']}")
    print(f"Per-pattern: {list(result['per_pattern'].keys())}")


if __name__ == "__main__":
    main()