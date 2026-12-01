import argparse
import json
import math
from pathlib import Path


def load_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def index_loss_by_step(loss_history):
    indexed = {}
    for row in loss_history:
        step = int(row["step"])
        indexed[step] = row
    return indexed


def discounted_cost(row):
    return float(row["discounted_cost"] if "discounted_cost" in row else row["cost"])


def discounted_return(row):
    return float(
        row["discounted_return"] if "discounted_return" in row else row["return"]
    )


def select_checkpoint(
    eval_history,
    loss_history,
    selection_start_step: int,
    val_loss_tolerance_frac: float,
    patience_evals: int,
    selection_end_step: int | None = None,
):
    late_evals = [
        row
        for row in eval_history
        if int(row["step"]) >= int(selection_start_step)
        and (
            selection_end_step is None
            or int(row["step"]) <= int(selection_end_step)
        )
    ]
    if not late_evals:
        raise ValueError(
            "No evaluation checkpoints found in the requested selection range: "
            f"start={selection_start_step}, end={selection_end_step}."
        )

    loss_by_step = index_loss_by_step(loss_history)
    candidates = []
    for row in late_evals:
        step = int(row["step"])
        merged = dict(row)
        loss_row = loss_by_step.get(step, {})
        if "val_loss" in loss_row:
            merged["val_loss"] = float(loss_row["val_loss"])
        if "train_loss" in loss_row:
            merged["train_loss"] = float(loss_row["train_loss"])
        candidates.append(merged)

    late_val_losses = [
        float(row["val_loss"]) for row in candidates
        if "val_loss" in row and math.isfinite(float(row["val_loss"]))
    ]

    stability_anchor_step = int(selection_start_step)
    patience_trigger_step = None
    best_val_loss = None
    max_allowed_val_loss = None

    if late_val_losses:
        best_seen = math.inf
        best_seen_step = None
        stale_evals = 0
        val_candidates = sorted(
            [
                row for row in candidates
                if "val_loss" in row and math.isfinite(float(row["val_loss"]))
            ],
            key=lambda row: int(row["step"]),
        )
        for row in val_candidates:
            val_loss = float(row["val_loss"])
            if val_loss < best_seen:
                best_seen = val_loss
                best_seen_step = int(row["step"])
                stale_evals = 0
            else:
                stale_evals += 1
                if stale_evals >= int(patience_evals):
                    stability_anchor_step = int(best_seen_step)
                    patience_trigger_step = int(row["step"])
                    break

        best_val_loss = min(late_val_losses)
        max_allowed_val_loss = best_val_loss * (1.0 + float(val_loss_tolerance_frac))
        candidates = [row for row in candidates if int(row["step"]) >= stability_anchor_step]

    selection_reason = "discounted_cost_only"
    if best_val_loss is not None:
        eligible = [
            row for row in candidates
            if "val_loss" in row and math.isfinite(float(row["val_loss"]))
            and float(row["val_loss"]) <= max_allowed_val_loss
        ]
        if eligible:
            candidates = eligible
            selection_reason = "discounted_cost_with_val_loss_filter"

    selected = min(candidates, key=lambda row: (discounted_cost(row), int(row["step"])))
    return {
        "selection_start_step": int(selection_start_step),
        "selection_end_step": (
            int(selection_end_step) if selection_end_step is not None else None
        ),
        "val_loss_tolerance_frac": float(val_loss_tolerance_frac),
        "patience_evals": int(patience_evals),
        "stability_anchor_step": int(stability_anchor_step),
        "patience_trigger_step": patience_trigger_step,
        "best_late_val_loss": best_val_loss,
        "max_allowed_val_loss": max_allowed_val_loss,
        "selection_reason": selection_reason,
        "selected_step": int(selected["step"]),
        "selected_checkpoint_dir": selected.get("checkpoint_dir"),
        "selected_discounted_cost": discounted_cost(selected),
        "selected_discounted_cost_std": float(
            selected.get("discounted_cost_std", selected.get("cost_std", float("nan")))
        ),
        "selected_discounted_return": discounted_return(selected),
        "selected_discounted_return_std": float(
            selected.get("discounted_return_std", selected.get("return_std", float("nan")))
        ),
        "selected_val_loss": float(selected["val_loss"]) if "val_loss" in selected else None,
        "selected_train_loss": float(selected["train_loss"]) if "train_loss" in selected else None,
        "num_late_eval_points": len(late_evals),
        "num_eligible_candidates": len(candidates),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Select a DT checkpoint from the late training stage using eval cost and validation loss."
    )
    parser.add_argument("--eval_json", type=str, required=True)
    parser.add_argument("--loss_json", type=str, required=True)
    parser.add_argument("--selection_start_step", type=int, default=15000)
    parser.add_argument("--selection_end_step", type=int)
    parser.add_argument("--val_loss_tolerance_frac", type=float, default=0.05)
    parser.add_argument("--patience_evals", type=int, default=4)
    parser.add_argument("--output_json", type=str, required=True)
    args = parser.parse_args()

    eval_history = load_json(Path(args.eval_json))
    loss_history = load_json(Path(args.loss_json))
    summary = select_checkpoint(
        eval_history=eval_history,
        loss_history=loss_history,
        selection_start_step=args.selection_start_step,
        selection_end_step=args.selection_end_step,
        val_loss_tolerance_frac=args.val_loss_tolerance_frac,
        patience_evals=args.patience_evals,
    )

    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
