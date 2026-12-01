import argparse
import json
from pathlib import Path


def load_history(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def choose_checkpoint(history, min_step: int, metric: str):
    candidates = [
        row for row in history
        if int(row.get("step", -1)) >= min_step and row.get("checkpoint_dir")
    ]
    if not candidates:
        raise ValueError(
            f"No checkpoint candidates found at or after step {min_step}."
        )

    if metric == "cost":
        selected = min(
            candidates,
            key=lambda row: (float(row["cost"]), -int(row["step"])),
        )
    elif metric == "return":
        selected = max(
            candidates,
            key=lambda row: (float(row["return"]), int(row["step"])),
        )
    else:
        raise ValueError(f"Unsupported metric: {metric}")

    return candidates, selected


def main():
    parser = argparse.ArgumentParser(
        description="Select a late-stage IQL checkpoint from eval history."
    )
    parser.add_argument("--eval_json", type=str, required=True)
    parser.add_argument("--output_json", type=str, required=True)
    parser.add_argument("--min_step", type=int, default=80000)
    parser.add_argument("--metric", type=str, default="cost", choices=["cost", "return"])
    args = parser.parse_args()

    eval_path = Path(args.eval_json)
    history = load_history(eval_path)
    candidates, selected = choose_checkpoint(history, args.min_step, args.metric)

    payload = {
        "eval_json": str(eval_path),
        "metric": args.metric,
        "min_step": int(args.min_step),
        "candidate_count": len(candidates),
        "selected_step": int(selected["step"]),
        "selected_checkpoint_dir": str(selected["checkpoint_dir"]),
        "selected_cost": float(selected.get("cost")),
        "selected_return": float(selected.get("return")),
        "selected_full_match_pct": float(selected.get("full_match_pct")),
        "selected_projected_full_match_pct": float(
            selected.get("projected_full_match_pct", selected.get("full_match_pct"))
        ),
        "selected_row": selected,
    }

    output_path = Path(args.output_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(
        f"[SELECT] step={payload['selected_step']} cost={payload['selected_cost']:.6f} "
        f"from {payload['candidate_count']} candidates"
    )


if __name__ == "__main__":
    main()
