import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def load_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def find_selected_step(summary: dict, seed: int) -> int | None:
    for row in summary.get("per_seed", []):
        if int(row["seed"]) == int(seed):
            return int(row["selected_step"])
    return None


def reporting_max_step(summary: dict) -> int | None:
    value = summary.get("training_configuration", {}).get("max_steps")
    return int(value) if value is not None else None


def within_reporting_budget(rows: list[dict], summary: dict) -> list[dict]:
    max_step = reporting_max_step(summary)
    if max_step is None:
        return rows
    return [row for row in rows if int(row["step"]) <= max_step]


def row_discounted_return(row: dict) -> float:
    return float(
        row["discounted_return"]
        if "discounted_return" in row
        else row["return"]
    )


def plot_discounted_return_progress(
    output_root: Path, summary: dict, output_dir: Path
):
    seeds = [int(seed) for seed in summary["seeds"]]
    histories = {}
    for seed in seeds:
        eval_rows = within_reporting_budget(
            load_json(output_root / f"seed_{seed}" / f"{seed}_eval.json"),
            summary,
        )
        histories[seed] = {
            int(row["step"]): row_discounted_return(row) for row in eval_rows
        }

    common_steps = sorted(
        set.intersection(*(set(history) for history in histories.values()))
    )
    if not common_steps:
        raise ValueError("The seed histories have no common evaluation steps")

    matrix = np.asarray(
        [[histories[seed][step] for step in common_steps] for seed in seeds],
        dtype=np.float64,
    )
    mean = matrix.mean(axis=0)
    sample_std = matrix.std(axis=0, ddof=1) if len(seeds) > 1 else np.zeros_like(mean)

    csv_path = output_dir / "dt_multiseed_discounted_return_progress.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        fieldnames = ["step", *[f"seed_{seed}" for seed in seeds], "mean", "sample_std"]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for column, step in enumerate(common_steps):
            writer.writerow(
                {
                    "step": step,
                    **{
                        f"seed_{seed}": matrix[row, column]
                        for row, seed in enumerate(seeds)
                    },
                    "mean": mean[column],
                    "sample_std": sample_std[column],
                }
            )

    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    colors = plt.get_cmap("tab10").colors
    for index, seed in enumerate(seeds):
        ax.plot(
            common_steps,
            matrix[index],
            linewidth=1.2,
            alpha=0.65,
            color=colors[index % len(colors)],
            label=f"Seed {seed}",
        )
        selected_step = find_selected_step(summary, seed)
        if selected_step in histories[seed]:
            ax.scatter(
                [selected_step],
                [histories[seed][selected_step]],
                s=34,
                color=colors[index % len(colors)],
                edgecolor="black",
                linewidth=0.5,
                zorder=5,
            )

    ax.plot(common_steps, mean, color="black", linewidth=2.2, label="Mean")
    ax.fill_between(
        common_steps,
        mean - sample_std,
        mean + sample_std,
        color="black",
        alpha=0.12,
        label="Mean ± sample SD",
    )
    ax.set_xlabel("Training Step")
    ax.set_ylabel("Discounted Return (higher is better)")
    configuration_label = f"{output_root.parent.parent.name}/{output_root.parent.name}"
    ax.set_title(f"DT training progress: {configuration_label}")
    ax.grid(True, which="major", alpha=0.28)
    ax.minorticks_on()
    ax.grid(True, which="minor", alpha=0.08)
    ax.legend(frameon=False, ncol=2)
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(
            output_dir / f"dt_multiseed_discounted_return_progress.{suffix}",
            dpi=240,
            bbox_inches="tight",
        )
    plt.close(fig)


def plot_cost_curves(output_root: Path, summary: dict, output_dir: Path):
    seeds = [int(seed) for seed in summary["seeds"]]
    fig, axes = plt.subplots(1, len(seeds), figsize=(5.2 * len(seeds), 4.2), sharey=True)
    if len(seeds) == 1:
        axes = [axes]

    for ax, seed in zip(axes, seeds):
        run_dir = output_root / f"seed_{seed}"
        eval_rows = within_reporting_budget(
            load_json(run_dir / f"{seed}_eval.json"), summary
        )
        x = np.asarray([int(row["step"]) for row in eval_rows], dtype=np.float64)
        y = np.asarray(
            [
                float(
                    row["discounted_cost"]
                    if "discounted_cost" in row
                    else row["cost"]
                )
                for row in eval_rows
            ],
            dtype=np.float64,
        )
        ax.plot(x, y, color="#1f77b4", linewidth=1.7, label="DT")

        selected_step = find_selected_step(summary, seed)
        if selected_step is not None:
            for row in eval_rows:
                if int(row["step"]) == selected_step:
                    ax.scatter(
                        [selected_step],
                        [
                            float(
                                row["discounted_cost"]
                                if "discounted_cost" in row
                                else row["cost"]
                            )
                        ],
                        s=36,
                        color="#1f77b4",
                        edgecolor="black",
                        linewidth=0.4,
                        zorder=5,
                        label="Selected checkpoint",
                    )
                    break

        ax.set_title(f"seed {seed}")
        ax.set_xlabel("Training Step")
        ax.grid(True, which="major", alpha=0.28)
        ax.minorticks_on()
        ax.grid(True, which="minor", alpha=0.08)

    axes[0].set_ylabel("Discounted Cost")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle(f"DT multiseed discounted-cost curves ({output_root.name})", y=1.08, fontsize=13)
    fig.tight_layout()
    fig.savefig(output_dir / "dt_multiseed_discounted_cost_by_seed.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def plot_val_loss_curves(output_root: Path, summary: dict, output_dir: Path):
    seeds = [int(seed) for seed in summary["seeds"]]
    fig, axes = plt.subplots(1, len(seeds), figsize=(5.2 * len(seeds), 4.2), sharey=True)
    if len(seeds) == 1:
        axes = [axes]

    for ax, seed in zip(axes, seeds):
        run_dir = output_root / f"seed_{seed}"
        loss_rows = within_reporting_budget(
            load_json(run_dir / f"{seed}_loss.json"), summary
        )
        filtered = [row for row in loss_rows if "val_loss" in row]
        x = np.asarray([int(row["step"]) for row in filtered], dtype=np.float64)
        y = np.asarray([float(row["val_loss"]) for row in filtered], dtype=np.float64)
        ax.plot(x, y, color="#d62728", linewidth=1.7, label="Validation loss")

        selected_step = find_selected_step(summary, seed)
        if selected_step is not None:
            for row in filtered:
                if int(row["step"]) == selected_step:
                    ax.scatter(
                        [selected_step],
                        [float(row["val_loss"])],
                        s=36,
                        color="#d62728",
                        edgecolor="black",
                        linewidth=0.4,
                        zorder=5,
                        label="Selected checkpoint",
                    )
                    break

        ax.set_title(f"seed {seed}")
        ax.set_xlabel("Training Step")
        ax.grid(True, which="major", alpha=0.28)
        ax.minorticks_on()
        ax.grid(True, which="minor", alpha=0.08)

    axes[0].set_ylabel("Validation Loss")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle(f"DT multiseed validation-loss curves ({output_root.name})", y=1.08, fontsize=13)
    fig.tight_layout()
    fig.savefig(output_dir / "dt_multiseed_val_loss_by_seed.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Plot DT multiseed discounted-return, cost, and validation-loss "
            "training curves."
        )
    )
    parser.add_argument("--output_root", type=str, required=True)
    parser.add_argument("--summary_json", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default=None)
    args = parser.parse_args()

    output_root = Path(args.output_root)
    summary_json = Path(args.summary_json) if args.summary_json else output_root / "summary_multiseed.json"
    output_dir = Path(args.output_dir) if args.output_dir else output_root / "plots"
    output_dir.mkdir(parents=True, exist_ok=True)

    summary = load_json(summary_json)
    plot_discounted_return_progress(output_root, summary, output_dir)
    plot_cost_curves(output_root, summary, output_dir)
    plot_val_loss_curves(output_root, summary, output_dir)
    print(output_dir)


if __name__ == "__main__":
    main()
