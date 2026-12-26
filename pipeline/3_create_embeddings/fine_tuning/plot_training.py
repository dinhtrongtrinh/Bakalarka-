"""Plot the learning curve from the recorded trainer history."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_training(log_history, output_dir, *, loss_label="Triplet Loss"):
    """Save the plot and recorded loss values."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    train_epochs = []
    train_losses = []
    val_epochs = []
    val_losses = []
    rows = []

    for record in log_history:
        if "epoch" not in record:
            continue
        if "loss" in record:
            train_epochs.append(record["epoch"])
            train_losses.append(record["loss"])
            rows.append([record["epoch"], record.get("step", ""), "train", record["loss"]])
        if "eval_loss" in record:
            val_epochs.append(record["epoch"])
            val_losses.append(record["eval_loss"])
            rows.append([record["epoch"], record.get("step", ""), "validation", record["eval_loss"]])

    if not val_losses:
        raise ValueError("The training history has no recorded validation loss.")

    with (output_dir / "learning_curve.csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["epoch", "step", "split", "loss"])
        writer.writerows(rows)

    fig, ax = plt.subplots(figsize=(10, 6))
    if train_losses:
        ax.plot(train_epochs, train_losses, marker=".", label="Training loss")
    ax.plot(val_epochs, val_losses, marker="o", label="Validation loss")
    best_index = min(range(len(val_losses)), key=lambda index: val_losses[index])
    best_epoch = val_epochs[best_index]
    best_loss = val_losses[best_index]
    # Include epoch zero to show the loss before training.
    ax.scatter(
        best_epoch, best_loss, marker="*", s=220, color="red", zorder=5,
        label=f"Minimum validace: {best_loss:.5f} (epocha {best_epoch:g})",
    )
    ax.set_xlabel("Epoch (0 = before fine-tuning)")
    ax.set_ylabel(f"{loss_label} — lower is better")
    ax.set_title("EmbeddingGemma fine-tuning")
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "learning_curve.png", dpi=160, bbox_inches="tight")
    fig.savefig(output_dir / "learning_curve.svg", bbox_inches="tight")
    plt.close(fig)
    print("Saved the learning curve:", output_dir / "learning_curve.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "output_dir", nargs="?", type=Path,
        default=Path(__file__).resolve().parents[1] / "outputs" / "models" / "embeddinggemma_triplet",
        help="Directory containing trainer_state.json.",
    )
    args = parser.parse_args()
    with (args.output_dir / "trainer_state.json").open(encoding="utf-8") as source:
        state = json.load(source)
    plot_training(state["log_history"], args.output_dir)
