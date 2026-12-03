"""Vyhodnocení MLP se sigmoidou a pevnou velikostí skrytých vrstev."""

import csv
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.neural_network import MLPClassifier


def main():
    experiment_dir = Path(__file__).resolve().parent
    output_dir = experiment_dir / "outputs" / "embeddinggemma_direct_classification"
    embeddings_dir = output_dir / "embeddings"
    results_dir = output_dir / "classification" / Path(__file__).stem

    with np.load(embeddings_dir / "train.npz", allow_pickle=False) as data:
        X_train = data["embeddings"]
        y_train = data["labels"]

    with np.load(embeddings_dir / "validation.npz", allow_pickle=False) as data:
        X_val = data["embeddings"]
        y_val = data["labels"]

    # Velikosti odpovídají nejlepší konfiguraci MLP s ReLU na této validaci.
    mlp = MLPClassifier(
        hidden_layer_sizes=(1024, 128),
        activation="logistic",
        solver="adam",
        max_iter=1000,
        random_state=42,
    )
    mlp.fit(X_train, y_train)
    predictions = mlp.predict(X_val)

    accuracy = accuracy_score(y_val, predictions)
    macro_f1 = f1_score(y_val, predictions, average="macro", zero_division=0)
    report = classification_report(y_val, predictions, digits=3, zero_division=0)

    results_dir.mkdir(parents=True, exist_ok=True)
    with (results_dir / "metrics.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["first_layer", "second_layer", "activation", "accuracy", "macro_f1", "iterations"])
        writer.writerow([*mlp.hidden_layer_sizes, mlp.activation, accuracy, macro_f1, mlp.n_iter_])

    summary = (
        f"Embeddingy: {embeddings_dir}\n"
        f"Skryté vrstvy: {mlp.hidden_layer_sizes}\n"
        f"Aktivace: {mlp.activation}\n"
        f"Počet iterací: {mlp.n_iter_}\n"
        f"Validation accuracy: {accuracy:.6f}\n"
        f"Validation macro F1: {macro_f1:.6f}\n\n"
        f"{report}"
    )
    (results_dir / "result.txt").write_text(summary, encoding="utf-8")
    print(summary)
    print("Výsledky uloženy do:", results_dir)


if __name__ == "__main__":
    main()
