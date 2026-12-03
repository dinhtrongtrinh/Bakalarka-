"""Spočítá 95% bootstrapové intervaly z uložených testovacích předpovědí."""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from run_classification_experiments import write_csv

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from classification_confidence_intervals import bootstrap_intervals


def calculate_intervals(predictions_path):
    with predictions_path.open(encoding="utf-8", newline="") as file:
        predictions = list(csv.DictReader(file))
    if not predictions:
        raise ValueError(f"Chybí testovací předpovědi v {predictions_path}.")

    true_intents = np.array([row["true_intent"] for row in predictions])
    predicted_intents = np.array([row["predicted_intent"] for row in predictions])

    return bootstrap_intervals(true_intents, predicted_intents)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path(__file__).resolve().parent / "results_by_generator")
    args = parser.parse_args()
    results_dir = args.results_dir

    # V best_models.csv je pro každý experiment konfigurace vybraná na validaci.
    with (results_dir / "best_models.csv").open(encoding="utf-8", newline="") as file:
        best_models = list(csv.DictReader(file))
    if not best_models:
        raise ValueError(f"V {results_dir} nejsou uložené nejlepší modely.")

    results_by_folder = {}
    for model in best_models:
        folder = results_dir / model["embedding"] / model["experiment"] / model["classifier"]
        metrics = calculate_intervals(folder / "test_predictions.csv")

        # Přepočtené skóre musí odpovídat dřívějšímu výsledku na celém testu.
        for key in ("test_samples", "test_accuracy", "test_macro_f1"):
            if not np.isclose(metrics[key], float(model[key]), rtol=0, atol=1e-10):
                raise ValueError(f"Uložené testovací skóre {key} nesouhlasí ve složce {folder}.")

        result = {key: model[key] for key in ("embedding", "experiment", "classifier", "best_trial", "best_parameters")}
        result.update(metrics)
        results_by_folder[folder] = result
        print(f"Hotovo {len(results_by_folder)}/{len(best_models)} — {folder.relative_to(results_dir)}", flush=True)

    # Jeden výsledek najdeme vedle předpovědí a všechny pohromadě v souhrnu.
    for folder, result in results_by_folder.items():
        write_csv(folder / "test_confidence_intervals.csv", [result])
    output = results_dir / "test_confidence_intervals.csv"
    write_csv(output, list(results_by_folder.values()))
    print(f"Souhrn uložen do {output}")


if __name__ == "__main__":
    main()
