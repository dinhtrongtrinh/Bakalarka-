"""Vyhodnotí vítězné konfigurace klasifikátorů na testovací sadě."""

import csv
import sys
from pathlib import Path

experiment_dir = Path(__file__).resolve().parent
main_dir = experiment_dir.parents[1]
sys.path.insert(0, str(main_dir))
from intent_classification.test_evaluation import evaluate_test, load_best_parameters


if __name__ == "__main__":
    run_dir = experiment_dir / "outputs" / "embeddinggemma_direct_classification"
    validation_results = run_dir / "classification"
    best_models = load_best_parameters(validation_results)

    # Sigmoidní MLP má jednu pevnou konfiguraci. Přidáme ho, pokud už máme
    # jeho validační výsledek ze samostatného experimentu.
    sigmoid_path = validation_results / "train_mlp_logistic_activation" / "metrics.csv"
    if sigmoid_path.is_file():
        with sigmoid_path.open(encoding="utf-8", newline="") as file:
            sigmoid = next(csv.DictReader(file))
        parameters = {
            "hidden_layer_sizes": (int(sigmoid["first_layer"]), int(sigmoid["second_layer"])),
            "activation": sigmoid["activation"],
            "solver": "adam",
        }
        best_models["mlp_logistic_activation"] = (parameters, float(sigmoid["macro_f1"]))

    evaluate_test(
        run_dir / "embeddings" / "train.npz",
        run_dir / "embeddings" / "test.npz",
        best_models,
        run_dir / "test_results",
    )
