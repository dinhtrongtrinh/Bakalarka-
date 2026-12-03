"""Vyhodnotí vítězné konfigurace klasifikátorů na testovací sadě."""

import sys
from pathlib import Path

experiment_dir = Path(__file__).resolve().parent
main_dir = experiment_dir.parents[1]
sys.path.insert(0, str(main_dir))
from intent_classification.test_evaluation import evaluate_test, load_best_parameters


if __name__ == "__main__":
    run_dir = experiment_dir / "outputs" / "embeddinggemma_random_5ep"
    validation_results = run_dir / "classification"
    best_models = load_best_parameters(validation_results)

    evaluate_test(
        run_dir / "embeddings" / "train.npz",
        run_dir / "embeddings" / "test.npz",
        best_models,
        run_dir / "test_results",
    )
