"""Vyhodnotí vítězné konfigurace klasifikátorů na testovací sadě."""

import sys
from pathlib import Path

experiment_dir = Path(__file__).resolve().parent
main_dir = experiment_dir.parents[3]
sys.path.insert(0, str(main_dir))
from intent_classification.test_evaluation import evaluate_test, load_best_parameters


if __name__ == "__main__":
    embeddings_dir = main_dir / "embedding_models" / "outputs" / "by_generator" / "embeddinggemma" / "eval_openai"

    # Parametry vybíráme podle uložených validačních výsledků.
    best_models = load_best_parameters(experiment_dir / "results")
    evaluate_test(
        embeddings_dir / "train.npz",
        embeddings_dir / "test.npz",
        best_models,
        experiment_dir / "test_results",
    )
