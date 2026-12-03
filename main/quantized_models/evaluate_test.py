"""Vyhodnotí vítězné konfigurace nad kvantizovanými embeddingy na testu."""

import argparse
import sys
from pathlib import Path

experiment_dir = Path(__file__).resolve().parent
sys.path.insert(0, str(experiment_dir.parent))
from intent_classification.test_evaluation import evaluate_test, load_best_parameters


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quantization", choices=["Q8_0", "Q4_0"], default="Q8_0")
    args = parser.parse_args()
    variant = f"embeddinggemma_{args.quantization.lower()}"
    embeddings_dir = experiment_dir / "outputs" / "random" / variant

    # Každá kvantizace používá vlastní výsledek hledání hyperparametrů.
    validation_results = experiment_dir / "results" / "random" / variant
    best_models = load_best_parameters(validation_results)
    evaluate_test(
        embeddings_dir / "train.npz",
        embeddings_dir / "test.npz",
        best_models,
        experiment_dir / "test_results" / "random" / variant,
    )
