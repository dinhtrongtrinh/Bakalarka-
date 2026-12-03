"""Vyhodnotí původní náhodný split podle vítězů z reports/model_results.json."""

import json
import sys
from pathlib import Path

experiment_dir = Path(__file__).resolve().parent
sys.path.insert(0, str(experiment_dir.parents[1] / "main"))
from intent_classification.test_evaluation import evaluate_test


if __name__ == "__main__":
    # Tento starší experiment má validační vítěze v JSON reportu.
    with (experiment_dir / "reports" / "model_results.json").open(encoding="utf-8") as file:
        saved = {model["source"]: model for model in json.load(file)["models"]}

    knn = saved["train_KNN.py"]
    logistic = saved["train_logistic_regression.py"]
    mlp = saved["train_mlp.py"]
    best_models = {
        "knn": ({"n_neighbors": knn["best_parameters"][0]}, knn["report"]["macro avg"]["f1-score"]),
        "logistic_regression": ({"C": logistic["best_parameters"][0]}, logistic["report"]["macro avg"]["f1-score"]),
        "mlp": ({"hidden_layer_sizes": tuple(mlp["best_parameters"])}, mlp["report"]["macro avg"]["f1-score"]),
    }
    embeddings_dir = experiment_dir.parent / "embedding_models" / "outputs"
    evaluate_test(
        embeddings_dir / "train_embeddinggemma.npz",
        embeddings_dir / "test_embeddinggemma.npz",
        best_models,
        experiment_dir / "test_results",
    )
