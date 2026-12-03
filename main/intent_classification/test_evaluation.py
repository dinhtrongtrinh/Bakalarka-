"""Společný postup pro test vítězných konfigurací k-NN, logistické regrese a MLP."""

import csv
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from classification_confidence_intervals import bootstrap_intervals


def load_best_parameters(validation_results):
    best_models = {}
    for classifier in ("knn", "logistic_regression", "mlp"):
        path = validation_results / f"train_{classifier}" / "hyperparameters.csv"
        with path.open(encoding="utf-8", newline="") as file:
            rows = list(csv.DictReader(file))

        # Vybereme nejvyšší validační macro F1. Při shodě max() vrátí první řádek.
        best = max(rows, key=lambda row: float(row["macro_f1"]))
        if classifier == "knn":
            parameters = {"n_neighbors": int(best["k"])}
        elif classifier == "logistic_regression":
            parameters = {"C": float(best["C"])}
        else:
            parameters = {"hidden_layer_sizes": (int(best["first_layer"]), int(best["second_layer"]))}
        best_models[classifier] = (parameters, float(best["macro_f1"]))

    return best_models


def create_classifier(classifier, parameters):
    if classifier == "knn":
        return KNeighborsClassifier(**parameters)
    if classifier == "logistic_regression":
        return LogisticRegression(max_iter=3000, solver="lbfgs", **parameters)
    return MLPClassifier(max_iter=1000, random_state=42, **parameters)


def write_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate_test(train_path, test_path, best_models, output_dir):
    with np.load(train_path, allow_pickle=False) as data:
        X_train, y_train, train_texts = data["embeddings"], data["labels"], data["texts"]
    with np.load(test_path, allow_pickle=False) as data:
        X_test, y_test, test_texts = data["embeddings"], data["labels"], data["texts"]

    # Ověříme, že máme oddělené zprávy a případně jsem nespletl cestu k souboru.
    train_text_set = {text.strip().casefold() for text in train_texts}
    if any(text.strip().casefold() in train_text_set for text in test_texts):
        raise ValueError(f"Některé zprávy jsou společné pro train a test: {test_path}.")
    if set(y_train) != set(y_test):
        raise ValueError(f"Train a test nemají stejnou sadu intentů: {test_path}.")

    results = []
    for classifier, (parameters, validation_macro_f1) in best_models.items():
        print(f"Testuji {classifier} s parametry {parameters}", flush=True)
        model = create_classifier(classifier, parameters)

        # Původní hledání uložilo parametry. Stejnou konfiguraci znovu učíme
        # pouze na train a po výběru parametrů předpovíme celý test právě jednou.
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        metrics = bootstrap_intervals(y_test, predictions)
        result = {
            "classifier": classifier,
            "parameters": json.dumps(parameters),
            "validation_macro_f1": validation_macro_f1,
            **metrics,
        }
        results.append(result)

        classifier_dir = output_dir / f"train_{classifier}"
        classifier_dir.mkdir(parents=True, exist_ok=True)
        write_rows(classifier_dir / "test_confidence_intervals.csv", [result])
        write_rows(classifier_dir / "test_predictions.csv", [
            {"text": text, "true_intent": true, "predicted_intent": pred}
            for text, true, pred in zip(test_texts, y_test, predictions)
        ])
        report = classification_report(y_test, predictions, digits=3, zero_division=0)
        (classifier_dir / "test_report.txt").write_text(report, encoding="utf-8")
        print(f"Test macro F1: {metrics['test_macro_f1']:.4f}", flush=True)

    write_rows(output_dir / "test_confidence_intervals.csv", results)
    print(f"Hotové výsledky: {output_dir}", flush=True)
