"""Measure the effect of NVFP4 weights on embeddings and intent classification."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from threadpoolctl import threadpool_limits

from quantize import HERE, PACKED, SOURCE, WEIGHT_FILES, convert


SPLITS = HERE.parents[1] / "split_datasets/random"
PROMPT = "task: classification | query: "


def read_split(name):
    records = [json.loads(line) for line in (SPLITS / f"{name}.jsonl").read_text(
        encoding="utf-8"
    ).splitlines() if line.strip()]
    return [record["text"] for record in records], [record["intent_id"] for record in records]


def encode(path, texts):
    model = SentenceTransformer(str(path), device="cpu", local_files_only=True)
    return model.encode(
        texts, prompt=PROMPT, normalize_embeddings=True, convert_to_numpy=True, batch_size=16,
        show_progress_bar=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)

    train_texts, train_labels = read_split("train")
    test_texts, test_labels = read_split("test")
    tuning = SOURCE.parent / "classification/train_logistic_regression/hyperparameters.csv"
    with tuning.open(newline="") as file:
        best = max(csv.DictReader(file), key=lambda row: float(row["macro_f1"]))

    # Train once on original embeddings, then keep the exact same classifier in both runs.
    c = float(best["C"])
    reference_embeddings = encode(SOURCE, train_texts + test_texts)
    train_embeddings = reference_embeddings[:len(train_texts)]
    reference = reference_embeddings[len(train_texts):]
    with threadpool_limits(limits=args.threads):
        classifier = LogisticRegression(C=c, max_iter=3000, solver="lbfgs")
        classifier.fit(train_embeddings, train_labels)

    with TemporaryDirectory() as temp:
        restored = Path(temp) / "model"
        convert(PACKED, restored, decode=True)
        quantized = encode(restored, test_texts)
    if reference.shape != (len(test_texts), 768) or quantized.shape != reference.shape:
        raise ValueError("Unexpected shape for EmbeddingGemma outputs")
    if not (np.isfinite(reference).all() and np.isfinite(quantized).all()):
        raise ValueError("Non-finite test embeddings")

    predictions_reference = classifier.predict(reference)
    predictions_quantized = classifier.predict(quantized)
    cosine = np.einsum("ij,ij->i", reference, quantized)
    cosine /= np.linalg.norm(reference, axis=1) * np.linalg.norm(quantized, axis=1)
    original_bytes = sum((SOURCE / name).stat().st_size for name in WEIGHT_FILES)
    packed_bytes = sum((PACKED / name).stat().st_size for name in WEIGHT_FILES)
    results = {
        "test_examples": len(test_texts),
        "logistic_regression_C": c,
        "accuracy_reference": accuracy_score(test_labels, predictions_reference),
        "accuracy_nvfp4": accuracy_score(test_labels, predictions_quantized),
        "macro_f1_reference": f1_score(test_labels, predictions_reference, average="macro"),
        "macro_f1_nvfp4": f1_score(test_labels, predictions_quantized, average="macro"),
        "prediction_agreement": float(np.mean(predictions_reference == predictions_quantized)),
        "embedding_cosine_mean": float(cosine.mean()),
        "embedding_cosine_min": float(cosine.min()),
        "weight_file_bytes_reference": original_bytes,
        "weight_file_bytes_nvfp4": packed_bytes,
        "weight_file_reduction": 1 - packed_bytes / original_bytes,
    }
    report = json.dumps(results, indent=2) + "\n"
    (HERE / "results.json").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
