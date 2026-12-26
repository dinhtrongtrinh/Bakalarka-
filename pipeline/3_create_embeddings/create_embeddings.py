"""Check saved embeddings or explicitly encode a split with a ready model."""

import argparse
import json
import tomllib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from encoders import GGUFEncoder, SentenceTransformerEncoder


STAGE = Path(__file__).resolve().parent
REPO = STAGE.parents[1]
OUTPUTS = STAGE / "outputs" / "embeddings"
DATASETS = {
    "current": STAGE.parent / "2_split_dataset",
    "legacy_50_oos": REPO / "main" / "split_datasets",
}
SPLITS = ("random", "by_generator/eval_claude", "by_generator/eval_gemini", "by_generator/eval_openai")
PARTITIONS = ("train", "validation", "test")


def read_split(path):
    with path.open(encoding="utf-8") as file:
        rows = [json.loads(line) for line in file if line.strip()]
    if not rows:
        raise ValueError(f"Empty split: {path}")
    return [row["text"] for row in rows], [row["intent_id"] for row in rows]


def validate_vectors(vectors, count):
    if vectors.shape != (count, 768) or not np.isfinite(vectors).all():
        raise ValueError(f"Expected {count} finite 768-dimensional vectors, got shape {vectors.shape}.")
    if not np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-5, rtol=0):
        raise ValueError("Expected L2-normalized embeddings.")


def check_embeddings(path, texts, labels):
    with np.load(path, allow_pickle=False) as data:
        if not np.array_equal(data["texts"], texts) or not np.array_equal(data["labels"], labels):
            raise ValueError(f"{path} does not match the selected split's text and label order.")
        validate_vectors(data["embeddings"], len(texts))


def load_encoder(settings, args):
    source = settings.get("source")
    if source is None:
        source = (STAGE / settings["path"]).resolve()
        if not source.exists() and "fallback_path" in settings:
            source = (STAGE / settings["fallback_path"]).resolve()
        if not source.exists():
            raise FileNotFoundError(f"Prepared model is missing: {source}")
        source = str(source)

    if settings["backend"] == "gguf":
        encoder = GGUFEncoder(source, settings["prompt"], settings["quantization"], args.gpu_layers)
    else:
        encoder = SentenceTransformerEncoder(
            source, settings["prompt"], settings.get("device", args.device), settings.get("attention")
        )
    return encoder, source


def write_embeddings(path, vectors, texts, labels, source, prompt):
    validate_vectors(vectors, len(texts))
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temp_dir:
        temporary = Path(temp_dir) / path.name
        np.savez_compressed(
            temporary, embeddings=vectors, texts=texts, labels=labels, model_name=source, prompt=prompt
        )
        temporary.replace(path)


def main():
    with (STAGE / "models.toml").open("rb") as file:
        models = tomllib.load(file)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=models, required=True)
    parser.add_argument("--split", choices=SPLITS, default="random")
    parser.add_argument("--dataset-version", choices=DATASETS, default="current")
    parser.add_argument("--encode", action="store_true", help="Run inference with an existing model.")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--gpu-layers", type=int, default=0, help="GGUF GPU offload, or -1 for all layers.")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    if args.batch_size < 1 or args.gpu_layers < -1:
        parser.error("Use a positive batch size and a GPU layer count of -1 or higher.")
    if args.encode and args.dataset_version != "current":
        parser.error("The legacy dataset is available for checking saved embeddings.")
    settings = models[args.model]
    if settings.get("split", args.split) != args.split:
        parser.error(f"{args.model} was prepared for the {settings['split']} split.")

    data_dir = DATASETS[args.dataset_version] / args.split
    embedding_dir = OUTPUTS / args.dataset_version / args.split / args.model
    try:
        if args.encode:
            encoder, source = load_encoder(settings, args)
            try:
                for partition in PARTITIONS:
                    texts, labels = read_split(data_dir / f"{partition}.jsonl")
                    path = embedding_dir / f"{partition}.npz"
                    write_embeddings(path, encoder.encode(texts, args.batch_size), texts, labels, source, settings["prompt"])
                    print(f"{partition}: wrote {len(texts)} embeddings to {path}")
            finally:
                encoder.close()
        else:
            for partition in PARTITIONS:
                texts, labels = read_split(data_dir / f"{partition}.jsonl")
                check_embeddings(embedding_dir / f"{partition}.npz", texts, labels)
                print(f"{partition}: verified {len(texts)} saved embeddings")
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
