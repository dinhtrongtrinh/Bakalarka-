"""EmbeddingGemma Q8_0/Q4_0 -> embeddingy existujících random splitů.

Tento soubor model NETRÉNUJE ani NEKVANTIZUJE. Načítá již připravený GGUF.
Přesné výchozí checkpointy:
  google/embeddinggemma-300m-qat-q8_0-unquantized
  google/embeddinggemma-300m-qat-q4_0-unquantized

Pro přípravu prostředí i obou modelů z kořene projektu:
  bash main/quantized_models/setup_embeddinggemma.sh
Postup, přístup na Hugging Face a volba CUDA jsou popsané v README.md.

Příklad pozdějšího spuštění z kořene projektu:
  .venv/bin/python main/quantized_models/create_embeddings_random.py \
      --quantization Q8_0 \
      --model-path main/quantized_models/models/embeddinggemma-300m-qat-Q8_0.gguf

Výchozí zařízení: CPU. Pro CUDA build lze přidat --n-gpu-layers -1.
Není zde automatické stahování, instalace, konverze ani spouštění klasifikátorů.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


# Stejné odvození cest jako v původním create_embeddings_random.py.
current_dir = Path(__file__).resolve().parent
project_dir = current_dir.parent
dataset_dir = project_dir / "split_datasets" / "random"

# Prompt, rozměr a normalizaci zachováváme z původní pipeline.
prompt = "task: classification | query: "
embedding_dimension = 768
max_tokens = 2048


def file_sha256(path):
    """Otisk odliší modely, i kdyby někdo přepsal soubor pod stejným názvem."""
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def saved_embeddings_match(path, sentences, labels, metadata):
    """Hotové NPZ přeskočíme jen při shodě dat, modelu a nastavení."""
    if not path.is_file():
        return False
    try:
        with np.load(path, allow_pickle=False) as data:
            return (
                data["metadata"].item() == metadata
                and np.array_equal(data["texts"], np.array(sentences))
                and np.array_equal(data["labels"], np.array(labels))
                and data["embeddings"].shape == (len(sentences), embedding_dimension)
                and np.isfinite(data["embeddings"]).all()
                and np.allclose(
                    np.linalg.norm(data["embeddings"], axis=1), 1.0, atol=1e-5,
                )
            )
    except (OSError, ValueError, KeyError):
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quantization", choices=["Q8_0", "Q4_0"], required=True)
    parser.add_argument("--model-path", type=Path, required=True,
                        help="GGUF převedený z odpovídajícího Google QAT checkpointu")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--n-gpu-layers", type=int, default=0,
                        help="0 = CPU; -1 = všechny vrstvy na GPU (vyžaduje CUDA build)")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size musí být kladné")
    if args.n_gpu_layers < -1:
        parser.error("--n-gpu-layers musí být -1 nebo nezáporné")
    model_path = args.model_path.expanduser().resolve()
    if not model_path.is_file():
        raise FileNotFoundError(f"Nejdříve připrav kvantizovaný GGUF model: {model_path}")

    # Název deklaruje požadovaný původ modelu. Samotné GGUF metadata nedokazují,
    # že byl použit správný QAT checkpoint: ten je nutné vybrat při převodu.
    model_name = f"google/embeddinggemma-300m-qat-{args.quantization.lower()}-unquantized"
    output_dir = current_dir / "outputs" / "random" / f"embeddinggemma_{args.quantization.lower()}"
    metadata = json.dumps({
        "model_name": model_name,
        "model_sha256": file_sha256(model_path),
        "quantization": args.quantization,
        "backend": "llama.cpp",
        "prompt": prompt,
        "max_tokens": max_tokens,
        "pooling": "mean_with_dense_projections",
        "normalize_embeddings": True,
        "pipeline_version": 1,
    }, sort_keys=True)

    # Načítáme přímo původní train/validation/test, bez nového dělení a bez
    # filtrování OOS. Štítky nikdy nepředáváme embeddingovému modelu.
    pending = []
    for split in ("train", "validation", "test"):
        with (dataset_dir / f"{split}.jsonl").open(encoding="utf-8") as file:
            records = [json.loads(line) for line in file if line.strip()]
        if not records:
            raise ValueError(f"Split {split} nesmí být prázdný.")
        sentences = [record["text"] for record in records]
        labels = [record["intent_id"] for record in records]
        if not all(isinstance(sentence, str) and sentence.strip() for sentence in sentences):
            raise ValueError(f"Split {split} obsahuje neplatný nebo prázdný text.")
        output_path = output_dir / f"{split}.npz"
        if saved_embeddings_match(output_path, sentences, labels, metadata):
            print(f"{split}: embeddingy odpovídají datům i modelu, přeskakuji.")
        else:
            pending.append((split, sentences, labels, output_path))
    if not pending:
        return

    # ZMĚNA PROTI PŮVODNÍMU SKRIPTU: místo SentenceTransformer načteme GGUF.
    # Tokenizér je uložený uvnitř GGUF, nepoužíváme tokenizér ModernBERTu.
    from llama_cpp import Llama, LLAMA_POOLING_TYPE_MEAN

    model = Llama(
        model_path=str(model_path),
        embedding=True,
        pooling_type=LLAMA_POOLING_TYPE_MEAN,
        n_ctx=max_tokens,
        n_batch=max_tokens,
        n_ubatch=max_tokens,
        n_gpu_layers=args.n_gpu_layers,
        verbose=False,
    )
    try:
        # Kontrola zabraňuje použití běžné generativní Gemmy nebo FP32 GGUF
        # omylem označeného jako kvantizovaný. Čísla jsou GGUF LlamaFileType.
        if model.metadata.get("general.architecture") != "gemma-embedding":
            raise ValueError("GGUF není EmbeddingGemma 300m.")
        expected_file_type = {"Q8_0": "7", "Q4_0": "2"}[args.quantization]
        if str(model.metadata.get("general.file_type")) != expected_file_type:
            raise ValueError(f"GGUF neodpovídá zvolenému typu {args.quantization}.")
        for layer in ("dense_2", "dense_3"):
            for direction in ("in", "out"):
                key = f"gemma-embedding.{layer}_feat_{direction}"
                if int(model.metadata.get(key, 0)) <= 0:
                    raise ValueError(
                        "GGUF postrádá Dense projekce. Převod musí použít "
                        "--sentence-transformers-dense-modules."
                    )

        output_dir.mkdir(parents=True, exist_ok=True)
        for split, sentences, labels, output_path in pending:
            print(f"\n{args.quantization}/{split}: {len(sentences)} vět", flush=True)
            batches = []
            truncated_count = 0
            for start in range(0, len(sentences), args.batch_size):
                # ZMĚNA PROTI encode(prompt=...): instrukci připojíme ručně,
                # právě jednou. Zbytek věty zůstává nezměněný.
                texts = [prompt + sentence for sentence in sentences[start:start + args.batch_size]]
                truncated_count += sum(
                    len(model.tokenize(text.encode("utf-8"))) > max_tokens
                    for text in texts
                )
                batch = np.asarray(
                    model.embed(texts, normalize=True, truncate=True), dtype=np.float32,
                )
                if batch.shape != (len(texts), embedding_dimension):
                    raise ValueError(
                        f"Neplatný tvar embeddingů {batch.shape}; očekáváno "
                        f"{(len(texts), embedding_dimension)}. Ověř backend a Dense projekce."
                    )
                if not np.isfinite(batch).all():
                    raise ValueError("Model vytvořil NaN nebo nekonečný embedding.")
                norms = np.linalg.norm(batch, axis=1, keepdims=True)
                if np.any(norms == 0):
                    raise ValueError("Model vytvořil nulový embedding.")
                batches.append(batch / norms)
                print(f"  {min(start + args.batch_size, len(sentences))}/{len(sentences)}", flush=True)

            embeddings = np.concatenate(batches, axis=0)
            # Stejné základní NPZ klíče jako dříve. Metadata navíc odliší model,
            # kvantizaci a nastavení. Dočasný soubor chrání před přerušeným zápisem.
            temporary_path = output_path.with_suffix(".tmp.npz")
            np.savez_compressed(
                temporary_path,
                embeddings=embeddings,
                labels=np.array(labels),
                texts=np.array(sentences),
                model_name=np.array(model_name),
                prompt=np.array(prompt),
                metadata=np.array(metadata),
            )
            temporary_path.replace(output_path)
            print("Uloženo:", output_path)
            print(f"Vstupy zkrácené na {max_tokens} tokenů: {truncated_count}")
    finally:
        model.close()


if __name__ == "__main__":
    main()
